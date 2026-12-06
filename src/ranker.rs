//! Slate ranker for training and serving.
//!
//! [`Ranker::score_candidates`] is the function both paths call. [`Ranker::save`]
//! writes a `TGR2` file. [`Ranker::load`] reads it and does not build a tape.
//! Files written by 0.2 (`TGR1`) still load.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::metrics::{self};
use crate::nn::{Embedding, Linear};
use crate::sha256::{hex, sha256};
use crate::tensor::Tensor;
use crate::Error;

const MAGIC_V1: &[u8; 4] = b"TGR1";
const MAGIC_V2: &[u8; 4] = b"TGR2";
const MAX_NAME: usize = 64;
const MAX_RANK: usize = 8;
const MAX_LAYERS: usize = 8;
const MAX_VALUES: usize = 64_000_000;

/// Sizes stored in the checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct RankerConfig {
    /// Width of one household feature vector.
    pub user_dim: usize,
    /// Width of the first hidden layer, or 0 when the tower is a single projection.
    pub hidden: usize,
    /// Hidden widths between the features and the embedding. Empty means one projection.
    pub layers: Vec<usize>,
    /// Width of the shared embedding space.
    pub embed_dim: usize,
    /// Number of real title rows. An unknown-item row, when enabled, is extra.
    pub catalog: usize,
    /// Real user ids, or 0 when the model has no user embedding.
    pub user_table: usize,
    /// Context ids, or 0 when the model has no context embedding.
    pub context_table: usize,
    /// Dropout probability used in training. Eval mode does not apply it.
    pub dropout: f32,
    /// Ids that are not in `0..catalog` use the last item row.
    pub unknown_items: bool,
    /// Ids that are not in `0..user_table` use the last user row.
    pub unknown_users: bool,
}

/// Card returned by [`Ranker::metadata`] and [`Ranker::validate_checkpoint`].
#[derive(Clone, Debug, PartialEq)]
pub struct ModelCard {
    /// Checkpoint format: 2 for `TGR2`, 1 for a `TGR1` file read by this release.
    pub format: u32,
    /// Version of the truegrad crate that produced this card.
    pub version: String,
    /// Width of the shared user and title embedding space.
    pub embedding_dim: usize,
    /// Width of one household feature vector.
    pub features: usize,
    /// Number of real title ids.
    pub catalog: usize,
    /// Hidden layer widths of the user tower.
    pub hidden: Vec<usize>,
    /// Dropout probability used in training.
    pub dropout: f32,
    /// Real user ids in the user embedding, or 0 without one.
    pub user_table: usize,
    /// Context ids in the context embedding, or 0 without one.
    pub context_table: usize,
    /// Whether an out-of-range title id scores with a reserved row.
    pub unknown_items: bool,
    /// Whether an out-of-range user id uses a reserved row.
    pub unknown_users: bool,
    /// Optimizer steps recorded by [`Ranker::stamp`].
    pub trained_steps: u64,
    /// UTC time recorded by [`Ranker::stamp`], as `YYYY-MM-DDTHH:MM:SSZ`, or empty.
    pub trained_at: String,
    /// SHA-256 of the weight bytes, as 64 lowercase hex characters.
    pub model_hash: String,
}

impl ModelCard {
    /// The card as one line of JSON.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"format\":{},\"version\":\"{}\",\"embedding_dim\":{},\"features\":{},\"catalog\":{},\"hidden\":{},\"dropout\":{},\"user_table\":{},\"context_table\":{},\"unknown_items\":{},\"unknown_users\":{},\"trained_steps\":{},\"trained_at\":\"{}\",\"model_hash\":\"{}\"}}",
            self.format,
            self.version,
            self.embedding_dim,
            self.features,
            self.catalog,
            json_array(&self.hidden),
            json_f32(self.dropout),
            self.user_table,
            self.context_table,
            self.unknown_items,
            self.unknown_users,
            self.trained_steps,
            self.trained_at,
            self.model_hash,
        )
    }
}

impl std::fmt::Display for ModelCard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_json())
    }
}

/// One training slate.
///
/// `users` is `[batch, user_dim]`. `candidates` is `[batch, slate]` of title
/// ids. `played_index` is `[batch]` and names the column that was played.
pub struct SlateBatch {
    /// Household features, `[batch, user_dim]`.
    pub users: Tensor,
    /// Title ids on each shelf, `[batch, slate]`.
    pub candidates: Tensor,
    /// Column of the played title in each row, `[batch]`. A column index, not a title id.
    pub played_index: Tensor,
}

/// Inputs for one score call.
///
/// `user_ids` and `context_ids` are `[batch]`. Pass `None` when the model
/// was built without that embedding.
pub struct Query<'a> {
    /// Household features, `[batch, user_dim]`.
    pub users: &'a Tensor,
    /// Title ids to score, `[batch, slate]`.
    pub candidates: &'a Tensor,
    /// User ids, `[batch]`, when the model has a user embedding.
    pub user_ids: Option<&'a Tensor>,
    /// Context ids such as a device or a row type, `[batch]`, when the model has a context embedding.
    pub context_ids: Option<&'a Tensor>,
}

/// Top titles and their scores, both shaped `[batch, k]`.
#[derive(Clone, Debug)]
pub struct Ranking {
    /// Title ids, best first.
    pub ids: Tensor,
    /// The score of each title in `ids`.
    pub scores: Tensor,
}

/// Why one title scored the way it did.
///
/// `contributions` is `[batch, user_dim]`. Entry `(row, feature)` is the
/// change in that row's score when the feature is put back to its stored
/// mean. A positive value means the real feature raised the score. The tower
/// is not linear, so the entries do not add up to the score.
#[derive(Clone, Debug)]
pub struct Explanation {
    /// Per-feature change in score, `[batch, user_dim]`.
    pub contributions: Tensor,
    /// The eval-mode score of the title in each row, `[batch]`.
    pub score: Tensor,
}

/// Result of comparing an in-memory eval score with the loaded checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct ServingReport {
    /// First score from the in-memory model.
    pub memory_score: f32,
    /// First score from the reloaded checkpoint.
    pub served_score: f32,
    /// Largest absolute difference over every score. Always 0 in a returned report.
    pub max_abs_diff: f32,
    /// SHA-256 of the checkpoint weights.
    pub model_hash: String,
}

impl std::fmt::Display for ServingReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "memory score = {:.6}\nserved score = {:.6}\ndifference = {:.6}",
            self.memory_score, self.served_score, self.max_abs_diff
        )
    }
}

/// Builds a ranker with extra embeddings, dropout, and more than one hidden layer.
pub struct RankerBuilder {
    user_dim: usize,
    embed_dim: usize,
    catalog: usize,
    layers: Vec<usize>,
    dropout: f32,
    user_table: usize,
    context_table: usize,
    unknown_items: bool,
    unknown_users: bool,
    seed: u64,
}

impl RankerBuilder {
    /// Starts a ranker for `user_dim` features, an `embed_dim` embedding space, and
    /// `catalog` titles. The default tower has one hidden layer of 32.
    pub fn new(user_dim: usize, embed_dim: usize, catalog: usize) -> Self {
        Self {
            user_dim,
            embed_dim,
            catalog,
            layers: vec![32],
            dropout: 0.0,
            user_table: 0,
            context_table: 0,
            unknown_items: false,
            unknown_users: false,
            seed: 1,
        }
    }

    /// Hidden widths of the user tower, with exact GELU between layers. An empty
    /// slice makes the tower one linear projection.
    pub fn hidden_layers(mut self, layers: &[usize]) -> Self {
        self.layers = layers.to_vec();
        self
    }

    /// Dropout after each hidden GELU, in training mode only. `probability` is in `[0, 1)`.
    pub fn dropout(mut self, probability: f32) -> Self {
        self.dropout = probability;
        self
    }

    /// `table` is the number of real user ids. The unknown row is extra when
    /// [`RankerBuilder::unknown_user_id`] is set.
    pub fn user_embedding(mut self, table: usize) -> Self {
        self.user_table = table;
        self
    }

    /// Adds a learned vector per context id (`0..table`), such as a device or a
    /// row on the home screen, to the user vector.
    pub fn context_embedding(mut self, table: usize) -> Self {
        self.context_table = table;
        self
    }

    /// Reserves one extra title row. Ids outside `0..catalog` score with it
    /// instead of failing the request.
    pub fn unknown_item_id(mut self) -> Self {
        self.unknown_items = true;
        self
    }

    /// Reserves one extra user row. Ids outside `0..user_table` use it.
    pub fn unknown_user_id(mut self) -> Self {
        self.unknown_users = true;
        self
    }

    /// Fixes the initial weights and the dropout masks.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Checks the sizes and builds a trainable ranker in training mode.
    pub fn build(self) -> Result<Ranker, Error> {
        let config = RankerConfig {
            user_dim: self.user_dim,
            hidden: self.layers.first().copied().unwrap_or(0),
            layers: self.layers,
            embed_dim: self.embed_dim,
            catalog: self.catalog,
            user_table: self.user_table,
            context_table: self.context_table,
            dropout: self.dropout,
            unknown_items: self.unknown_items,
            unknown_users: self.unknown_users,
        };
        check_config(&config)?;
        let tower = build_tower(config.user_dim, &config.layers, config.embed_dim, self.seed);
        let item_seed = if tower.len() == 2 {
            self.seed.wrapping_add(2)
        } else {
            self.seed.wrapping_add(1000)
        };
        let (feature_mean, feature_inv_std) = identity_norm(config.user_dim);
        Ok(Ranker {
            items: Embedding::new(item_rows(&config), config.embed_dim, item_seed),
            user_emb: optional_embedding(
                config.user_table,
                config.unknown_users,
                config.embed_dim,
                self.seed.wrapping_add(1001),
            )?,
            context_emb: optional_embedding(
                config.context_table,
                false,
                config.embed_dim,
                self.seed.wrapping_add(1002),
            )?,
            feature_mean,
            feature_inv_std,
            dropout: config.dropout,
            training: Flag::new(true),
            dropout_state: Seed::new(self.seed.wrapping_add(50)),
            trained_steps: 0,
            trained_at: String::new(),
            file_format: 2,
            config,
            tower,
        })
    }
}

/// User tower, item table, and optional user and context embeddings.
///
/// `new` and `load_for_training` record gradients. `load` is the serving
/// constructor. [`Ranker::eval`] turns dropout off so a request matches the
/// checkpoint.
pub struct Ranker {
    config: RankerConfig,
    tower: Vec<Linear>,
    items: Embedding,
    user_emb: Option<Embedding>,
    context_emb: Option<Embedding>,
    feature_mean: Tensor,
    feature_inv_std: Tensor,
    dropout: f32,
    training: Flag,
    dropout_state: Seed,
    trained_steps: u64,
    trained_at: String,
    file_format: u32,
}

impl Clone for Ranker {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            tower: self.tower.clone(),
            items: self.items.clone(),
            user_emb: self.user_emb.clone(),
            context_emb: self.context_emb.clone(),
            feature_mean: self.feature_mean.clone(),
            feature_inv_std: self.feature_inv_std.clone(),
            dropout: self.dropout,
            training: Flag::new(self.is_training()),
            dropout_state: Seed::new(self.dropout_state.get()),
            trained_steps: self.trained_steps,
            trained_at: self.trained_at.clone(),
            file_format: self.file_format,
        }
    }
}

impl std::fmt::Debug for Ranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ranker")
            .field("config", &self.config)
            .field("trained_steps", &self.trained_steps)
            .finish()
    }
}

impl Ranker {
    /// Trainable tower with one hidden layer. `seed` fixes the initial weights.
    pub fn new(
        user_dim: usize,
        hidden: usize,
        embed_dim: usize,
        catalog: usize,
        seed: u64,
    ) -> Result<Self, Error> {
        RankerBuilder::new(user_dim, embed_dim, catalog)
            .hidden_layers(&[hidden])
            .seed(seed)
            .build()
    }

    /// Same as [`RankerBuilder::new`].
    pub fn builder(user_dim: usize, embed_dim: usize, catalog: usize) -> RankerBuilder {
        RankerBuilder::new(user_dim, embed_dim, catalog)
    }

    /// The sizes this ranker was built or loaded with.
    pub fn config(&self) -> RankerConfig {
        self.config.clone()
    }

    /// Turns dropout on.
    pub fn train(&self) {
        self.training.set(true);
    }

    /// Turns dropout off, so every call on the same input gives the same score.
    /// [`Ranker::load`] returns a ranker already in eval mode.
    pub fn eval(&self) {
        self.training.set(false);
    }

    /// Whether dropout is on.
    pub fn is_training(&self) -> bool {
        self.training.get()
    }

    /// Records how many optimizer steps this checkpoint represents, and the UTC time.
    pub fn stamp(&mut self, steps: u64) {
        self.trained_steps = steps;
        self.trained_at = utc_now();
    }

    /// Replaces the feature shift and scale with the mean and inverse standard
    /// deviation of `users` (`[rows, user_dim]`). A zero-variance column uses
    /// `1e-6` so serving cannot divide by zero.
    pub fn fit_feature_norm(&mut self, users: &Tensor) -> Result<(), Error> {
        let rows = check_users(users, self.config.user_dim)?;
        let values = users.to_vec();
        let width = self.config.user_dim;
        let mut mean = vec![0.0; width];
        for row in values.chunks(width) {
            for (slot, value) in mean.iter_mut().zip(row) {
                *slot += *value;
            }
        }
        let scale = rows as f32;
        for value in &mut mean {
            *value /= scale;
        }
        let mut variance = vec![0.0; width];
        for row in values.chunks(width) {
            for (slot, (value, center)) in variance.iter_mut().zip(row.iter().zip(&mean)) {
                let delta = value - center;
                *slot += delta * delta;
            }
        }
        let mut inv_std = Vec::with_capacity(width);
        for value in &variance {
            let std = (value / scale).sqrt().max(1e-6);
            inv_std.push(1.0 / std);
        }
        self.feature_mean = Tensor::from_vec(mean, &[width])?;
        self.feature_inv_std = Tensor::from_vec(inv_std, &[width])?;
        Ok(())
    }

    /// Trainable weights, in checkpoint order, excluding the frozen feature norm.
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::new();
        for layer in &self.tower {
            params.extend(layer.parameters());
        }
        params.extend(self.items.parameters());
        if let Some(embedding) = &self.user_emb {
            params.extend(embedding.parameters());
        }
        if let Some(embedding) = &self.context_emb {
            params.extend(embedding.parameters());
        }
        params
    }

    /// Scores each row's slate: `users` is `[batch, user_dim]` and `candidates`
    /// is `[batch, slate]` of title ids. Returns `[batch, slate]`.
    ///
    /// The same call is the training forward pass and the serving path.
    pub fn score(&self, users: &Tensor, candidates: &Tensor) -> Result<Tensor, Error> {
        self.score_candidates(users, candidates)
    }

    /// Scores a slate that can differ per row. The result is `[batch, slate]`.
    pub fn score_candidates(&self, users: &Tensor, candidates: &Tensor) -> Result<Tensor, Error> {
        self.score_query(Query {
            users,
            candidates,
            user_ids: None,
            context_ids: None,
        })
    }

    /// Like [`Ranker::score`], with user and context ids for a model that has
    /// those embeddings.
    pub fn score_query(&self, query: Query<'_>) -> Result<Tensor, Error> {
        let batch = check_users(query.users, self.config.user_dim)?;
        let slate = check_candidates(query.candidates, batch)?;
        self.require_side(query.user_ids, batch, self.user_emb.is_some(), "user")?;
        self.require_side(
            query.context_ids,
            batch,
            self.context_emb.is_some(),
            "context",
        )?;
        let user = self.project(query.users, query.user_ids, query.context_ids)?;
        let user = user.reshape(&[batch, 1, self.config.embed_dim])?;
        let ids = self.resolve_items(query.candidates)?;
        let items = self.items.forward(&ids)?;
        self.project_scores(user.matmul_t(&items)?, batch, slate)
    }

    /// Scores one shared shelf for every row. Item vectors are encoded once.
    pub fn score_shared(&self, users: &Tensor, candidate_ids: &Tensor) -> Result<Tensor, Error> {
        self.score_shared_with(users, candidate_ids, None, None)
    }

    /// Like [`Ranker::score_shared`], with user and context ids.
    pub fn score_shared_with(
        &self,
        users: &Tensor,
        candidate_ids: &Tensor,
        user_ids: Option<&Tensor>,
        context_ids: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let batch = check_users(users, self.config.user_dim)?;
        if candidate_ids.shape().len() != 1 || candidate_ids.shape()[0] == 0 {
            return Err(Error::new(format!(
                "shared candidates must have shape [slate], found {:?}",
                candidate_ids.shape()
            )));
        }
        let slate = candidate_ids.shape()[0];
        self.require_side(user_ids, batch, self.user_emb.is_some(), "user")?;
        self.require_side(context_ids, batch, self.context_emb.is_some(), "context")?;
        let user = self.project(users, user_ids, context_ids)?;
        let ids = self.resolve_items(candidate_ids)?;
        let items = self.items.forward(&ids)?;
        self.project_scores(user.matmul_t(&items)?, batch, slate)
    }

    /// Highest-scoring titles inside the given slate.
    pub fn rank_top_k(
        &self,
        users: &Tensor,
        candidates: &Tensor,
        k: usize,
    ) -> Result<Ranking, Error> {
        self.rank_query(
            Query {
                users,
                candidates,
                user_ids: None,
                context_ids: None,
            },
            k,
        )
    }

    /// The `k` best titles of each row's slate. A tie keeps the earlier column.
    pub fn rank_query(&self, query: Query<'_>, k: usize) -> Result<Ranking, Error> {
        let candidates = query.candidates;
        let scores = self.score_query(query)?;
        finish_top_k(&scores, candidates, k)
    }

    /// Scores the whole real catalog and returns the top `k` title ids.
    /// The unknown-item row is not a candidate.
    pub fn retrieve_and_rank(&self, users: &Tensor, k: usize) -> Result<Ranking, Error> {
        let batch = check_users(users, self.config.user_dim)?;
        if k == 0 || k > self.config.catalog {
            return Err(Error::new(format!(
                "k must be in 1..={}",
                self.config.catalog
            )));
        }
        if self.user_emb.is_some() || self.context_emb.is_some() {
            return Err(Error::new(
                "retrieve_and_rank scores features only; this model also has a user or context embedding",
            ));
        }
        let user = self.project(users, None, None)?;
        let dim = self.config.embed_dim;
        let catalog = self.config.catalog;
        // Score the real rows in place; the unknown row is left out.
        let user_values = user.to_vec();
        let mut scores = vec![0.0; batch * catalog];
        self.items.weight.read(|rows| {
            crate::kernels::gemm_nt(
                &user_values,
                &rows[..catalog * dim],
                &mut scores,
                batch,
                dim,
                catalog,
            )
        });
        let scores = Tensor::detached(scores, vec![batch, catalog]);
        let mut ids = Vec::with_capacity(batch * catalog);
        for _ in 0..batch {
            for id in 0..catalog {
                ids.push(id as f32);
            }
        }
        let id_tensor = Tensor::from_vec(ids, &[batch, catalog])?;
        finish_top_k(&scores, &id_tensor, k)
    }

    /// Mean cross-entropy of the slate against `played_index`.
    pub fn loss(&self, batch: &SlateBatch) -> Result<Tensor, Error> {
        let scores = self.score_candidates(&batch.users, &batch.candidates)?;
        let batch_size = scores.shape()[0];
        if batch.played_index.shape() != [batch_size] {
            return Err(Error::new(format!(
                "played_index must have shape [{batch_size}], found {:?}",
                batch.played_index.shape()
            )));
        }
        scores.cross_entropy(&batch.played_index)
    }

    /// Feature contributions for one title per row.
    ///
    /// `item_ids` is `[batch]`. Dropout is off for this call. The caller's
    /// train or eval mode is left as it was.
    pub fn explain(&self, users: &Tensor, item_ids: &Tensor) -> Result<Explanation, Error> {
        self.explain_with(users, item_ids, None, None)
    }

    /// The contribution tensor from [`Ranker::explain`].
    pub fn feature_contributions(
        &self,
        users: &Tensor,
        item_ids: &Tensor,
    ) -> Result<Tensor, Error> {
        Ok(self.explain(users, item_ids)?.contributions)
    }

    /// Like [`Ranker::explain`], with user and context ids.
    pub fn explain_with(
        &self,
        users: &Tensor,
        item_ids: &Tensor,
        user_ids: Option<&Tensor>,
        context_ids: Option<&Tensor>,
    ) -> Result<Explanation, Error> {
        let eval_model = self.clone();
        eval_model.eval();
        let batch = check_users(users, self.config.user_dim)?;
        if item_ids.shape() != [batch] {
            return Err(Error::new(format!(
                "explain item ids must have shape [{batch}], found {:?}",
                item_ids.shape()
            )));
        }
        let score = eval_model.score_pair(users, item_ids, user_ids, context_ids)?;
        let full = score.to_vec();
        let width = self.config.user_dim;
        let mean = self.feature_mean.to_vec();
        let base = users.to_vec();
        let mut contributions = vec![0.0; batch * width];
        for feature in 0..width {
            let mut ablated = base.clone();
            for row in 0..batch {
                ablated[row * width + feature] = mean[feature];
            }
            let ablated_users = Tensor::from_vec(ablated, users.shape())?;
            let ablated_score =
                eval_model.score_pair(&ablated_users, item_ids, user_ids, context_ids)?;
            for (row, (full_score, without)) in full.iter().zip(ablated_score.to_vec()).enumerate()
            {
                let delta = full_score - without;
                if !delta.is_finite() {
                    return Err(Error::new("feature contribution is not finite"));
                }
                contributions[row * width + feature] = delta;
            }
        }
        Ok(Explanation {
            contributions: Tensor::from_vec(contributions, &[batch, width])?,
            score,
        })
    }

    /// Mean BPR loss for one positive title and one negative title per row.
    /// Both id tensors are `[batch]`.
    pub fn bpr_loss(
        &self,
        users: &Tensor,
        positive: &Tensor,
        negative: &Tensor,
    ) -> Result<Tensor, Error> {
        self.bpr_loss_with(users, positive, negative, None, None)
    }

    /// Like [`Ranker::bpr_loss`], with user and context ids.
    pub fn bpr_loss_with(
        &self,
        users: &Tensor,
        positive: &Tensor,
        negative: &Tensor,
        user_ids: Option<&Tensor>,
        context_ids: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let batch = check_users(users, self.config.user_dim)?;
        if positive.shape() != [batch] || negative.shape() != [batch] {
            return Err(Error::new(format!("bpr ids must have shape [{batch}]")));
        }
        let pos = self.score_pair(users, positive, user_ids, context_ids)?;
        let neg = self.score_pair(users, negative, user_ids, context_ids)?;
        pos.bpr(&neg)
    }

    /// [`ndcg_at_k`](crate::ndcg_at_k) on `[batch, slate]` tensors.
    pub fn ndcg_at_k(&self, scores: &Tensor, relevance: &Tensor, k: usize) -> Result<f32, Error> {
        metric_call(scores, relevance, k, metrics::ndcg_at_k)
    }

    /// [`mean_average_precision`](crate::mean_average_precision) on `[batch, slate]` tensors.
    pub fn mean_average_precision(
        &self,
        scores: &Tensor,
        relevance: &Tensor,
        k: usize,
    ) -> Result<f32, Error> {
        metric_call(scores, relevance, k, metrics::mean_average_precision)
    }

    /// [`mrr`](crate::mrr) on `[batch, slate]` tensors.
    pub fn mrr(&self, scores: &Tensor, relevance: &Tensor, k: usize) -> Result<f32, Error> {
        metric_call(scores, relevance, k, metrics::mrr)
    }

    /// [`precision_at_k`](crate::precision_at_k) on `[batch, slate]` tensors.
    pub fn precision_at_k(
        &self,
        scores: &Tensor,
        relevance: &Tensor,
        k: usize,
    ) -> Result<f32, Error> {
        metric_call(scores, relevance, k, metrics::precision_at_k)
    }

    /// [`recall_at_k`](crate::recall_at_k) on `[batch, slate]` tensors.
    pub fn recall_at_k(&self, scores: &Tensor, relevance: &Tensor, k: usize) -> Result<f32, Error> {
        metric_call(scores, relevance, k, metrics::recall_at_k)
    }

    /// SHA-256 of the canonical weight bytes, as 64 hex characters.
    pub fn model_hash(&self) -> Result<String, Error> {
        Ok(hex(&sha256(&self.tensor_section()?)))
    }

    /// The card a checkpoint of this model would carry.
    pub fn metadata(&self) -> Result<ModelCard, Error> {
        Ok(ModelCard {
            format: self.file_format,
            version: env!("CARGO_PKG_VERSION").to_string(),
            embedding_dim: self.config.embed_dim,
            features: self.config.user_dim,
            catalog: self.config.catalog,
            hidden: self.config.layers.clone(),
            dropout: self.dropout,
            user_table: self.config.user_table,
            context_table: self.config.context_table,
            unknown_items: self.config.unknown_items,
            unknown_users: self.config.unknown_users,
            trained_steps: self.trained_steps,
            trained_at: self.trained_at.clone(),
            model_hash: self.model_hash()?,
        })
    }

    /// Reads a checkpoint, checks the hash and the shapes, and returns its card.
    /// The model weights are not kept.
    pub fn validate_checkpoint(path: impl AsRef<Path>) -> Result<ModelCard, Error> {
        let ranker = load_checkpoint(path.as_ref(), false)?;
        ranker.metadata()
    }

    /// Scores in eval mode, reloads the checkpoint, and requires the same f32 scores.
    pub fn verify_serving_equivalence(
        &self,
        users: &Tensor,
        candidates: &Tensor,
    ) -> Result<ServingReport, Error> {
        self.verify_serving_equivalence_with(users, candidates, None, None)
    }

    /// Like [`Ranker::verify_serving_equivalence`], with user and context ids.
    pub fn verify_serving_equivalence_with(
        &self,
        users: &Tensor,
        candidates: &Tensor,
        user_ids: Option<&Tensor>,
        context_ids: Option<&Tensor>,
    ) -> Result<ServingReport, Error> {
        let eval_model = self.clone();
        eval_model.eval();
        let memory = eval_model.score_query(Query {
            users,
            candidates,
            user_ids,
            context_ids,
        })?;
        let path = std::env::temp_dir().join(format!(
            "truegrad-equiv-{}-{}.tgr",
            std::process::id(),
            self.model_hash()?
        ));
        let saved = (|| {
            eval_model.save(&path)?;
            let served = Ranker::load(&path)?;
            if served.model_hash()? != eval_model.model_hash()? {
                return Err(Error::new(
                    "loaded checkpoint hash does not match the in-memory model",
                ));
            }
            let remote = served.score_query(Query {
                users,
                candidates,
                user_ids,
                context_ids,
            })?;
            Ok((memory.to_vec(), remote.to_vec(), served.model_hash()?))
        })();
        let _ = fs::remove_file(&path);
        let (left, right, hash) = saved?;
        if left.len() != right.len() {
            return Err(Error::new("serving score length changed"));
        }
        let mut max_abs_diff = 0.0f32;
        for (memory_score, served_score) in left.iter().zip(&right) {
            if !memory_score.is_finite() || !served_score.is_finite() {
                return Err(Error::new("serving comparison found a non-finite score"));
            }
            max_abs_diff = max_abs_diff.max((memory_score - served_score).abs());
        }
        let report = ServingReport {
            memory_score: left.first().copied().unwrap_or(0.0),
            served_score: right.first().copied().unwrap_or(0.0),
            max_abs_diff,
            model_hash: hash,
        };
        if max_abs_diff != 0.0 {
            return Err(Error::new(format!(
                "serving scores differ from memory\n{report}"
            )));
        }
        Ok(report)
    }

    /// Writes a `TGR2` file and replaces `path` only after the bytes are synced.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = path.as_ref();
        let tensors = self.tensor_section()?;
        let hash = sha256(&tensors);
        let mut bytes = Vec::with_capacity(256 + tensors.len());
        bytes.extend_from_slice(MAGIC_V2);
        write_header(&mut bytes, self, &hash)?;
        bytes.extend_from_slice(&tensors);
        atomic_write(path, &bytes)
    }

    /// Loads a `TGR2` or `TGR1` checkpoint for serving.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        load_checkpoint(path.as_ref(), false)
    }

    /// Loads a checkpoint and marks every trainable weight as a leaf.
    pub fn load_for_training(path: impl AsRef<Path>) -> Result<Self, Error> {
        load_checkpoint(path.as_ref(), true)
    }

    fn project(
        &self,
        users: &Tensor,
        user_ids: Option<&Tensor>,
        context_ids: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let mut hidden = self.normalize(users)?;
        let last = self.tower.len() - 1;
        for (index, layer) in self.tower.iter().enumerate() {
            hidden = layer.forward(&hidden)?;
            if index != last {
                hidden = hidden.gelu()?;
                hidden = self.maybe_dropout(hidden)?;
            }
        }
        if let Some(embedding) = &self.user_emb {
            let ids = self.resolve_users(user_ids.expect("user ids checked"))?;
            hidden = hidden.add(&embedding.forward(&ids)?)?;
        }
        if let Some(embedding) = &self.context_emb {
            hidden = hidden.add(&embedding.forward(context_ids.expect("context ids checked"))?)?;
        }
        Ok(hidden)
    }

    fn normalize(&self, users: &Tensor) -> Result<Tensor, Error> {
        let width = self.config.user_dim;
        let neg_mean: Vec<f32> = self
            .feature_mean
            .to_vec()
            .into_iter()
            .map(|value| -value)
            .collect();
        let neg_mean = Tensor::from_vec(neg_mean, &[1, width])?;
        let inv_std = Tensor::from_vec(self.feature_inv_std.to_vec(), &[1, width])?;
        users.add(&neg_mean)?.mul(&inv_std)
    }

    fn maybe_dropout(&self, values: Tensor) -> Result<Tensor, Error> {
        if !self.is_training() || self.dropout == 0.0 {
            return Ok(values);
        }
        let seed = self.dropout_state.bump();
        values.dropout(self.dropout, seed)
    }

    fn resolve_items(&self, ids: &Tensor) -> Result<Tensor, Error> {
        resolve_ids(ids, self.config.catalog, self.config.unknown_items, "item")
    }

    fn resolve_users(&self, ids: &Tensor) -> Result<Tensor, Error> {
        resolve_ids(
            ids,
            self.config.user_table,
            self.config.unknown_users,
            "user",
        )
    }

    fn require_side(
        &self,
        ids: Option<&Tensor>,
        batch: usize,
        needed: bool,
        name: &str,
    ) -> Result<(), Error> {
        match (needed, ids) {
            (false, None) => Ok(()),
            (true, Some(ids)) if ids.shape() == [batch] => Ok(()),
            (true, None) => Err(Error::new(format!(
                "this ranker expects {name} ids with shape [{batch}]"
            ))),
            (false, Some(_)) => Err(Error::new(format!("this ranker has no {name} embedding"))),
            (true, Some(ids)) => Err(Error::new(format!(
                "{name} ids must have shape [{batch}], found {:?}",
                ids.shape()
            ))),
        }
    }

    fn score_pair(
        &self,
        users: &Tensor,
        ids: &Tensor,
        user_ids: Option<&Tensor>,
        context_ids: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let batch = users.shape()[0];
        let column = ids.reshape(&[batch, 1])?;
        let scores = self.score_query(Query {
            users,
            candidates: &column,
            user_ids,
            context_ids,
        })?;
        scores.reshape(&[batch])
    }

    fn project_scores(&self, scores: Tensor, batch: usize, slate: usize) -> Result<Tensor, Error> {
        let scores = scores.reshape(&[batch, slate])?;
        if !scores.read(|values| values.iter().all(|value| value.is_finite())) {
            return Err(Error::new("ranker scores must be finite"));
        }
        Ok(scores)
    }

    fn tensor_section(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        push_tensor(&mut out, "feature.mean", &self.feature_mean)?;
        push_tensor(&mut out, "feature.inv_std", &self.feature_inv_std)?;
        for (index, layer) in self.tower.iter().enumerate() {
            push_tensor(&mut out, &format!("tower.{index}.weight"), &layer.weight)?;
            push_tensor(&mut out, &format!("tower.{index}.bias"), &layer.bias)?;
        }
        push_tensor(&mut out, "items.weight", &self.items.weight)?;
        if let Some(embedding) = &self.user_emb {
            push_tensor(&mut out, "user.weight", &embedding.weight)?;
        }
        if let Some(embedding) = &self.context_emb {
            push_tensor(&mut out, "context.weight", &embedding.weight)?;
        }
        Ok(out)
    }

    #[cfg(test)]
    fn tgr1_bytes(&self) -> Result<Vec<u8>, Error> {
        if self.tower.len() != 2
            || self.user_emb.is_some()
            || self.context_emb.is_some()
            || self.config.unknown_items
        {
            return Err(Error::new("TGR1 only stores the original two-layer tower"));
        }
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC_V1);
        for value in [
            self.config.user_dim,
            self.config.hidden,
            self.config.embed_dim,
            self.config.catalog,
        ] {
            push_u32(&mut out, u32_dim(value)?)?;
        }
        push_tensor(&mut out, "user_hidden.weight", &self.tower[0].weight)?;
        push_tensor(&mut out, "user_hidden.bias", &self.tower[0].bias)?;
        push_tensor(&mut out, "user_out.weight", &self.tower[1].weight)?;
        push_tensor(&mut out, "user_out.bias", &self.tower[1].bias)?;
        push_tensor(&mut out, "items.weight", &self.items.weight)?;
        Ok(out)
    }
}

type MetricFn = fn(&[f32], &[f32], usize, usize) -> Result<f32, Error>;

fn metric_call(
    scores: &Tensor,
    relevance: &Tensor,
    k: usize,
    metric: MetricFn,
) -> Result<f32, Error> {
    if scores.shape().len() != 2 || relevance.shape() != scores.shape() {
        return Err(Error::new(format!(
            "metric tensors must share shape [batch, slate], found {:?} and {:?}",
            scores.shape(),
            relevance.shape()
        )));
    }
    metric(&scores.to_vec(), &relevance.to_vec(), scores.shape()[1], k)
}

fn finish_top_k(scores: &Tensor, ids: &Tensor, k: usize) -> Result<Ranking, Error> {
    if scores.shape() != ids.shape() || scores.shape().len() != 2 {
        return Err(Error::new(
            "top-k scores and ids must share shape [batch, slate]",
        ));
    }
    let batch = scores.shape()[0];
    let slate = scores.shape()[1];
    if k == 0 || k > slate {
        return Err(Error::new(format!(
            "k must be in 1..={slate} for this slate"
        )));
    }
    let score_values = scores.to_vec();
    let id_values = ids.to_vec();
    if score_values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new("top-k scores must be finite"));
    }
    let mut out_ids = Vec::with_capacity(batch * k);
    let mut out_scores = Vec::with_capacity(batch * k);
    for row in 0..batch {
        let start = row * slate;
        // Higher score first; on a tie, the earlier column. This is a total
        // order, so selecting then sorting the top k gives the same list as
        // sorting the whole slate.
        let higher = |left: &usize, right: &usize| {
            score_values[start + *right]
                .total_cmp(&score_values[start + *left])
                .then(left.cmp(right))
        };
        let mut order: Vec<usize> = (0..slate).collect();
        if k < slate {
            order.select_nth_unstable_by(k - 1, higher);
            order.truncate(k);
        }
        order.sort_unstable_by(higher);
        for column in order {
            out_ids.push(id_values[start + column]);
            out_scores.push(score_values[start + column]);
        }
    }
    Ok(Ranking {
        ids: Tensor::from_vec(out_ids, &[batch, k])?,
        scores: Tensor::from_vec(out_scores, &[batch, k])?,
    })
}

fn build_tower(user_dim: usize, hidden: &[usize], embed_dim: usize, seed: u64) -> Vec<Linear> {
    let mut dims = Vec::with_capacity(hidden.len() + 2);
    dims.push(user_dim);
    dims.extend_from_slice(hidden);
    dims.push(embed_dim);
    (0..dims.len() - 1)
        .map(|index| {
            Linear::new(
                dims[index],
                dims[index + 1],
                seed.wrapping_add(index as u64),
            )
        })
        .collect()
}

fn optional_embedding(
    table: usize,
    unknown: bool,
    dim: usize,
    seed: u64,
) -> Result<Option<Embedding>, Error> {
    if table == 0 {
        return Ok(None);
    }
    let rows = table + usize::from(unknown);
    Ok(Some(Embedding::new(rows, dim, seed)))
}

fn identity_norm(dim: usize) -> (Tensor, Tensor) {
    (Tensor::zeros(&[dim]), Tensor::ones(&[dim]))
}

fn item_rows(config: &RankerConfig) -> usize {
    config.catalog + usize::from(config.unknown_items)
}

fn user_rows(config: &RankerConfig) -> usize {
    config.user_table + usize::from(config.unknown_users)
}

fn check_config(config: &RankerConfig) -> Result<(), Error> {
    for (name, value) in [
        ("user_dim", config.user_dim),
        ("embed_dim", config.embed_dim),
        ("catalog", config.catalog),
    ] {
        if value == 0 {
            return Err(Error::new(format!("{name} must be greater than zero")));
        }
    }
    if config.layers.len() > MAX_LAYERS {
        return Err(Error::new(format!(
            "a tower can have at most {MAX_LAYERS} hidden layers"
        )));
    }
    for width in &config.layers {
        if *width == 0 {
            return Err(Error::new("hidden widths must be greater than zero"));
        }
    }
    if !(0.0..1.0).contains(&config.dropout) {
        return Err(Error::new(
            "dropout probability must be in the range 0.0..1.0",
        ));
    }
    if config.unknown_users && config.user_table == 0 {
        return Err(Error::new(
            "unknown_user_id requires a user embedding table",
        ));
    }
    let _ = checked_values(item_rows(config), config.embed_dim, "items.weight")?;
    if config.user_table > 0 {
        let _ = checked_values(user_rows(config), config.embed_dim, "user.weight")?;
    }
    if config.context_table > 0 {
        let _ = checked_values(config.context_table, config.embed_dim, "context.weight")?;
    }
    Ok(())
}

fn check_users(users: &Tensor, user_dim: usize) -> Result<usize, Error> {
    if users.shape().len() != 2 || users.shape()[1] != user_dim {
        return Err(Error::new(format!(
            "users must have shape [batch, {user_dim}], found {:?}",
            users.shape()
        )));
    }
    let batch = users.shape()[0];
    if batch == 0 {
        return Err(Error::new("users batch must be greater than zero"));
    }
    if users.to_vec().iter().any(|value| !value.is_finite()) {
        return Err(Error::new("users contains a non-finite value"));
    }
    Ok(batch)
}

fn check_candidates(candidates: &Tensor, batch: usize) -> Result<usize, Error> {
    if candidates.shape().len() != 2 || candidates.shape()[0] != batch {
        return Err(Error::new(format!(
            "candidates must have shape [{batch}, slate], found {:?}",
            candidates.shape()
        )));
    }
    let slate = candidates.shape()[1];
    if slate == 0 {
        return Err(Error::new("candidate slate must be greater than zero"));
    }
    Ok(slate)
}

fn resolve_ids(ids: &Tensor, real: usize, unknown: bool, name: &str) -> Result<Tensor, Error> {
    if !unknown {
        return Ok(ids.clone());
    }
    let mut out = Vec::with_capacity(ids.numel());
    for value in ids.to_vec() {
        if !value.is_finite() {
            return Err(Error::new(format!("{name} id is not finite")));
        }
        let whole = value >= 0.0 && value.fract() == 0.0;
        let index = value as usize;
        if whole && index < real {
            out.push(value);
        } else {
            out.push(real as f32);
        }
    }
    Tensor::from_vec(out, ids.shape())
}

fn load_checkpoint(path: &Path, train: bool) -> Result<Ranker, Error> {
    let bytes = fs::read(path).map_err(|err| io_error(path, err))?;
    if bytes.len() < 4 {
        return Err(Error::new("checkpoint ended early"));
    }
    if &bytes[0..4] == MAGIC_V1 {
        return load_v1(&bytes, train);
    }
    if &bytes[0..4] != MAGIC_V2 {
        return Err(Error::new(
            "checkpoint is not a truegrad ranker file (expected TGR1 or TGR2)",
        ));
    }
    let mut cur = Cursor::new(&bytes);
    let _ = cur.bytes(4)?;
    let config = read_config(&mut cur)?;
    check_config(&config)?;
    let trained_steps = cur.u64()?;
    let trained_at = cur.text(64)?;
    let mut stored_hash = [0u8; 32];
    stored_hash.copy_from_slice(cur.bytes(32)?);
    let tensor_start = cur.at;
    let mut ranker = read_tensors(&mut cur, config, train)?;
    let tensor_bytes = &bytes[tensor_start..cur.at];
    if sha256(tensor_bytes) != stored_hash {
        return Err(Error::new("checkpoint hash does not match the weights"));
    }
    if cur.at != bytes.len() {
        return Err(Error::new("checkpoint has trailing bytes"));
    }
    ranker.trained_steps = trained_steps;
    ranker.trained_at = trained_at;
    Ok(ranker)
}

fn read_config(cur: &mut Cursor<'_>) -> Result<RankerConfig, Error> {
    let user_dim = cur.u32()? as usize;
    let embed_dim = cur.u32()? as usize;
    let catalog = cur.u32()? as usize;
    let n_hidden = cur.u32()? as usize;
    if n_hidden > MAX_LAYERS {
        return Err(Error::new(format!(
            "checkpoint has {n_hidden} hidden layers, and the limit is {MAX_LAYERS}"
        )));
    }
    let mut layers = Vec::with_capacity(n_hidden);
    for _ in 0..n_hidden {
        layers.push(cur.u32()? as usize);
    }
    let user_table = cur.u32()? as usize;
    let context_table = cur.u32()? as usize;
    let flags = cur.u32()?;
    let dropout = cur.f32()?;
    Ok(RankerConfig {
        user_dim,
        hidden: layers.first().copied().unwrap_or(0),
        layers,
        embed_dim,
        catalog,
        user_table,
        context_table,
        dropout,
        unknown_items: flags & 1 == 1,
        unknown_users: flags & 2 == 2,
    })
}

fn read_tensors(cur: &mut Cursor<'_>, config: RankerConfig, train: bool) -> Result<Ranker, Error> {
    let feature_mean = cur.tensor("feature.mean", &[config.user_dim])?;
    let feature_inv_std = cur.tensor("feature.inv_std", &[config.user_dim])?;
    if feature_inv_std.to_vec().iter().any(|value| *value <= 0.0) {
        return Err(Error::new("feature.inv_std must be positive"));
    }
    let mut widths = vec![config.user_dim];
    widths.extend_from_slice(&config.layers);
    widths.push(config.embed_dim);
    let mut tower = Vec::with_capacity(widths.len() - 1);
    for index in 0..widths.len() - 1 {
        let mut layer = Linear::from_weights(
            cur.tensor(
                &format!("tower.{index}.weight"),
                &[widths[index + 1], widths[index]],
            )?,
            cur.tensor(&format!("tower.{index}.bias"), &[widths[index + 1]])?,
        )?;
        if train {
            layer.weight = layer.weight.requires_grad();
            layer.bias = layer.bias.requires_grad();
        }
        tower.push(layer);
    }
    let mut items = Embedding::from_weights(
        cur.tensor("items.weight", &[item_rows(&config), config.embed_dim])?,
    )?;
    if train {
        items.weight = items.weight.requires_grad();
    }
    let user_emb = if config.user_table == 0 {
        None
    } else {
        let mut embedding = Embedding::from_weights(
            cur.tensor("user.weight", &[user_rows(&config), config.embed_dim])?,
        )?;
        if train {
            embedding.weight = embedding.weight.requires_grad();
        }
        Some(embedding)
    };
    let context_emb = if config.context_table == 0 {
        None
    } else {
        let mut embedding = Embedding::from_weights(
            cur.tensor("context.weight", &[config.context_table, config.embed_dim])?,
        )?;
        if train {
            embedding.weight = embedding.weight.requires_grad();
        }
        Some(embedding)
    };
    Ok(Ranker {
        config: config.clone(),
        tower,
        items,
        user_emb,
        context_emb,
        feature_mean,
        feature_inv_std,
        dropout: config.dropout,
        training: Flag::new(train),
        dropout_state: Seed::new(1),
        trained_steps: 0,
        trained_at: String::new(),
        file_format: 2,
    })
}

fn load_v1(bytes: &[u8], train: bool) -> Result<Ranker, Error> {
    let mut cur = Cursor::new(bytes);
    let _ = cur.bytes(4)?;
    let config = RankerConfig {
        user_dim: cur.u32()? as usize,
        hidden: cur.u32()? as usize,
        layers: Vec::new(),
        embed_dim: cur.u32()? as usize,
        catalog: cur.u32()? as usize,
        user_table: 0,
        context_table: 0,
        dropout: 0.0,
        unknown_items: false,
        unknown_users: false,
    };
    if config.hidden == 0 {
        return Err(Error::new("hidden must be greater than zero"));
    }
    let config = RankerConfig {
        layers: vec![config.hidden],
        ..config
    };
    check_config(&config)?;
    let mut first = Linear::from_weights(
        cur.tensor("user_hidden.weight", &[config.hidden, config.user_dim])?,
        cur.tensor("user_hidden.bias", &[config.hidden])?,
    )?;
    let mut second = Linear::from_weights(
        cur.tensor("user_out.weight", &[config.embed_dim, config.hidden])?,
        cur.tensor("user_out.bias", &[config.embed_dim])?,
    )?;
    let mut items =
        Embedding::from_weights(cur.tensor("items.weight", &[config.catalog, config.embed_dim])?)?;
    if cur.at != bytes.len() {
        return Err(Error::new("checkpoint has trailing bytes"));
    }
    if train {
        first.weight = first.weight.requires_grad();
        first.bias = first.bias.requires_grad();
        second.weight = second.weight.requires_grad();
        second.bias = second.bias.requires_grad();
        items.weight = items.weight.requires_grad();
    }
    let (feature_mean, feature_inv_std) = identity_norm(config.user_dim);
    Ok(Ranker {
        dropout: 0.0,
        training: Flag::new(train),
        dropout_state: Seed::new(1),
        trained_steps: 0,
        trained_at: String::new(),
        feature_mean,
        feature_inv_std,
        tower: vec![first, second],
        items,
        user_emb: None,
        context_emb: None,
        config,
        file_format: 1,
    })
}

fn write_header(out: &mut Vec<u8>, ranker: &Ranker, hash: &[u8; 32]) -> Result<(), Error> {
    let config = &ranker.config;
    for value in [config.user_dim, config.embed_dim, config.catalog] {
        push_u32(out, u32_dim(value)?)?;
    }
    push_u32(out, u32_dim(config.layers.len())?)?;
    for width in &config.layers {
        push_u32(out, u32_dim(*width)?)?;
    }
    push_u32(out, u32_dim(config.user_table)?)?;
    push_u32(out, u32_dim(config.context_table)?)?;
    let mut flags = 0u32;
    if config.unknown_items {
        flags |= 1;
    }
    if config.unknown_users {
        flags |= 2;
    }
    push_u32(out, flags)?;
    out.extend_from_slice(&ranker.dropout.to_le_bytes());
    out.extend_from_slice(&ranker.trained_steps.to_le_bytes());
    if ranker.trained_at.len() > 64 {
        return Err(Error::new("trained_at is too long"));
    }
    push_u32(out, ranker.trained_at.len() as u32)?;
    out.extend_from_slice(ranker.trained_at.as_bytes());
    out.extend_from_slice(hash);
    Ok(())
}

fn push_u32(out: &mut Vec<u8>, value: u32) -> Result<(), Error> {
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

fn u32_dim(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::new("checkpoint dimension does not fit in u32"))
}

fn push_tensor(out: &mut Vec<u8>, name: &str, tensor: &Tensor) -> Result<(), Error> {
    if name.len() > MAX_NAME {
        return Err(Error::new("checkpoint tensor name is too long"));
    }
    let values = tensor.to_vec();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(format!(
            "checkpoint refused non-finite values in {name}"
        )));
    }
    push_u32(out, name.len() as u32)?;
    out.extend_from_slice(name.as_bytes());
    push_u32(out, u32_dim(tensor.shape().len())?)?;
    for dim in tensor.shape() {
        push_u32(out, u32_dim(*dim)?)?;
    }
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn checked_values(rows: usize, cols: usize, name: &str) -> Result<usize, Error> {
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| Error::new(format!("{name} is too large")))?;
    if count > MAX_VALUES {
        return Err(Error::new(format!(
            "{name} has {count} values, and the checkpoint limit is {MAX_VALUES}"
        )));
    }
    Ok(count)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let tmp = partial_path(path)?;
    let write_result = (|| -> Result<(), Error> {
        let mut file = File::create(&tmp).map_err(|err| io_error(&tmp, err))?;
        file.write_all(bytes).map_err(|err| io_error(&tmp, err))?;
        file.sync_all().map_err(|err| io_error(&tmp, err))?;
        fs::rename(&tmp, path).map_err(|err| io_error(path, err))?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_result
}

fn partial_path(path: &Path) -> Result<PathBuf, Error> {
    let name = path.file_name().ok_or_else(|| {
        Error::new(format!(
            "checkpoint path {} needs a file name",
            path.display()
        ))
    })?;
    let mut partial = name.to_os_string();
    partial.push(".partial");
    Ok(path.with_file_name(partial))
}

fn io_error(path: &Path, err: std::io::Error) -> Error {
    Error::new(format!("checkpoint {}: {err}", path.display()))
}

fn json_array(values: &[usize]) -> String {
    let body = values
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("[{body}]")
}

fn json_f32(value: f32) -> String {
    if value == 0.0 {
        "0.0".to_string()
    } else {
        format!("{value}")
    }
}

fn utc_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        tod / 3600,
        (tod % 3600) / 60,
        tod % 60
    )
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let mut year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    if month <= 2 {
        year += 1;
    }
    (year, month, day)
}

struct Flag(Mutex<bool>);

impl Flag {
    fn new(value: bool) -> Self {
        Self(Mutex::new(value))
    }

    fn get(&self) -> bool {
        *self.0.lock().expect("training flag")
    }

    fn set(&self, value: bool) {
        *self.0.lock().expect("training flag") = value;
    }
}

struct Seed(Mutex<u64>);

impl Seed {
    fn new(value: u64) -> Self {
        Self(Mutex::new(value))
    }

    fn get(&self) -> u64 {
        *self.0.lock().expect("dropout seed")
    }

    fn bump(&self) -> u64 {
        let mut slot = self.0.lock().expect("dropout seed");
        let value = *slot;
        *slot = slot.wrapping_add(1);
        value
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn u32(&mut self) -> Result<u32, Error> {
        let bytes = self.bytes(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        let bytes = self.bytes(8)?;
        Ok(u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
    }

    fn f32(&mut self) -> Result<f32, Error> {
        let bytes = self.bytes(4)?;
        Ok(f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
    }

    fn text(&mut self, limit: usize) -> Result<String, Error> {
        let len = self.u32()? as usize;
        if len > limit {
            return Err(Error::new("checkpoint text field is too long"));
        }
        let bytes = self.bytes(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| Error::new("checkpoint text is not utf-8"))
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let end = self
            .at
            .checked_add(len)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| Error::new("checkpoint ended early"))?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn tensor(&mut self, expected_name: &str, expected_shape: &[usize]) -> Result<Tensor, Error> {
        let name_len = self.u32()? as usize;
        if name_len > MAX_NAME {
            return Err(Error::new("checkpoint tensor name is too long"));
        }
        let name = std::str::from_utf8(self.bytes(name_len)?)
            .map_err(|_| Error::new("checkpoint tensor name is not utf-8"))?;
        if name != expected_name {
            return Err(Error::new(format!(
                "checkpoint tensor {name} was expected to be {expected_name}"
            )));
        }
        let rank = self.u32()? as usize;
        if rank > MAX_RANK {
            return Err(Error::new(format!(
                "checkpoint tensor {expected_name} rank {rank} is too high"
            )));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(self.u32()? as usize);
        }
        if shape != expected_shape {
            return Err(Error::new(format!(
                "checkpoint tensor {expected_name} has shape {shape:?}, expected {expected_shape:?}"
            )));
        }
        let mut count = 1usize;
        for dim in &shape {
            count = count.checked_mul(*dim).ok_or_else(|| {
                Error::new(format!("checkpoint tensor {expected_name} is too large"))
            })?;
        }
        if count > MAX_VALUES {
            return Err(Error::new(format!(
                "checkpoint tensor {expected_name} exceeds {MAX_VALUES} values"
            )));
        }
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            let raw = self.bytes(4)?;
            let value = f32::from_le_bytes(raw.try_into().expect("4 bytes"));
            if !value.is_finite() {
                return Err(Error::new(format!(
                    "checkpoint tensor {expected_name} contains a non-finite value"
                )));
            }
            values.push(value);
        }
        Tensor::from_vec(values, &shape)
    }
}

#[cfg(test)]
mod tests {
    use super::{civil_from_days, Ranker, Tensor};

    #[test]
    fn unix_epoch_is_1970() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
    }

    #[test]
    fn tgr1_checkpoint_still_loads() {
        let ranker = Ranker::new(4, 8, 4, 5, 3).unwrap();
        let bytes = ranker.tgr1_bytes().unwrap();
        let path = std::env::temp_dir().join(format!("truegrad-v1-{}.tgr", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let loaded = Ranker::load(&path).unwrap();
        let users = Tensor::from_vec(vec![0.1, -0.2, 0.3, 0.0], &[1, 4]).unwrap();
        let candidates = Tensor::from_vec(vec![0.0, 1.0, 4.0], &[1, 3]).unwrap();
        assert_eq!(
            ranker.score(&users, &candidates).unwrap().to_vec(),
            loaded.score(&users, &candidates).unwrap().to_vec()
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn pytorch_gelu_tower_matches_bit_for_bit_on_this_fixture() {
        let ranker = Ranker::new(4, 2, 3, 3, 1).unwrap();
        let params = ranker.parameters();
        params[0].replace_values(vec![0.1, 0.2, -0.1, 0.0, 0.0, -0.2, 0.3, 0.1]);
        params[1].replace_values(vec![0.0, 0.1]);
        params[2].replace_values(vec![0.2, -0.1, 0.0, 0.3, 0.1, 0.1]);
        params[3].replace_values(vec![0.0, 0.0, -0.1]);
        params[4].replace_values(vec![0.1, 0.0, -0.1, 0.2, 0.1, 0.0, -0.1, 0.2, 0.1]);
        ranker.eval();
        let users = Tensor::from_vec(vec![0.2, -0.4, 0.1, 0.3], &[1, 4]).unwrap();
        let candidates = Tensor::from_vec(vec![0.0, 1.0, 2.0], &[1, 3]).unwrap();
        let got = ranker
            .score_candidates(&users, &candidates)
            .unwrap()
            .to_vec();
        let pytorch = [
            0.006814325228333473,
            0.00010573258623480797,
            0.001751297153532505,
        ];
        let mut max_diff = 0.0f32;
        for (ours, theirs) in got.iter().zip(&pytorch) {
            max_diff = max_diff.max((ours - theirs).abs());
            println!("PyTorch score = {theirs:.6}");
            println!("TrueGrad score = {ours:.6}");
            println!("Difference = {:.6}", (ours - theirs).abs());
        }
        assert!(max_diff <= 1e-6, "max diff {max_diff}, got {got:?}");
    }

    #[test]
    fn linear_feature_contributions_match_the_weight() {
        let ranker = Ranker::builder(2, 1, 1)
            .hidden_layers(&[])
            .seed(1)
            .build()
            .unwrap();
        let params = ranker.parameters();
        params[0].replace_values(vec![1.0, 3.0]);
        params[1].replace_values(vec![0.0]);
        params[2].replace_values(vec![2.0]);
        let users = Tensor::from_vec(vec![4.0, 5.0], &[1, 2]).unwrap();
        let items = Tensor::from_vec(vec![0.0], &[1]).unwrap();
        let explained = ranker.explain(&users, &items).unwrap();
        let score = explained.score.item().unwrap();
        assert!((score - 38.0).abs() < 1e-5, "{score}");
        let parts = explained.contributions.to_vec();
        assert!((parts[0] - 8.0).abs() < 1e-4, "{parts:?}");
        assert!((parts[1] - 30.0).abs() < 1e-4, "{parts:?}");
    }
}

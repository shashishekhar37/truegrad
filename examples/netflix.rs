//! Streaming-shelf ranker: household features, a device context, and a slate of titles.
//!
//! The labels are synthetic. The training loop, the checkpoint, and the metrics
//! are the ones a shelf service would call.
//!
//! `cargo run --example netflix`

use truegrad::{AdamW, Ranker, Tensor};

const DIM: usize = 8;
const CATALOG: usize = 24;
const SLATE: usize = 6;

struct Draw {
    state: u64,
}

impl Draw {
    fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    fn below(&mut self, limit: usize) -> usize {
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.state >> 32) as usize) % limit
    }

    fn normal(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        let u1 = ((self.state >> 32) as f32 + 1.0) / (u32::MAX as f32 + 2.0);
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        let u2 = ((self.state >> 32) as f32 + 1.0) / (u32::MAX as f32 + 2.0);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn factors() -> Vec<f32> {
    let mut draw = Draw::new(3);
    let mut values = Vec::new();
    for _ in 0..CATALOG {
        let mut row: Vec<f32> = (0..DIM).map(|_| draw.normal()).collect();
        let norm = row
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt()
            .max(1e-6);
        for value in &mut row {
            *value /= norm;
        }
        values.extend(row);
    }
    values
}

struct Batch {
    users: Tensor,
    context: Tensor,
    candidates: Tensor,
    relevance: Tensor,
    played: Tensor,
}

fn batch(factors: &[f32], rows: usize, seed: u64) -> truegrad::Result<Batch> {
    let mut draw = Draw::new(seed);
    let mut users = Vec::new();
    let mut context = Vec::new();
    let mut candidates = Vec::new();
    let mut relevance = Vec::new();
    let mut played = Vec::new();
    for _ in 0..rows {
        let title = draw.below(CATALOG);
        let device = draw.below(4);
        let column = draw.below(SLATE);
        users.extend_from_slice(&factors[title * DIM..(title + 1) * DIM]);
        context.push(device as f32);
        let mut chosen = vec![title];
        while chosen.len() < SLATE {
            let id = draw.below(CATALOG);
            if !chosen.contains(&id) {
                chosen.push(id);
            }
        }
        chosen.swap(0, column);
        let mut rel = vec![0.0; SLATE];
        rel[column] = 1.0;
        candidates.extend(chosen.into_iter().map(|id| id as f32));
        relevance.extend(rel);
        played.push(column as f32);
    }
    Ok(Batch {
        users: Tensor::from_vec(users, &[rows, DIM])?,
        context: Tensor::from_vec(context, &[rows])?,
        candidates: Tensor::from_vec(candidates, &[rows, SLATE])?,
        relevance: Tensor::from_vec(relevance, &[rows, SLATE])?,
        played: Tensor::from_vec(played, &[rows])?,
    })
}

fn main() -> truegrad::Result<()> {
    let factors = factors();
    let held = batch(&factors, 48, 90)?;
    let mut ranker = Ranker::builder(DIM, DIM, CATALOG)
        .hidden_layers(&[24, 12])
        .context_embedding(4)
        .dropout(0.1)
        .seed(4)
        .build()?;
    let before = {
        ranker.eval();
        ranker.ndcg_at_k(
            &ranker.score_query(truegrad::Query {
                users: &held.users,
                candidates: &held.candidates,
                user_ids: None,
                context_ids: Some(&held.context),
            })?,
            &held.relevance,
            3,
        )?
    };
    ranker.train();
    let mut opt = AdamW::new(ranker.parameters(), 0.08).weight_decay(0.0);
    for step in 0..40 {
        let rows = batch(&factors, 24, 200 + step)?;
        let scores = ranker.score_query(truegrad::Query {
            users: &rows.users,
            candidates: &rows.candidates,
            user_ids: None,
            context_ids: Some(&rows.context),
        })?;
        let loss = scores.cross_entropy(&rows.played)?;
        loss.backward()?;
        opt.step()?;
    }
    ranker.eval();
    ranker.stamp(40);
    let scores = ranker.score_query(truegrad::Query {
        users: &held.users,
        candidates: &held.candidates,
        user_ids: None,
        context_ids: Some(&held.context),
    })?;
    let ndcg = ranker.ndcg_at_k(&scores, &held.relevance, 3)?;
    let map = ranker.mean_average_precision(&scores, &held.relevance, 3)?;
    let path = std::env::temp_dir().join("truegrad-netflix.tgr");
    ranker.save(&path)?;
    let served = Ranker::load(&path)?;
    let report = ranker.verify_serving_equivalence_with(
        &held.users,
        &held.candidates,
        None,
        Some(&held.context),
    )?;
    let top = served.rank_query(
        truegrad::Query {
            users: &held.users,
            candidates: &held.candidates,
            user_ids: None,
            context_ids: Some(&held.context),
        },
        3,
    )?;
    println!("streaming shelf  catalog {CATALOG}  slate {SLATE}");
    println!("held-out NDCG@3: {before:.3} -> {ndcg:.3}");
    println!("held-out MAP@3:  {map:.3}");
    println!("top title on the first shelf: {}", top.ids.to_vec()[0]);
    println!("{report}");
    println!("{}", served.metadata()?);
    if ndcg < before + 0.15 || report.max_abs_diff != 0.0 {
        eprintln!("streaming example did not improve NDCG or the checkpoint drifted");
        std::process::exit(1);
    }
    Ok(())
}

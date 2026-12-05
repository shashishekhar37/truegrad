//! Train a slate ranker, write a checkpoint, and score with the loaded file.
//!
//! A household is a feature vector. A retriever has already picked a shelf of
//! title ids. The played title is one column of that shelf. `Ranker::score`
//! is the function both the training loop and the serving load call.
//!
//! Run it with `cargo run --example ranker`.

use std::path::PathBuf;

use truegrad::{AdamW, Ranker, SlateBatch, Tensor};

const USER_DIM: usize = 8;
const HIDDEN: usize = 32;
const CATALOG: usize = 48;
const SLATE: usize = 8;
const STEPS: u64 = 40;

struct Draw {
    state: u64,
}

impl Draw {
    fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    fn u32(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.state >> 32) as u32
    }

    fn below(&mut self, limit: usize) -> usize {
        self.u32() as usize % limit
    }

    fn normal(&mut self) -> f32 {
        let u1 = (self.u32() as f32 + 1.0) / (u32::MAX as f32 + 2.0);
        let u2 = (self.u32() as f32 + 1.0) / (u32::MAX as f32 + 2.0);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn title_factors() -> Vec<f32> {
    let mut draw = Draw::new(11);
    let mut values = Vec::with_capacity(CATALOG * USER_DIM);
    for _ in 0..CATALOG {
        let mut row: Vec<f32> = (0..USER_DIM).map(|_| draw.normal()).collect();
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

fn plays(factors: &[f32], rows: usize, seed: u64) -> truegrad::Result<SlateBatch> {
    let mut draw = Draw::new(seed);
    let mut users = Vec::with_capacity(rows * USER_DIM);
    let mut candidates = Vec::with_capacity(rows * SLATE);
    let mut played = Vec::with_capacity(rows);
    for _ in 0..rows {
        let positive = draw.below(CATALOG);
        let column = draw.below(SLATE);
        users.extend_from_slice(&factors[positive * USER_DIM..(positive + 1) * USER_DIM]);
        let mut chosen = vec![positive];
        while chosen.len() < SLATE {
            let id = draw.below(CATALOG);
            if !chosen.contains(&id) {
                chosen.push(id);
            }
        }
        chosen.swap(0, column);
        candidates.extend(chosen.into_iter().map(|id| id as f32));
        played.push(column as f32);
    }
    Ok(SlateBatch {
        users: Tensor::from_vec(users, &[rows, USER_DIM])?,
        candidates: Tensor::from_vec(candidates, &[rows, SLATE])?,
        played_index: Tensor::from_vec(played, &[rows])?,
    })
}

fn hit_rate(ranker: &Ranker, batch: &SlateBatch) -> truegrad::Result<f32> {
    let scores = ranker.score(&batch.users, &batch.candidates)?.to_vec();
    let played = batch.played_index.to_vec();
    let mut hits = 0;
    for (row, column) in played.iter().enumerate() {
        let start = row * SLATE;
        let positive = scores[start + *column as usize];
        if scores[start..start + SLATE]
            .iter()
            .all(|score| *score <= positive + 1e-6)
        {
            hits += 1;
        }
    }
    Ok(hits as f32 / played.len() as f32)
}

fn main() -> truegrad::Result<()> {
    let factors = title_factors();
    let held = plays(&factors, 80, 900)?;
    let ranker = Ranker::new(USER_DIM, HIDDEN, USER_DIM, CATALOG, 4)?;
    let before_hit = hit_rate(&ranker, &held)?;
    let before_loss = ranker.loss(&held)?.item()?;
    let mut opt = AdamW::new(ranker.parameters(), 0.08).weight_decay(0.0);
    let mut last_loss = before_loss;
    for step in 0..STEPS {
        let batch = plays(&factors, 32, 2_000 + step)?;
        let loss = ranker.loss(&batch)?;
        last_loss = loss.item()?;
        loss.backward()?;
        opt.step()?;
    }
    let after_hit = hit_rate(&ranker, &held)?;
    let after_loss = ranker.loss(&held)?.item()?;

    let path: PathBuf = std::env::temp_dir().join("truegrad-ranker.tgr");
    ranker.save(&path)?;
    let served = Ranker::load(&path)?;
    let served_hit = hit_rate(&served, &held)?;
    let trained = ranker.score(&held.users, &held.candidates)?.to_vec();
    let loaded = served.score(&held.users, &held.candidates)?.to_vec();

    let config = served.config();
    println!(
        "catalog {}  slate {}  user_dim {}  hidden {}  embed {}",
        config.catalog, SLATE, config.user_dim, config.hidden, config.embed_dim
    );
    println!("held-out loss:  {before_loss:.4} -> {after_loss:.4}");
    println!("held-out hit@1: {before_hit:.3} -> {after_hit:.3}");
    println!("last train loss: {last_loss:.4}");
    println!("checkpoint: {}", path.display());
    println!("loaded hit@1: {served_hit:.3}");

    let mut failed = false;
    if after_hit < 0.5 || after_hit <= before_hit {
        eprintln!("training did not lift held-out hit@1");
        failed = true;
    }
    if trained != loaded || (served_hit - after_hit).abs() > 1e-6 {
        eprintln!("loaded checkpoint scores differ from the trained model");
        failed = true;
    }
    if failed {
        std::process::exit(1);
    }
    Ok(())
}

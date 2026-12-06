//! Times the shared-shelf score and a checkpoint load.
//!
//! `cargo run --release --example bench`
//!
//! Candle and tch-rs are not linked here. A number for those libraries is only
//! meaningful when the same machine runs them, so this example does not print
//! a borrowed result.

use std::time::Instant;

use truegrad::{Ranker, Tensor};

fn main() -> truegrad::Result<()> {
    let batch = 64;
    let dim = 64;
    let slate = 100;
    let catalog = 100;
    let ranker = Ranker::builder(dim, dim, catalog)
        .hidden_layers(&[64])
        .seed(1)
        .build()?;
    ranker.eval();
    let users = Tensor::from_vec(vec![0.01; batch * dim], &[batch, dim])?;
    let ids: Vec<f32> = (0..slate).map(|id| id as f32).collect();
    let shared = Tensor::from_vec(ids, &[slate])?;
    for _ in 0..5 {
        let _ = ranker.score_shared(&users, &shared)?;
    }
    let started = Instant::now();
    let rounds = 50;
    for _ in 0..rounds {
        let _ = ranker.score_shared(&users, &shared)?;
    }
    let rank_ms = started.elapsed().as_secs_f64() * 1_000.0 / f64::from(rounds);

    let path = std::env::temp_dir().join("truegrad-bench.tgr");
    ranker.save(&path)?;
    for _ in 0..3 {
        let _ = Ranker::load(&path)?;
    }
    let started = Instant::now();
    let loads = 20;
    for _ in 0..loads {
        let _ = Ranker::load(&path)?;
    }
    let load_ms = started.elapsed().as_secs_f64() * 1_000.0 / f64::from(loads);
    let bytes = std::fs::metadata(&path).expect("checkpoint file").len();
    println!("rank {slate} candidates, batch {batch}, dim {dim}: {rank_ms:.3} ms");
    println!("model load: {load_ms:.3} ms");
    println!("checkpoint bytes: {bytes}");
    Ok(())
}

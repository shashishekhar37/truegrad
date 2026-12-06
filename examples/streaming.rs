//! One request, the way a service sees it.
//!
//! A user arrives. A retriever has already returned 500 title ids. The ranker
//! returns the top 20 and the feature that moved the winning score the most.
//!
//! `cargo run --example streaming`

use std::time::Instant;

use truegrad::{Ranker, Tensor};

const CATALOG: usize = 5_000;
const DIM: usize = 32;
const RETRIEVED: usize = 500;
const TOP: usize = 20;

fn main() -> truegrad::Result<()> {
    let ranker = Ranker::builder(DIM, DIM, CATALOG)
        .hidden_layers(&[32])
        .seed(1)
        .build()?;
    ranker.eval();
    let path = std::env::temp_dir().join("truegrad-streaming.tgr");
    ranker.save(&path)?;
    let served = Ranker::load(&path)?;
    println!("checkpoint loaded");
    for arrival in 0..3 {
        let scale = 0.02 * (arrival as f32 + 1.0);
        let user = Tensor::from_vec(vec![scale; DIM], &[1, DIM])?;
        let ids: Vec<f32> = (0..RETRIEVED)
            .map(|offset| ((arrival * 17 + offset * 7) % CATALOG) as f32)
            .collect();
        let candidates = Tensor::from_vec(ids, &[1, RETRIEVED])?;
        let started = Instant::now();
        let ranked = served.rank_top_k(&user, &candidates, TOP)?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        let top_ids = ranked.ids.to_vec();
        let top_scores = ranked.scores.to_vec();
        let winner = Tensor::from_vec(vec![top_ids[0]], &[1])?;
        let why = served.explain(&user, &winner)?;
        let parts = why.contributions.to_vec();
        let (feature, contribution) = parts
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .expect("the user vector has a feature");
        println!("user {arrival} arrived");
        println!("retrieved {RETRIEVED} candidates");
        println!("ranked top {TOP} in {elapsed_ms:.3} ms");
        println!("top title {}  score {:.4}", top_ids[0], top_scores[0]);
        println!("largest feature contribution: feature {feature} {contribution:.4}");
        let sorted = top_scores.windows(2).all(|pair| pair[0] >= pair[1]);
        let finite = top_scores.iter().all(|value| value.is_finite());
        if top_ids.len() != TOP || !sorted || !finite {
            eprintln!("the request did not return {TOP} finite scores in rank order");
            std::process::exit(1);
        }
    }
    println!("This example is the request path: retrieve, rank, explain.");
    Ok(())
}

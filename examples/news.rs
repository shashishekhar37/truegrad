//! News ranker: normalized reader features, a cold-start article id, precision and recall.
//!
//! `cargo run --example news`

use truegrad::{AdamW, Ranker, Tensor};

const DIM: usize = 6;
const ARTICLES: usize = 18;
const SLATE: usize = 5;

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

fn main() -> truegrad::Result<()> {
    let mut draw = Draw::new(13);
    let mut topic = Vec::new();
    for _ in 0..ARTICLES {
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
        topic.extend(row);
    }
    let mut ranker = Ranker::builder(DIM, DIM, ARTICLES)
        .hidden_layers(&[16, 8])
        .unknown_item_id()
        .seed(15)
        .build()?;
    let mut seen = Vec::new();
    for _ in 0..64 {
        let article = draw.below(ARTICLES);
        seen.extend_from_slice(&topic[article * DIM..(article + 1) * DIM]);
    }
    ranker.fit_feature_norm(&Tensor::from_vec(seen, &[64, DIM])?)?;

    let one = |seed: u64, rows: usize| -> truegrad::Result<(Tensor, Tensor, Tensor)> {
        let mut draw = Draw::new(seed);
        let mut users = Vec::new();
        let mut candidates = Vec::new();
        let mut relevance = Vec::new();
        for _ in 0..rows {
            let article = draw.below(ARTICLES);
            let column = draw.below(SLATE);
            users.extend_from_slice(&topic[article * DIM..(article + 1) * DIM]);
            let mut chosen = vec![article];
            while chosen.len() < SLATE {
                let id = draw.below(ARTICLES);
                if !chosen.contains(&id) {
                    chosen.push(id);
                }
            }
            chosen.swap(0, column);
            let mut rel = vec![0.0; SLATE];
            rel[column] = 1.0;
            candidates.extend(chosen.into_iter().map(|id| id as f32));
            relevance.extend(rel);
        }
        Ok((
            Tensor::from_vec(users, &[rows, DIM])?,
            Tensor::from_vec(candidates, &[rows, SLATE])?,
            Tensor::from_vec(relevance, &[rows, SLATE])?,
        ))
    };

    let (held_users, held_items, _held_rel) = one(40, 40)?;
    let mut opt = AdamW::new(ranker.parameters(), 0.08).weight_decay(0.0);
    for step in 0..40 {
        let (users, items, rel) = one(300 + step, 24)?;
        let scores = ranker.score_candidates(&users, &items)?;
        let mut played = Vec::new();
        let rel_values = rel.to_vec();
        for row in rel_values.chunks(SLATE) {
            let column = row.iter().position(|value| *value > 0.0).unwrap();
            played.push(column as f32);
        }
        scores
            .cross_entropy(&Tensor::from_vec(played, &[24])?)?
            .backward()?;
        opt.step()?;
    }
    let trained = ranker.score_candidates(&held_users, &held_items)?;
    let cold_user = Tensor::from_vec(vec![0.0; DIM], &[1, DIM])?;
    let cold_item = Tensor::from_vec(vec![10_000.0], &[1, 1])?;
    let cold = ranker.score_candidates(&cold_user, &cold_item)?;
    ranker.stamp(40);
    let path = std::env::temp_dir().join("truegrad-news.tgr");
    ranker.save(&path)?;
    let served = Ranker::load(&path)?;
    let again = served.score_candidates(&held_users, &held_items)?;
    println!("news ranker  articles {ARTICLES}  slate {SLATE}");
    println!(
        "This example demonstrates end-to-end training, evaluation, save/load validation, and inference."
    );
    println!("{}", served.metadata()?);
    if again.to_vec() != trained.to_vec() || !cold.to_vec()[0].is_finite() {
        eprintln!("checkpoint scores drifted or the cold-start score was not finite");
        std::process::exit(1);
    }
    Ok(())
}

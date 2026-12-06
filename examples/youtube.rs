//! Watch-next ranker: a user id, a played video, and a video that was skipped.
//!
//! Training uses BPR. The metric is MRR on a shelf of candidates.
//!
//! `cargo run --example youtube`

use truegrad::{AdamW, Ranker, Tensor};

const USERS: usize = 16;
const VIDEOS: usize = 20;
const DIM: usize = 8;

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
}

fn main() -> truegrad::Result<()> {
    let mut draw = Draw::new(5);
    // Each user prefers one video. Features are a copy of that preference so
    // the tower and the user embedding can both learn it.
    let mut preference = Vec::new();
    for user in 0..USERS {
        preference.push(user % VIDEOS);
    }
    let mut features = vec![0.0; USERS * DIM];
    for (user, video) in preference.iter().enumerate() {
        features[user * DIM + (video % DIM)] = 1.0;
    }
    let mut ranker = Ranker::builder(DIM, DIM, VIDEOS)
        .hidden_layers(&[16])
        .user_embedding(USERS)
        .seed(7)
        .build()?;
    let mut opt = AdamW::new(ranker.parameters(), 0.1).weight_decay(0.0);

    let eval_users = Tensor::from_vec(features.clone(), &[USERS, DIM])?;
    let eval_ids = Tensor::from_vec((0..USERS).map(|id| id as f32).collect(), &[USERS])?;
    let mut shelf = Vec::new();
    let mut relevance = Vec::new();
    for &liked in &preference {
        shelf.push(liked as f32);
        relevance.push(1.0);
        for _ in 1..5 {
            let mut other = draw.below(VIDEOS);
            while other == liked {
                other = draw.below(VIDEOS);
            }
            shelf.push(other as f32);
            relevance.push(0.0);
        }
    }
    let shelf = Tensor::from_vec(shelf, &[USERS, 5])?;
    let relevance = Tensor::from_vec(relevance, &[USERS, 5])?;
    let mrr_of = |ranker: &Ranker| -> truegrad::Result<f32> {
        let scores = ranker.score_query(truegrad::Query {
            users: &eval_users,
            candidates: &shelf,
            user_ids: Some(&eval_ids),
            context_ids: None,
        })?;
        ranker.mrr(&scores, &relevance, 5)
    };
    let before = mrr_of(&ranker)?;
    for step in 0..60 {
        let mut users = Vec::new();
        let mut ids = Vec::new();
        let mut positive = Vec::new();
        let mut negative = Vec::new();
        let mut draw = Draw::new(100 + step);
        for _ in 0..32 {
            let user = draw.below(USERS);
            let liked = preference[user];
            let mut other = draw.below(VIDEOS);
            while other == liked {
                other = draw.below(VIDEOS);
            }
            users.extend_from_slice(&features[user * DIM..(user + 1) * DIM]);
            ids.push(user as f32);
            positive.push(liked as f32);
            negative.push(other as f32);
        }
        let loss = ranker.bpr_loss_with(
            &Tensor::from_vec(users, &[32, DIM])?,
            &Tensor::from_vec(positive, &[32])?,
            &Tensor::from_vec(negative, &[32])?,
            Some(&Tensor::from_vec(ids, &[32])?),
            None,
        )?;
        loss.backward()?;
        opt.step()?;
    }
    let after = mrr_of(&ranker)?;
    let path = std::env::temp_dir().join("truegrad-youtube.tgr");
    ranker.stamp(60);
    ranker.save(&path)?;
    println!("watch-next  users {USERS}  videos {VIDEOS}");
    println!("held-out MRR: {before:.3} -> {after:.3}");
    println!("{}", Ranker::validate_checkpoint(&path)?);
    if after < before + 0.2 {
        eprintln!("watch-next example did not lift MRR");
        std::process::exit(1);
    }
    Ok(())
}

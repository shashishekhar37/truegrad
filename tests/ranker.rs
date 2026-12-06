use std::fs;
use std::path::PathBuf;

use truegrad::{AdamW, Ranker, SlateBatch, Tensor};

fn temp_file(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("truegrad-{name}-{}", std::process::id()));
    let _ = fs::remove_file(&path);
    path
}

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

fn latent(catalog: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut draw = Draw::new(seed);
    let mut values = Vec::with_capacity(catalog * dim);
    for _ in 0..catalog {
        let mut row: Vec<f32> = (0..dim).map(|_| draw.normal()).collect();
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

fn slate(
    factors: &[f32],
    catalog: usize,
    dim: usize,
    rows: usize,
    width: usize,
    seed: u64,
) -> SlateBatch {
    let mut draw = Draw::new(seed);
    let mut users = Vec::with_capacity(rows * dim);
    let mut candidates = Vec::with_capacity(rows * width);
    let mut played = Vec::with_capacity(rows);
    for _ in 0..rows {
        let positive = draw.below(catalog);
        let column = draw.below(width);
        users.extend_from_slice(&factors[positive * dim..(positive + 1) * dim]);
        let mut chosen = vec![positive];
        while chosen.len() < width {
            let id = draw.below(catalog);
            if !chosen.contains(&id) {
                chosen.push(id);
            }
        }
        chosen.swap(0, column);
        candidates.extend(chosen.into_iter().map(|id| id as f32));
        played.push(column as f32);
    }
    SlateBatch {
        users: Tensor::from_vec(users, &[rows, dim]).unwrap(),
        candidates: Tensor::from_vec(candidates, &[rows, width]).unwrap(),
        played_index: Tensor::from_vec(played, &[rows]).unwrap(),
    }
}

fn hit_rate(ranker: &Ranker, batch: &SlateBatch) -> f32 {
    let width = batch.candidates.shape()[1];
    let scores = ranker
        .score(&batch.users, &batch.candidates)
        .unwrap()
        .to_vec();
    let played = batch.played_index.to_vec();
    let mut hits = 0;
    for (row, column) in played.iter().enumerate() {
        let start = row * width;
        let positive = scores[start + *column as usize];
        if scores[start..start + width]
            .iter()
            .all(|score| *score <= positive + 1e-6)
        {
            hits += 1;
        }
    }
    hits as f32 / played.len() as f32
}

#[test]
fn refuses_non_finite_and_impossible_shapes() {
    let err = Tensor::from_vec(vec![f32::NAN], &[1]).unwrap_err();
    assert!(err.to_string().contains("finite"), "{err}");
    let err = Tensor::from_vec(vec![f32::INFINITY, 0.0], &[2]).unwrap_err();
    assert!(err.to_string().contains("finite"), "{err}");
    let err = Tensor::from_vec(vec![1.0], &[usize::MAX, 2]).unwrap_err();
    assert!(
        err.to_string().contains("too large") || err.to_string().contains("exceeds"),
        "{err}"
    );
    let err = Ranker::new(0, 4, 4, 4, 1).unwrap_err();
    assert!(err.to_string().contains("user_dim"), "{err}");
}

#[test]
fn checkpoint_round_trip_and_rejected_files() {
    let path = temp_file("roundtrip");
    let ranker = Ranker::new(4, 8, 4, 6, 5).unwrap();
    let factors = latent(6, 4, 9);
    let batch = slate(&factors, 6, 4, 3, 3, 11);
    let before = ranker
        .score(&batch.users, &batch.candidates)
        .unwrap()
        .to_vec();
    ranker.save(&path).unwrap();
    ranker.save(temp_file("roundtrip-copy")).unwrap();
    let copy = temp_file("roundtrip-copy");
    ranker.save(&copy).unwrap();
    assert_eq!(fs::read(&path).unwrap(), fs::read(&copy).unwrap());

    let served = Ranker::load(&path).unwrap();
    assert_eq!(served.config(), ranker.config());
    assert_eq!(
        served
            .score(&batch.users, &batch.candidates)
            .unwrap()
            .to_vec(),
        before
    );
    let again = served.score(&batch.users, &batch.candidates).unwrap();
    let err = again.sum().unwrap().backward().unwrap_err();
    assert!(err.to_string().contains("requires grad"), "{err}");

    let mut bytes = fs::read(&path).unwrap();
    // TGR2 layout: magic, user_dim, embed_dim, catalog. Catalog is the u32 at offset 12.
    bytes[12..16].copy_from_slice(&1u32.to_le_bytes());
    let bad = temp_file("bad-catalog");
    fs::write(&bad, &bytes).unwrap();
    let err = Ranker::load(&bad).unwrap_err();
    assert!(err.to_string().contains("items.weight"), "{err}");

    let err = Ranker::load(temp_file("missing")).unwrap_err();
    assert!(err.to_string().contains("checkpoint"), "{err}");

    let wrong = temp_file("wrong-magic");
    fs::write(&wrong, b"NOPE and more bytes that are not a ranker").unwrap();
    let err = Ranker::load(&wrong).unwrap_err();
    assert!(err.to_string().contains("TGR1"), "{err}");

    let short = temp_file("short");
    fs::write(&short, b"TGR1").unwrap();
    let err = Ranker::load(&short).unwrap_err();
    assert!(err.to_string().contains("ended early"), "{err}");

    let mut extra = fs::read(&path).unwrap();
    extra.push(0);
    let trailing = temp_file("trailing");
    fs::write(&trailing, &extra).unwrap();
    let err = Ranker::load(&trailing).unwrap_err();
    assert!(err.to_string().contains("trailing"), "{err}");

    let _ = fs::remove_file(&path);
}

#[test]
fn score_checks_the_batch_contract() {
    let ranker = Ranker::new(4, 8, 4, 5, 2).unwrap();
    let users = Tensor::from_vec(vec![0.1; 8], &[2, 4]).unwrap();
    let wrong_dim = Tensor::from_vec(vec![0.1; 6], &[2, 3]).unwrap();
    let err = ranker.score(&wrong_dim, &users).unwrap_err();
    assert!(err.to_string().contains("users"), "{err}");

    let candidates = Tensor::from_vec(vec![0.0, 1.0, 2.0], &[1, 3]).unwrap();
    let err = ranker.score(&users, &candidates).unwrap_err();
    assert!(err.to_string().contains("candidates"), "{err}");

    let candidates = Tensor::from_vec(vec![0.0, 9.0], &[2, 1]).unwrap();
    let err = ranker.score(&users, &candidates).unwrap_err();
    assert!(err.to_string().contains("outside"), "{err}");

    let empty = Tensor::from_vec(vec![], &[0, 4]).unwrap();
    let err = ranker.score(&empty, &candidates).unwrap_err();
    assert!(err.to_string().contains("batch"), "{err}");
}

#[test]
fn training_improves_held_out_slates_and_reloads() {
    let user_dim = 8;
    let catalog = 36;
    let slate_width = 5;
    let factors = latent(catalog, user_dim, 7);
    let held = slate(&factors, catalog, user_dim, 64, slate_width, 99);
    let ranker = Ranker::new(user_dim, 32, user_dim, catalog, 3).unwrap();
    let before_loss = ranker.loss(&held).unwrap().item().unwrap();
    let before_hit = hit_rate(&ranker, &held);
    let mut opt = AdamW::new(ranker.parameters(), 0.08).weight_decay(0.0);
    for step in 0..160 {
        let batch = slate(&factors, catalog, user_dim, 32, slate_width, 1_000 + step);
        let loss = ranker.loss(&batch).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
    }
    let after_loss = ranker.loss(&held).unwrap().item().unwrap();
    let after_hit = hit_rate(&ranker, &held);
    assert!(
        after_loss < before_loss,
        "loss {before_loss} -> {after_loss}, hit {before_hit} -> {after_hit}"
    );
    assert!(
        after_hit >= 0.55,
        "loss {before_loss} -> {after_loss}, hit {before_hit} -> {after_hit}"
    );

    let path = temp_file("trained");
    ranker.save(&path).unwrap();
    let served = Ranker::load(&path).unwrap();
    let trained_scores = ranker
        .score(&held.users, &held.candidates)
        .unwrap()
        .to_vec();
    let served_scores = served
        .score(&held.users, &held.candidates)
        .unwrap()
        .to_vec();
    assert_eq!(trained_scores, served_scores);
    assert!((hit_rate(&served, &held) - after_hit).abs() < 1e-6);

    let resumed = Ranker::load_for_training(&path).unwrap();
    let resume_batch = slate(&factors, catalog, user_dim, 16, slate_width, 50);
    let before_weights = resumed.parameters()[0].to_vec();
    let loss = resumed.loss(&resume_batch).unwrap();
    loss.backward().unwrap();
    let mut opt = AdamW::new(resumed.parameters(), 0.05).weight_decay(0.0);
    opt.step().unwrap();
    assert_ne!(resumed.parameters()[0].to_vec(), before_weights);
    let _ = fs::remove_file(&path);
}

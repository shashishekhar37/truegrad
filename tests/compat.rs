//! A checkpoint written by truegrad 0.4.0 must score the same in this
//! release, bit for bit, and training must write the same weights on every
//! platform. A faster kernel is not allowed to move a score.
//!
//! `tests/fixtures/v0_4.tgr`, `v0_4.users`, and `v0_4.scores` were written by
//! the published 0.4.0 crate running `train` below on macOS.

use truegrad::{AdamW, Query, Ranker, Tensor};

const FEATURES: usize = 6;
const BATCH: usize = 5;
const SLATE: usize = 7;
const CATALOG: usize = 20;
/// `model_hash` of the fixture, as 0.4.0 printed it.
const HASH_V0_4: &str = "42f0a88f33a26aba661a2727bc73bc09129a7d2b41cd598c8e7e804331dd7f69";
/// `model_hash` after `train` from 0.5 on. 0.4 took `exp`, `ln`, and `cos`
/// from the platform's math library, so its training bits depended on the
/// OS; since 0.5 they come from `libm` and this hash is the same everywhere.
const HASH_TRAINED: &str = "cba249df957f146dbcb63a7f6434881bd458457ab915a6544307af371a9b9e55";

struct Inputs {
    users: Tensor,
    candidates: Tensor,
    user_ids: Tensor,
    context_ids: Tensor,
    played: Tensor,
}

/// The exact users tensor 0.4.0 scored, so the serving check does not depend
/// on `Tensor::randn`.
fn fixture_users() -> Tensor {
    let values = include_str!("fixtures/v0_4.users")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| f32::from_bits(u32::from_str_radix(line, 16).unwrap()))
        .collect();
    Tensor::from_vec(values, &[BATCH, FEATURES]).unwrap()
}

fn inputs() -> Inputs {
    let candidates: Vec<f32> = (0..BATCH * SLATE)
        .map(|index| ((index * 7 + 3) % (CATALOG + 3)) as f32)
        .collect();
    Inputs {
        users: Tensor::randn(&[BATCH, FEATURES], 11),
        candidates: Tensor::from_vec(candidates, &[BATCH, SLATE]).unwrap(),
        user_ids: Tensor::from_vec(vec![0.0, 1.0, 3.0, 9.0, 2.0], &[BATCH]).unwrap(),
        context_ids: Tensor::from_vec(vec![0.0, 1.0, 2.0, 1.0, 0.0], &[BATCH]).unwrap(),
        played: Tensor::from_vec(vec![0.0, 3.0, 6.0, 1.0, 2.0], &[BATCH]).unwrap(),
    }
}

fn query(inputs: &Inputs) -> Query<'_> {
    Query {
        users: &inputs.users,
        candidates: &inputs.candidates,
        user_ids: Some(&inputs.user_ids),
        context_ids: Some(&inputs.context_ids),
    }
}

/// The training run that produced the fixture.
fn train(inputs: &Inputs) -> Ranker {
    let mut ranker = Ranker::builder(FEATURES, 8, CATALOG)
        .hidden_layers(&[12, 10])
        .dropout(0.1)
        .user_embedding(4)
        .context_embedding(3)
        .unknown_item_id()
        .unknown_user_id()
        .seed(7)
        .build()
        .unwrap();
    ranker.fit_feature_norm(&inputs.users).unwrap();
    let mut optimizer = AdamW::new(ranker.parameters(), 0.05);
    for _ in 0..5 {
        let scores = ranker.score_query(query(inputs)).unwrap();
        scores
            .cross_entropy(&inputs.played)
            .unwrap()
            .backward()
            .unwrap();
        optimizer.step().unwrap();
        for param in ranker.parameters() {
            param.zero_grad();
        }
    }
    ranker.eval();
    ranker
}

fn fixture_scores() -> Vec<u32> {
    include_str!("fixtures/v0_4.scores")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| u32::from_str_radix(line, 16).unwrap())
        .collect()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn fixture_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v0_4.tgr")
}

#[test]
fn a_0_4_checkpoint_scores_bit_for_bit() {
    let card = Ranker::validate_checkpoint(fixture_path()).unwrap();
    assert_eq!(card.model_hash, HASH_V0_4);
    let ranker = Ranker::load(fixture_path()).unwrap();
    let inputs = Inputs {
        users: fixture_users(),
        ..inputs()
    };
    let scores = ranker.score_query(query(&inputs)).unwrap();
    assert_eq!(scores.shape(), [BATCH, SLATE]);
    assert_eq!(bits(&scores), fixture_scores());
}

#[test]
fn training_writes_the_same_weights_on_every_platform() {
    let ranker = train(&inputs());
    assert_eq!(ranker.model_hash().unwrap(), HASH_TRAINED);
}

#[test]
fn resaving_a_0_4_checkpoint_keeps_its_hash() {
    let ranker = Ranker::load(fixture_path()).unwrap();
    let path = std::env::temp_dir().join(format!("truegrad-compat-{}.tgr", std::process::id()));
    ranker.save(&path).unwrap();
    let card = Ranker::validate_checkpoint(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(card.model_hash, HASH_V0_4);
    assert_eq!(card.trained_steps, 5);
}

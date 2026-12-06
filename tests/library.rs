use std::fs;
use std::path::PathBuf;

use truegrad::{AdamW, Ranker, Tensor};

fn temp(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("truegrad-{name}-{}", std::process::id()));
    let _ = fs::remove_file(&path);
    path
}

fn finite_difference(loss: impl Fn(&Tensor) -> Tensor, input: &Tensor) -> Vec<f32> {
    let eps = 1e-3f32;
    let base = input.to_vec();
    let mut grad = vec![0.0; base.len()];
    for index in 0..base.len() {
        let mut plus = base.clone();
        let mut minus = base.clone();
        plus[index] += eps;
        minus[index] -= eps;
        let up = loss(&Tensor::from_vec(plus, input.shape()).unwrap())
            .item()
            .unwrap();
        let down = loss(&Tensor::from_vec(minus, input.shape()).unwrap())
            .item()
            .unwrap();
        grad[index] = (up - down) / (2.0 * eps);
    }
    grad
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let scale = 1.0f32.max(want.abs());
        assert!(
            (got - want).abs() <= 1e-3 * scale + 1e-4,
            "index {index}: got {got}, expected {want}"
        );
    }
}

#[test]
fn explaining_a_zero_feature_does_not_move_the_score() {
    let ranker = Ranker::builder(3, 2, 4)
        .hidden_layers(&[])
        .seed(2)
        .build()
        .unwrap();
    let users = Tensor::from_vec(vec![0.4, 0.0, -0.2], &[1, 3]).unwrap();
    let items = Tensor::from_vec(vec![1.0], &[1]).unwrap();
    let explained = ranker.explain(&users, &items).unwrap();
    assert_eq!(explained.contributions.shape(), &[1, 3]);
    let parts = explained.contributions.to_vec();
    assert!(parts[1].abs() < 1e-5, "{parts:?}");
    assert!(explained.score.to_vec()[0].is_finite());
    let again = ranker.feature_contributions(&users, &items).unwrap();
    assert_eq!(again.to_vec(), parts);
}

#[test]
fn dropout_and_bpr_match_finite_differences() {
    let input = Tensor::from_vec(vec![0.4, -0.7, 1.2, 0.05], &[4])
        .unwrap()
        .requires_grad();
    let loss = input.dropout(0.25, 11).unwrap().sum().unwrap();
    loss.backward().unwrap();
    let numeric = finite_difference(
        |value| value.dropout(0.25, 11).unwrap().sum().unwrap(),
        &input,
    );
    close(&input.grad().unwrap().to_vec(), &numeric);

    let positive = Tensor::from_vec(vec![0.2, -0.4], &[2])
        .unwrap()
        .requires_grad();
    let negative = Tensor::from_vec(vec![-0.3, 0.5], &[2])
        .unwrap()
        .requires_grad();
    positive.bpr(&negative).unwrap().backward().unwrap();
    let numeric_pos = finite_difference(
        |value| {
            value
                .bpr(&Tensor::from_vec(negative.to_vec(), negative.shape()).unwrap())
                .unwrap()
        },
        &positive,
    );
    close(&positive.grad().unwrap().to_vec(), &numeric_pos);
    let wide = Tensor::from_vec(vec![80.0], &[1]).unwrap();
    let narrow = Tensor::from_vec(vec![-80.0], &[1]).unwrap();
    assert!(wide.bpr(&narrow).unwrap().item().unwrap().is_finite());
    let huge = Tensor::from_vec(vec![1.0e20, -1.0e20], &[1, 2]).unwrap();
    assert!(huge
        .gelu()
        .unwrap()
        .to_vec()
        .iter()
        .all(|value| value.is_finite()));
}

#[test]
fn dropout_masks_change_with_the_seed_and_eval_does_not() {
    let values = Tensor::from_vec(vec![1.0; 32], &[32]).unwrap();
    let first = values.dropout(0.5, 1).unwrap().to_vec();
    let second = values.dropout(0.5, 2).unwrap().to_vec();
    assert_ne!(first, second);

    let ranker = Ranker::builder(4, 4, 6)
        .hidden_layers(&[4])
        .dropout(0.5)
        .seed(2)
        .build()
        .unwrap();
    let users = Tensor::from_vec(vec![0.1; 8], &[2, 4]).unwrap();
    let candidates = Tensor::from_vec(vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0], &[2, 3]).unwrap();
    ranker.eval();
    let left = ranker
        .score_candidates(&users, &candidates)
        .unwrap()
        .to_vec();
    let right = ranker
        .score_candidates(&users, &candidates)
        .unwrap()
        .to_vec();
    assert_eq!(left, right);
}

#[test]
fn shared_shelf_matches_per_row_scores_and_top_k_is_sorted() {
    let ranker = Ranker::new(4, 8, 4, 6, 4).unwrap();
    let users = Tensor::from_vec(vec![0.2, -0.1, 0.0, 0.4, 0.1, 0.2, -0.3, 0.0], &[2, 4]).unwrap();
    let shared = Tensor::from_vec(vec![0.0, 2.0, 5.0], &[3]).unwrap();
    let rows = Tensor::from_vec(vec![0.0, 2.0, 5.0, 0.0, 2.0, 5.0], &[2, 3]).unwrap();
    assert_eq!(
        ranker.score_shared(&users, &shared).unwrap().to_vec(),
        ranker.score_candidates(&users, &rows).unwrap().to_vec()
    );
    let ranked = ranker.rank_top_k(&users, &rows, 2).unwrap();
    let scores = ranked.scores.to_vec();
    assert!(scores[0] >= scores[1]);
    assert!(scores[2] >= scores[3]);
    let ids = ranked.ids.to_vec();
    for id in ids {
        assert!(id == 0.0 || id == 2.0 || id == 5.0);
    }
}

#[test]
fn unknown_ids_use_the_reserved_row() {
    let ranker = Ranker::builder(2, 2, 3)
        .hidden_layers(&[2])
        .unknown_item_id()
        .user_embedding(4)
        .unknown_user_id()
        .seed(5)
        .build()
        .unwrap();
    let users = Tensor::from_vec(vec![0.2, -0.1], &[1, 2]).unwrap();
    let user_ids = Tensor::from_vec(vec![99.0], &[1]).unwrap();
    let known_user = Tensor::from_vec(vec![4.0], &[1]).unwrap();
    let missing_item = Tensor::from_vec(vec![80.0], &[1, 1]).unwrap();
    let reserved_item = Tensor::from_vec(vec![3.0], &[1, 1]).unwrap();
    let missing = ranker
        .score_query(truegrad::Query {
            users: &users,
            candidates: &missing_item,
            user_ids: Some(&user_ids),
            context_ids: None,
        })
        .unwrap()
        .to_vec();
    let reserved = ranker
        .score_query(truegrad::Query {
            users: &users,
            candidates: &reserved_item,
            user_ids: Some(&known_user),
            context_ids: None,
        })
        .unwrap()
        .to_vec();
    assert_eq!(missing, reserved);
}

#[test]
fn feature_norm_and_checkpoint_hash_round_trip() {
    let mut ranker = Ranker::builder(2, 2, 4)
        .hidden_layers(&[4, 2])
        .context_embedding(3)
        .seed(6)
        .build()
        .unwrap();
    let users = Tensor::from_vec(vec![0.0, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
    let context = Tensor::from_vec(vec![0.0, 2.0], &[2]).unwrap();
    let candidates = Tensor::from_vec(vec![0.0, 1.0, 1.0, 2.0], &[2, 2]).unwrap();
    let before = ranker
        .score_query(truegrad::Query {
            users: &users,
            candidates: &candidates,
            user_ids: None,
            context_ids: Some(&context),
        })
        .unwrap()
        .to_vec();
    ranker.fit_feature_norm(&users).unwrap();
    let after = ranker
        .score_query(truegrad::Query {
            users: &users,
            candidates: &candidates,
            user_ids: None,
            context_ids: Some(&context),
        })
        .unwrap()
        .to_vec();
    assert_ne!(before, after);
    ranker.stamp(12);
    let path = temp("norm");
    ranker.save(&path).unwrap();
    let card = Ranker::validate_checkpoint(&path).unwrap();
    let json = card.to_json();
    assert!(json.contains("\"embedding_dim\":2"), "{json}");
    assert!(json.contains("\"features\":2"), "{json}");
    assert!(json.contains("\"trained_steps\":12"), "{json}");
    assert!(json.contains("\"hidden\":[4,2]"), "{json}");
    assert_eq!(card.model_hash, ranker.model_hash().unwrap());
    let loaded = Ranker::load(&path).unwrap();
    assert_eq!(
        loaded
            .score_query(truegrad::Query {
                users: &users,
                candidates: &candidates,
                user_ids: None,
                context_ids: Some(&context),
            })
            .unwrap()
            .to_vec(),
        after
    );
    let report = ranker
        .verify_serving_equivalence_with(&users, &candidates, None, Some(&context))
        .unwrap();
    assert_eq!(report.max_abs_diff, 0.0);
    println!("{report}");

    let mut bytes = fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    let corrupt = temp("corrupt-hash");
    fs::write(&corrupt, &bytes).unwrap();
    let err = Ranker::load(&corrupt).unwrap_err();
    assert!(err.to_string().contains("hash"), "{err}");
    let _ = fs::remove_file(&path);
}

#[test]
fn deeper_tower_and_bpr_train_a_step() {
    let ranker = Ranker::builder(4, 4, 8)
        .hidden_layers(&[6, 4])
        .user_embedding(5)
        .seed(8)
        .build()
        .unwrap();
    let users = Tensor::from_vec(vec![0.1, 0.2, -0.1, 0.0, 0.0, 0.1, 0.2, -0.2], &[2, 4]).unwrap();
    let user_ids = Tensor::from_vec(vec![1.0, 4.0], &[2]).unwrap();
    let positive = Tensor::from_vec(vec![0.0, 3.0], &[2]).unwrap();
    let negative = Tensor::from_vec(vec![2.0, 7.0], &[2]).unwrap();
    let before = ranker.parameters()[0].to_vec();
    let loss = ranker
        .bpr_loss_with(&users, &positive, &negative, Some(&user_ids), None)
        .unwrap();
    loss.backward().unwrap();
    let mut opt = AdamW::new(ranker.parameters(), 0.05).weight_decay(0.0);
    opt.step().unwrap();
    assert_ne!(ranker.parameters()[0].to_vec(), before);

    let catalog = ranker.retrieve_and_rank(&Tensor::from_vec(vec![0.1; 4], &[1, 4]).unwrap(), 3);
    let err = catalog.unwrap_err();
    assert!(err.to_string().contains("user or context"), "{err}");
}

#[test]
fn retrieve_and_rank_stays_inside_the_catalog() {
    let ranker = Ranker::builder(3, 3, 7)
        .hidden_layers(&[])
        .unknown_item_id()
        .seed(9)
        .build()
        .unwrap();
    let users = Tensor::from_vec(vec![0.2, -0.4, 0.1, 0.0, 0.3, -0.2], &[2, 3]).unwrap();
    let ranked = ranker.retrieve_and_rank(&users, 3).unwrap();
    assert_eq!(ranked.ids.shape(), &[2, 3]);
    for id in ranked.ids.to_vec() {
        assert!((0.0..7.0).contains(&id), "{id}");
    }
    let scores = ranked.scores.to_vec();
    assert!(scores[0] >= scores[1] && scores[1] >= scores[2]);
}

#[test]
fn corrupted_checkpoints_and_overflow_do_not_panic() {
    let mut state = 11u64;
    let mut below = |limit: usize| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 32) as usize) % limit
    };
    for case in 0..12 {
        let ranker =
            Ranker::new(2 + below(5), 2 + below(5), 2 + below(4), 3 + below(6), case).unwrap();
        let path = temp(&format!("fuzz-{case}"));
        ranker.save(&path).unwrap();
        let loaded = Ranker::load(&path).unwrap();
        assert_eq!(loaded.model_hash().unwrap(), ranker.model_hash().unwrap());
        let mut bytes = fs::read(&path).unwrap();
        let index = below(bytes.len());
        bytes[index] ^= 0xff;
        let bad = temp(&format!("fuzz-bad-{case}"));
        fs::write(&bad, &bytes).unwrap();
        let _ = Ranker::load(&bad);
        let _ = fs::remove_file(&path);
    }
    let err = Ranker::builder(4, 64, 2_000_000).build().unwrap_err();
    assert!(
        err.to_string().contains("too large") || err.to_string().contains("limit"),
        "{err}"
    );
}

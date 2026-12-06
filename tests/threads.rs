//! One loaded ranker serves many request threads with the same scores.

use std::sync::Arc;
use std::thread;

use truegrad::{AdamW, Linear, Ranker, Tensor};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn public_types_are_send_and_sync() {
    assert_send_sync::<Ranker>();
    assert_send_sync::<Tensor>();
    assert_send_sync::<Linear>();
    assert_send_sync::<AdamW>();
    assert_send_sync::<truegrad::Error>();
}

#[test]
fn concurrent_requests_score_bit_for_bit() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/v0_4.tgr");
    let ranker = Arc::new(Ranker::load(path).unwrap());
    let users = Tensor::randn(&[5, 6], 11);
    let candidates: Vec<f32> = (0..35).map(|index| (index % 21) as f32).collect();
    let candidates = Tensor::from_vec(candidates, &[5, 7]).unwrap();
    let user_ids = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 0.0], &[5]).unwrap();
    let context_ids = Tensor::from_vec(vec![0.0, 1.0, 2.0, 0.0, 1.0], &[5]).unwrap();
    let query = |ranker: &Ranker| {
        ranker
            .score_query(truegrad::Query {
                users: &users,
                candidates: &candidates,
                user_ids: Some(&user_ids),
                context_ids: Some(&context_ids),
            })
            .unwrap()
            .to_vec()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    let want = query(&ranker);
    thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let ranker = Arc::clone(&ranker);
                let query = &query;
                let want = &want;
                scope.spawn(move || {
                    for _ in 0..50 {
                        assert_eq!(&query(&ranker), want);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
    });
}

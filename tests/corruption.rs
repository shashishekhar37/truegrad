//! A damaged checkpoint is an error, never a panic and never a silent load.

use std::panic::{catch_unwind, AssertUnwindSafe};

use truegrad::Ranker;

fn fixture() -> Vec<u8> {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/v0_4.tgr"
    ))
    .unwrap()
}

fn scratch(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("truegrad-corrupt-{tag}-{}.tgr", std::process::id()))
}

/// Loads `bytes` and reports whether it loaded. Panics fail the test.
fn loads(path: &std::path::Path, bytes: &[u8]) -> bool {
    std::fs::write(path, bytes).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        let validated = Ranker::validate_checkpoint(path).is_ok();
        let loaded = Ranker::load(path).is_ok();
        assert_eq!(validated, loaded, "validate and load disagree");
        loaded
    }));
    result.unwrap_or_else(|_| panic!("loading {} bytes panicked", bytes.len()))
}

#[test]
fn every_truncation_is_refused() {
    let bytes = fixture();
    let path = scratch("truncate");
    for len in 0..bytes.len() {
        assert!(!loads(&path, &bytes[..len]), "a {len}-byte prefix loaded");
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(!loads(&path, &longer), "trailing byte accepted");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn every_flipped_weight_byte_is_refused_and_no_flip_panics() {
    let bytes = fixture();
    let path = scratch("flip");
    // Header: magic, 4 config words, 2 hidden widths, 3 more words, dropout,
    // steps, the timestamp, then the 32-byte hash. Everything after the hash
    // is covered by the hash.
    let card = Ranker::validate_checkpoint(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/v0_4.tgr"
    ))
    .unwrap();
    let header = 4 + 4 * 4 + 4 * card.hidden.len() + 3 * 4 + 4 + 8 + 4 + card.trained_at.len();
    let weights = header + 32;
    for index in 0..bytes.len() {
        let mut damaged = bytes.clone();
        damaged[index] ^= 0x5a;
        let loaded = loads(&path, &damaged);
        if index >= header {
            assert!(
                !loaded,
                "flipping byte {index} of the hash or weights loaded"
            );
        }
    }
    assert!(weights < bytes.len());
    std::fs::remove_file(&path).unwrap();
}

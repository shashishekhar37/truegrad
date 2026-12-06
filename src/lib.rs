//! A slate ranker that serves the checkpoint it trained, on eager f32
//! tensors with a reverse-mode tape.
//!
//! A retriever has already picked a shelf of titles. [`Ranker::score`] turns
//! one household feature vector and those title ids into one score per
//! title. Training calls that function, runs [`Tensor::backward`], and steps
//! [`AdamW`]. [`Ranker::save`] writes a hashed, versioned checkpoint. The
//! service calls [`Ranker::load`] and the same `score`, so the number the
//! nightly job saw is the number the request gets.
//!
//! ```
//! use truegrad::{AdamW, Ranker, SlateBatch, Tensor};
//!
//! # fn main() -> truegrad::Result<()> {
//! // 4 household features, 8-wide embeddings, 10 titles.
//! let ranker = Ranker::builder(4, 8, 10).hidden_layers(&[16]).seed(1).build()?;
//!
//! // Two households, each shown a shelf of three titles; column 0 was played.
//! let batch = SlateBatch {
//!     users: Tensor::from_vec(vec![0.2, -0.1, 0.0, 0.4, 0.3, 0.1, -0.2, 0.5], &[2, 4])?,
//!     candidates: Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 1.0, 4.0], &[2, 3])?,
//!     played_index: Tensor::from_vec(vec![0.0, 0.0], &[2])?,
//! };
//! let mut optimizer = AdamW::new(ranker.parameters(), 0.01);
//! for _ in 0..10 {
//!     ranker.loss(&batch)?.backward()?;
//!     optimizer.step()?;
//! }
//!
//! let path = std::env::temp_dir().join("truegrad-doc-example.tgr");
//! ranker.eval();
//! ranker.save(&path)?;
//! let served = Ranker::load(&path)?;
//! assert_eq!(
//!     ranker.score(&batch.users, &batch.candidates)?.to_vec(),
//!     served.score(&batch.users, &batch.candidates)?.to_vec(),
//! );
//! # std::fs::remove_file(&path).ok();
//! # Ok(())
//! # }
//! ```
//!
//! # Guarantees
//!
//! - Every tensor op's forward value and gradient match PyTorch 2.15 within
//!   `2e-5`. The reference numbers are regenerated from PyTorch in CI.
//! - Scores are deterministic: the same checkpoint and input give the same
//!   f32 bits on every call, thread, and release. Faster kernels keep the
//!   summation order; a test holds this release to the scores 0.4.0 produced.
//! - A checkpoint that is truncated, has trailing bytes, has the wrong
//!   shapes, or whose weights no longer match the stored SHA-256 is an
//!   error, not a model.
//! - NaN and infinity are refused at the boundary: in [`Tensor::from_vec`],
//!   in [`AdamW::step`] before any weight is written, and in a score.
//!
//! # Scope
//!
//! CPU, f32, one thread per call. A [`Ranker`] is `Send + Sync`; share one
//! loaded model across request threads.

#![warn(missing_docs)]

mod error;
mod kernels;
mod layout;
mod metrics;
mod nn;
mod ops;
mod ranker;
mod sha256;
mod tape;
mod tensor;

pub use error::Error;
pub use metrics::{mean_average_precision, mrr, ndcg_at_k, precision_at_k, recall_at_k};
pub use nn::{AdamW, Embedding, Linear};
pub use ranker::{
    Explanation, ModelCard, Query, Ranker, RankerBuilder, RankerConfig, Ranking, ServingReport,
    SlateBatch,
};
pub use tensor::{Rng, Tensor};

/// The crate's result type.
pub type Result<T> = std::result::Result<T, Error>;

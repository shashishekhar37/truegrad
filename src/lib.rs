//! Eager f32 tensors with a reverse-mode tape, and a slate ranker that
//! serves the checkpoint it trained.
//!
//! Every tensor operation in this crate is checked, in the test suite, against
//! PyTorch's forward value and gradient. A leaf is marked with
//! [`Tensor::requires_grad`], a scalar loss calls [`Tensor::backward`], and
//! [`AdamW`] updates the same values [`Ranker::save`] writes.
//! [`Ranker::load`] reads that file and [`Ranker::score`] ranks a shelf.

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

pub type Result<T> = std::result::Result<T, Error>;

//! Eager f32 tensors with a reverse-mode tape.
//!
//! Every operation in this crate is checked, in the test suite, against
//! PyTorch's forward value and gradient. A leaf is marked with
//! [`Tensor::requires_grad`], a scalar loss calls [`Tensor::backward`], and
//! [`AdamW`] updates the same values a serving process would read.

mod error;
mod layout;
mod nn;
mod ops;
mod tape;
mod tensor;

pub use error::Error;
pub use nn::{AdamW, Embedding, Linear};
pub use tensor::{Rng, Tensor};

pub type Result<T> = std::result::Result<T, Error>;

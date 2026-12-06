use std::sync::{Arc, RwLock};

use crate::layout::numel;
use crate::tape::{Backward, History};
use crate::Error;

/// A million titles at 64 dimensions fits under this cap.
const MAX_TENSOR_VALUES: usize = 64_000_000;

fn checked_numel(shape: &[usize]) -> Result<usize, Error> {
    let mut count = 1usize;
    for dim in shape {
        count = count
            .checked_mul(*dim)
            .ok_or_else(|| Error::new(format!("shape {shape:?} is too large")))?;
        if count > MAX_TENSOR_VALUES {
            return Err(Error::new(format!(
                "shape {shape:?} exceeds {MAX_TENSOR_VALUES} values"
            )));
        }
    }
    Ok(count)
}

/// An owned, contiguous f32 tensor. Cloning shares the values.
///
/// Call [`Tensor::requires_grad`] on a leaf, build a graph with the methods
/// in the [`ops`](crate::Tensor) impl, then [`Tensor::backward`] on a scalar
/// loss. The leaf gradient is [`Tensor::grad`].
#[derive(Clone)]
pub struct Tensor {
    data: Arc<RwLock<Vec<f32>>>,
    shape: Vec<usize>,
    history: Option<Arc<History>>,
}

impl Tensor {
    /// Row-major tensor. `values.len()` must equal the product of `shape`.
    /// An empty shape is a scalar and holds one value. Every value must be finite.
    pub fn from_vec(values: Vec<f32>, shape: &[usize]) -> Result<Self, Error> {
        let count = checked_numel(shape)?;
        if values.len() != count {
            return Err(Error::new(format!(
                "shape {shape:?} holds {count} values, got {}",
                values.len()
            )));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::new(
                "tensor values must be finite; NaN and infinity are refused",
            ));
        }
        Ok(Self::from_parts(values, shape.to_vec(), None))
    }

    /// A rank-0 tensor. Panics if `value` is not finite.
    pub fn scalar(value: f32) -> Self {
        Self::from_vec(vec![value], &[]).expect("scalar shape holds one value")
    }

    /// A tensor of zeros.
    pub fn zeros(shape: &[usize]) -> Self {
        Self::from_vec(vec![0.0; numel(shape)], shape).expect("zeros length matches shape")
    }

    /// A tensor of ones.
    pub fn ones(shape: &[usize]) -> Self {
        Self::from_vec(vec![1.0; numel(shape)], shape).expect("ones length matches shape")
    }

    /// Standard normal values from a fixed seed, so a run can be repeated.
    pub fn randn(shape: &[usize], seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let values = (0..numel(shape)).map(|_| rng.normal()).collect();
        Self::from_vec(values, shape).expect("randn length matches shape")
    }

    /// Leaf that records a gradient. Returns a handle that shares these values.
    pub fn requires_grad(&self) -> Self {
        if self.history.is_some() {
            return self.clone();
        }
        Self {
            data: Arc::clone(&self.data),
            shape: self.shape.clone(),
            history: Some(History::leaf()),
        }
    }

    /// The dimensions, outermost first.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of values.
    pub fn numel(&self) -> usize {
        numel(&self.shape)
    }

    /// A row-major copy of the values.
    pub fn to_vec(&self) -> Vec<f32> {
        self.read(<[f32]>::to_vec)
    }

    /// The value of a one-element tensor.
    pub fn item(&self) -> Result<f32, Error> {
        if self.numel() != 1 {
            return Err(Error::new(format!(
                "item() expects a scalar, found shape {:?}",
                self.shape
            )));
        }
        Ok(self.to_vec()[0])
    }

    /// Gradient of a leaf after [`Tensor::backward`], shaped like this tensor.
    pub fn grad(&self) -> Result<Self, Error> {
        let history = self
            .history
            .as_ref()
            .ok_or_else(|| Error::new("grad() is for a tensor created with requires_grad()"))?;
        let grad = history.grad().ok_or_else(|| {
            Error::new("gradient is empty; call backward() on a loss that uses this tensor")
        })?;
        Self::from_vec(grad, &self.shape)
    }

    /// Drops the stored leaf gradient so the next backward starts clean.
    pub fn zero_grad(&self) {
        if let Some(history) = &self.history {
            history.zero();
        }
    }

    /// Seeds this scalar with gradient 1 and walks every parent that requires grad.
    pub fn backward(&self) -> Result<(), Error> {
        if self.numel() != 1 {
            return Err(Error::new(format!(
                "backward() expects a scalar loss, found shape {:?}",
                self.shape
            )));
        }
        let history = self
            .history
            .as_ref()
            .ok_or_else(|| Error::new("backward() needs a tensor that requires grad"))?;
        history.backward()
    }

    pub(crate) fn detached(values: Vec<f32>, shape: Vec<usize>) -> Self {
        Self::from_parts(values, shape, None)
    }

    pub(crate) fn from_parts(
        values: Vec<f32>,
        shape: Vec<usize>,
        history: Option<Arc<History>>,
    ) -> Self {
        Self {
            data: Arc::new(RwLock::new(values)),
            shape,
            history,
        }
    }

    /// Connect `values` to `parents` through `backward`.
    ///
    /// `backward` receives the upstream gradient and adds into the parents it captured.
    pub(crate) fn record(
        values: Vec<f32>,
        shape: Vec<usize>,
        parents: Vec<Arc<History>>,
        backward: Option<Backward>,
    ) -> Self {
        if parents.is_empty() {
            return Self::detached(values, shape);
        }
        let backward = backward.unwrap_or_else(|| Box::new(|_| {}));
        Self::from_parts(values, shape, Some(History::op(parents, backward)))
    }

    /// A tensor over the same storage with another shape of equal size.
    pub(crate) fn view(&self, shape: Vec<usize>, history: Option<Arc<History>>) -> Self {
        debug_assert_eq!(numel(&shape), self.numel());
        Self {
            data: Arc::clone(&self.data),
            shape,
            history,
        }
    }

    pub(crate) fn values(&self) -> Vec<f32> {
        self.to_vec()
    }

    /// Borrows the values without copying them. Do not call `read` on another
    /// tensor inside `f`: the two may share storage.
    pub(crate) fn read<R>(&self, f: impl FnOnce(&[f32]) -> R) -> R {
        f(&self.data.read().expect("tensor lock"))
    }

    pub(crate) fn history(&self) -> Option<Arc<History>> {
        self.history.clone()
    }

    pub(crate) fn replace_values(&self, values: Vec<f32>) {
        *self.data.write().expect("tensor lock") = values;
    }

    pub(crate) fn parents(inputs: &[&Self]) -> Vec<Arc<History>> {
        inputs
            .iter()
            .filter_map(|input| input.history.clone())
            .collect()
    }
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let values = self.to_vec();
        let preview: Vec<_> = values.iter().take(8).copied().collect();
        write!(
            f,
            "Tensor shape={:?} values={preview:?}{}",
            self.shape,
            if values.len() > 8 { " ..." } else { "" }
        )
    }
}

/// Tiny generator for [`Tensor::randn`]. Not a cryptographic stream.
pub struct Rng {
    state: u64,
}

impl Rng {
    /// A generator with a fixed seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    fn next_u32(&mut self) -> u32 {
        // Numerical Recipes LCG.
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.state >> 32) as u32
    }

    /// Uniform value in `(0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u32() as f32 + 1.0) / (u32::MAX as f32 + 2.0)
    }

    /// A standard normal value (Box-Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = (self.next_u32() as f32 + 1.0) / (u32::MAX as f32 + 2.0);
        let u2 = (self.next_u32() as f32 + 1.0) / (u32::MAX as f32 + 2.0);
        (-2.0 * libm::logf(u1)).sqrt() * libm::cosf(2.0 * std::f32::consts::PI * u2)
    }
}

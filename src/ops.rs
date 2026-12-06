use crate::kernels;
use crate::layout::{as_index, broadcast_shapes, expand, numel, reduce_to};
use crate::tape::History;
use crate::tensor::Tensor;
use crate::Error;

const LAYER_NORM_EPS: f32 = 1e-5;

impl Tensor {
    /// Elementwise sum with NumPy broadcasting, like `torch.add`.
    pub fn add(&self, other: &Tensor) -> Result<Tensor, Error> {
        let shape = broadcast_shapes(self.shape(), other.shape())?;
        let left = self.values();
        let right = other.values();
        let values = zip_broadcast(
            &left,
            self.shape(),
            &right,
            other.shape(),
            &shape,
            |a, b| a + b,
        );
        let left_h = self.history();
        let right_h = other.history();
        binary(
            self,
            other,
            values,
            shape,
            move |grad, out_shape, left_shape, right_shape| {
                if let Some(history) = &left_h {
                    history.acc(&reduce_to(grad, out_shape, left_shape));
                }
                if let Some(history) = &right_h {
                    history.acc(&reduce_to(grad, out_shape, right_shape));
                }
            },
        )
    }

    /// Elementwise product with NumPy broadcasting, like `torch.mul`.
    pub fn mul(&self, other: &Tensor) -> Result<Tensor, Error> {
        let shape = broadcast_shapes(self.shape(), other.shape())?;
        let left = self.values();
        let right = other.values();
        let left_exp = expand(&left, self.shape(), &shape);
        let right_exp = expand(&right, other.shape(), &shape);
        let values: Vec<f32> = left_exp
            .iter()
            .zip(&right_exp)
            .map(|(a, b)| a * b)
            .collect();
        let left_saved = left_exp;
        let right_saved = right_exp;
        let left_h = self.history();
        let right_h = other.history();
        binary(
            self,
            other,
            values,
            shape,
            move |grad, out_shape, left_shape, right_shape| {
                if let Some(history) = &left_h {
                    let full: Vec<f32> =
                        grad.iter().zip(&right_saved).map(|(g, b)| g * b).collect();
                    history.acc(&reduce_to(&full, out_shape, left_shape));
                }
                if let Some(history) = &right_h {
                    let full: Vec<f32> = grad.iter().zip(&left_saved).map(|(g, a)| g * a).collect();
                    history.acc(&reduce_to(&full, out_shape, right_shape));
                }
            },
        )
    }

    /// `max(x, 0)`. The gradient at 0 is 0, as in PyTorch.
    pub fn relu(&self) -> Result<Tensor, Error> {
        let input = self.values();
        let values: Vec<f32> = input
            .iter()
            .map(|v| if *v > 0.0 { *v } else { 0.0 })
            .collect();
        let history = self.history();
        unary(self, values, self.shape(), move |grad| {
            if let Some(history) = &history {
                let next: Vec<f32> = grad
                    .iter()
                    .zip(&input)
                    .map(|(g, x)| if *x > 0.0 { *g } else { 0.0 })
                    .collect();
                history.acc(&next);
            }
        })
    }

    /// Exact-erf GELU, the same formula as `torch.nn.GELU`.
    pub fn gelu(&self) -> Result<Tensor, Error> {
        let input = self.values();
        let values = input.iter().copied().map(gelu).collect();
        let history = self.history();
        unary(self, values, self.shape(), move |grad| {
            if let Some(history) = &history {
                let next: Vec<f32> = grad
                    .iter()
                    .zip(&input)
                    .map(|(g, x)| g * gelu_prime(*x))
                    .collect();
                history.acc(&next);
            }
        })
    }

    /// Softmax over the last dimension.
    pub fn softmax(&self) -> Result<Tensor, Error> {
        if self.shape().is_empty() {
            return Err(Error::new("softmax expects at least one dimension"));
        }
        let width = *self.shape().last().expect("rank checked");
        let input = self.values();
        let probs = softmax_rows(&input, width);
        let saved = probs.clone();
        let history = self.history();
        unary(self, probs, self.shape(), move |grad| {
            if let Some(history) = &history {
                let mut next = vec![0.0; grad.len()];
                let rows = grad.len() / width;
                for row in 0..rows {
                    let start = row * width;
                    let mut dot = 0.0;
                    for col in 0..width {
                        dot += saved[start + col] * grad[start + col];
                    }
                    for col in 0..width {
                        let y = saved[start + col];
                        next[start + col] = y * (grad[start + col] - dot);
                    }
                }
                history.acc(&next);
            }
        })
    }

    /// Sum of every element, as a scalar.
    pub fn sum(&self) -> Result<Tensor, Error> {
        let total = self.values().iter().sum();
        let count = self.numel();
        let history = self.history();
        unary(self, vec![total], &[], move |grad| {
            if let Some(history) = &history {
                history.acc(&vec![grad[0]; count]);
            }
        })
    }

    /// Matrix product.
    ///
    /// Accepts `[m, k] @ [k, n]`, `[b, m, k] @ [b, k, n]`, and
    /// `[..., k] @ [k, n]` (the weight is shared across the leading dims).
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, Error> {
        let spec = matmul_spec(self.shape(), other.shape())?;
        let left_h = self.history();
        let right_h = other.history();
        // Copy the left side; borrow the right, which is usually a weight
        // shared by every request. Keep a copy only when backward needs it.
        let left = self.values();
        let (values, right_saved) = other.read(|right| {
            let values = gemm(
                &left,
                right,
                spec.batch,
                spec.rows,
                spec.contract,
                spec.cols,
                spec.right_batched,
            );
            let saved = if left_h.is_some() {
                right.to_vec()
            } else {
                Vec::new()
            };
            (values, saved)
        });
        let left_saved = if right_h.is_some() { left } else { Vec::new() };
        let out_shape = spec.out_shape.clone();
        let spec_back = spec;
        binary(
            self,
            other,
            values,
            out_shape,
            move |grad, _out, _ls, _rs| {
                let spec = &spec_back;
                if let Some(history) = &left_h {
                    let grad_left = gemm_left_grad(
                        grad,
                        &right_saved,
                        spec.batch,
                        spec.rows,
                        spec.contract,
                        spec.cols,
                        spec.right_batched,
                    );
                    history.acc(&grad_left);
                }
                if let Some(history) = &right_h {
                    let grad_right = gemm_right_grad(
                        &left_saved,
                        grad,
                        spec.batch,
                        spec.rows,
                        spec.contract,
                        spec.cols,
                        spec.right_batched,
                    );
                    history.acc(&grad_right);
                }
            },
        )
    }

    /// `self @ other^T` without building the transpose: `[..., m, k]` with a
    /// shared `[n, k]`, or `[b, m, k]` with `[b, n, k]`. This is how a linear
    /// layer applies its `[out, in]` weight and how a user vector meets title
    /// rows. Values and gradients are bit-identical to
    /// `self.matmul(&other.transpose()?)`.
    pub(crate) fn matmul_t(&self, other: &Tensor) -> Result<Tensor, Error> {
        let rank = other.shape().len();
        if rank < 2 {
            return Err(Error::new(format!(
                "matmul_t expects rank >= 2, found {:?}",
                other.shape()
            )));
        }
        let mut swapped = other.shape().to_vec();
        swapped.swap(rank - 2, rank - 1);
        let spec = matmul_spec(self.shape(), &swapped)?;
        let (rows, contract, cols) = (spec.rows, spec.contract, spec.cols);
        let left_h = self.history();
        let right_h = other.history();
        let left = self.values();
        let (values, right_saved) = other.read(|right| {
            let mut out = vec![0.0; spec.batch * rows * cols];
            if spec.right_batched {
                for bat in 0..spec.batch {
                    kernels::gemm_nt(
                        &left[bat * rows * contract..(bat + 1) * rows * contract],
                        &right[bat * cols * contract..(bat + 1) * cols * contract],
                        &mut out[bat * rows * cols..(bat + 1) * rows * cols],
                        rows,
                        contract,
                        cols,
                    );
                }
            } else {
                kernels::gemm_nt(&left, right, &mut out, spec.batch * rows, contract, cols);
            }
            let saved = if left_h.is_some() {
                right.to_vec()
            } else {
                Vec::new()
            };
            (out, saved)
        });
        let left_saved = if right_h.is_some() { left } else { Vec::new() };
        let right_batched = spec.right_batched;
        let batch = spec.batch;
        let right_len = other.numel();
        binary(
            self,
            other,
            values,
            spec.out_shape,
            move |grad, _out, _ls, _rs| {
                if let Some(history) = &left_h {
                    // d(left) = grad @ right, with right as stored: [n, k].
                    let mut next = vec![0.0; batch * rows * contract];
                    if right_batched {
                        for bat in 0..batch {
                            kernels::gemm_nn(
                                &grad[bat * rows * cols..(bat + 1) * rows * cols],
                                &right_saved[bat * cols * contract..(bat + 1) * cols * contract],
                                &mut next[bat * rows * contract..(bat + 1) * rows * contract],
                                rows,
                                cols,
                                contract,
                            );
                        }
                    } else {
                        kernels::gemm_nn(
                            grad,
                            &right_saved,
                            &mut next,
                            batch * rows,
                            cols,
                            contract,
                        );
                    }
                    history.acc(&next);
                }
                if let Some(history) = &right_h {
                    // d(right) = grad^T @ left per batch, summed in batch order
                    // when the right side is shared.
                    let mut next = vec![0.0; right_len];
                    let mut part = vec![0.0; cols * contract];
                    for bat in 0..batch {
                        let grad_t = kernels::transpose(
                            &grad[bat * rows * cols..(bat + 1) * rows * cols],
                            rows,
                            cols,
                        );
                        kernels::gemm_nn(
                            &grad_t,
                            &left_saved[bat * rows * contract..(bat + 1) * rows * contract],
                            &mut part,
                            cols,
                            rows,
                            contract,
                        );
                        let base = if right_batched {
                            bat * cols * contract
                        } else {
                            0
                        };
                        for (slot, value) in
                            next[base..base + cols * contract].iter_mut().zip(&part)
                        {
                            *slot += *value;
                        }
                    }
                    history.acc(&next);
                }
            },
        )
    }

    /// Swaps the last two dimensions and returns a contiguous tensor.
    pub fn transpose(&self) -> Result<Tensor, Error> {
        if self.shape().len() < 2 {
            return Err(Error::new(format!(
                "transpose expects rank >= 2, found {:?}",
                self.shape()
            )));
        }
        let input = self.values();
        let (values, shape) = transpose_last(&input, self.shape());
        let history = self.history();
        let backward_shape = shape.clone();
        unary(self, values, &shape, move |grad| {
            if let Some(history) = &history {
                let (back, _) = transpose_last(grad, &backward_shape);
                history.acc(&back);
            }
        })
    }

    /// The same values in row-major order with a new shape. The result shares
    /// storage with `self`, like a PyTorch view; nothing is copied.
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor, Error> {
        if numel(shape) != self.numel() {
            return Err(Error::new(format!(
                "cannot reshape {:?} ({} values) into {shape:?}",
                self.shape(),
                self.numel()
            )));
        }
        let history = self.history().map(|parent| {
            let upstream = std::sync::Arc::clone(&parent);
            History::op(
                vec![parent],
                Box::new(move |grad: &[f32]| upstream.acc(grad)),
            )
        });
        Ok(self.view(shape.to_vec(), history))
    }

    /// Layer norm over the last dimension. `weight` and `bias` have that length.
    /// Epsilon is `1e-5`, matching `torch.nn.functional.layer_norm`.
    #[allow(clippy::needless_range_loop)]
    pub fn layer_norm(&self, weight: &Tensor, bias: &Tensor) -> Result<Tensor, Error> {
        if self.shape().is_empty() {
            return Err(Error::new("layer_norm expects at least one dimension"));
        }
        let width = *self.shape().last().expect("rank checked");
        if weight.shape() != [width] || bias.shape() != [width] {
            return Err(Error::new(format!(
                "layer_norm weight and bias must have shape [{width}]"
            )));
        }
        let input = self.values();
        let gamma = weight.values();
        let beta = bias.values();
        let (values, xhat, rstd) = layer_norm_forward(&input, &gamma, &beta, width, LAYER_NORM_EPS);
        let rows = input.len() / width;
        let input_saved = input;
        let gamma_saved = gamma;
        let xhat_saved = xhat;
        let rstd_saved = rstd;
        let x_h = self.history();
        let gamma_h = weight.history();
        let beta_h = bias.history();
        let parents = Tensor::parents(&[self, weight, bias]);
        let out_shape = self.shape().to_vec();
        Ok(Tensor::record(
            values,
            out_shape,
            parents,
            Some(Box::new(move |grad| {
                let mut dx = vec![0.0; input_saved.len()];
                let mut dgamma = vec![0.0; width];
                let mut dbeta = vec![0.0; width];
                for row in 0..rows {
                    let start = row * width;
                    let inv = rstd_saved[row];
                    let mut sum_dxhat = 0.0;
                    let mut sum_dxhat_xhat = 0.0;
                    for col in 0..width {
                        let dxhat = grad[start + col] * gamma_saved[col];
                        sum_dxhat += dxhat;
                        sum_dxhat_xhat += dxhat * xhat_saved[start + col];
                        dgamma[col] += grad[start + col] * xhat_saved[start + col];
                        dbeta[col] += grad[start + col];
                    }
                    let scale = width as f32;
                    for col in 0..width {
                        let dxhat = grad[start + col] * gamma_saved[col];
                        let xh = xhat_saved[start + col];
                        dx[start + col] =
                            inv * (dxhat - sum_dxhat / scale - xh * sum_dxhat_xhat / scale);
                    }
                }
                if let Some(history) = &x_h {
                    history.acc(&dx);
                }
                if let Some(history) = &gamma_h {
                    history.acc(&dgamma);
                }
                if let Some(history) = &beta_h {
                    history.acc(&dbeta);
                }
            })),
        ))
    }

    /// Gathers rows of `weight` (`[table, dim]`) with whole-number ids.
    pub fn embedding(weight: &Tensor, ids: &Tensor) -> Result<Tensor, Error> {
        if weight.shape().len() != 2 {
            return Err(Error::new(format!(
                "embedding weight must have shape [table, dim], found {:?}",
                weight.shape()
            )));
        }
        let table = weight.shape()[0];
        let dim = weight.shape()[1];
        let index_values = ids.values();
        let indexes = index_values
            .iter()
            .map(|value| as_index(*value, table, "embedding"))
            .collect::<Result<Vec<_>, _>>()?;
        let gathered = weight.read(|rows| {
            let mut gathered = Vec::with_capacity(indexes.len() * dim);
            for index in &indexes {
                gathered.extend_from_slice(&rows[index * dim..(index + 1) * dim]);
            }
            gathered
        });
        let mut out_shape = ids.shape().to_vec();
        out_shape.push(dim);
        if ids.history().is_some() {
            return Err(Error::new(
                "embedding does not differentiate through the id tensor",
            ));
        }
        let weight_h = weight.history();
        let parents = Tensor::parents(&[weight]);
        Ok(Tensor::record(
            gathered,
            out_shape,
            parents,
            Some(Box::new(move |grad| {
                if let Some(history) = &weight_h {
                    let mut next = vec![0.0; table * dim];
                    for (row, index) in indexes.iter().copied().enumerate() {
                        for col in 0..dim {
                            next[index * dim + col] += grad[row * dim + col];
                        }
                    }
                    history.acc(&next);
                }
            })),
        ))
    }

    /// Mean squared error. Shapes must match.
    pub fn mse(&self, target: &Tensor) -> Result<Tensor, Error> {
        if self.shape() != target.shape() {
            return Err(Error::new(format!(
                "mse shapes must match, found {:?} and {:?}",
                self.shape(),
                target.shape()
            )));
        }
        let pred = self.values();
        let goal = target.values();
        let scale = pred.len() as f32;
        let mut loss = 0.0;
        let mut diff = Vec::with_capacity(pred.len());
        for (left, right) in pred.iter().zip(&goal) {
            let delta = left - right;
            diff.push(delta);
            loss += delta * delta;
        }
        loss /= scale;
        let pred_h = self.history();
        let target_h = target.history();
        let parents = Tensor::parents(&[self, target]);
        Ok(Tensor::record(
            vec![loss],
            vec![],
            parents,
            Some(Box::new(move |grad| {
                let upstream = grad[0] * 2.0 / scale;
                if pred_h.is_some() || target_h.is_some() {
                    let mut dpred = Vec::with_capacity(diff.len());
                    let mut dtarget = Vec::with_capacity(diff.len());
                    for delta in &diff {
                        dpred.push(delta * upstream);
                        dtarget.push(-delta * upstream);
                    }
                    if let Some(history) = &pred_h {
                        history.acc(&dpred);
                    }
                    if let Some(history) = &target_h {
                        history.acc(&dtarget);
                    }
                }
            })),
        ))
    }

    /// Mean cross-entropy. `logits` is `[batch, class]` and `target` is
    /// `[batch]` of whole-number class ids.
    pub fn cross_entropy(&self, target: &Tensor) -> Result<Tensor, Error> {
        if self.shape().len() != 2 {
            return Err(Error::new(format!(
                "cross_entropy logits must have shape [batch, class], found {:?}",
                self.shape()
            )));
        }
        let batch = self.shape()[0];
        let classes = self.shape()[1];
        if target.shape() != [batch] {
            return Err(Error::new(format!(
                "cross_entropy target must have shape [{batch}]"
            )));
        }
        if target.history().is_some() {
            return Err(Error::new(
                "cross_entropy does not differentiate through the class ids",
            ));
        }
        let logits = self.values();
        let mut indexes = Vec::with_capacity(batch);
        for value in target.values() {
            indexes.push(as_index(value, classes, "class")?);
        }
        let (loss, mut dlogits) = cross_entropy_forward(&logits, &indexes, batch, classes);
        let logits_h = self.history();
        let parents = Tensor::parents(&[self]);
        Ok(Tensor::record(
            vec![loss],
            vec![],
            parents,
            Some(Box::new(move |grad| {
                if let Some(history) = &logits_h {
                    for value in &mut dlogits {
                        *value *= grad[0];
                    }
                    history.acc(&dlogits);
                }
            })),
        ))
    }

    /// Inverted dropout. `probability` is the chance of zeroing a value.
    /// The same `seed` repeats the mask. Serving code should skip this and
    /// call the ranker in eval mode instead.
    pub fn dropout(&self, probability: f32, seed: u64) -> Result<Tensor, Error> {
        if !(0.0..1.0).contains(&probability) {
            return Err(Error::new(
                "dropout probability must be in the range 0.0..1.0",
            ));
        }
        let values = self.values();
        if probability == 0.0 {
            let history = self.history();
            return unary(self, values, self.shape(), move |grad| {
                if let Some(history) = &history {
                    history.acc(grad);
                }
            });
        }
        let scale = 1.0 / (1.0 - probability);
        let mut rng_state = seed | 1;
        let mut mask = Vec::with_capacity(values.len());
        let mut out = Vec::with_capacity(values.len());
        for value in &values {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            let unit = ((rng_state >> 32) as f32 + 1.0) / (u32::MAX as f32 + 2.0);
            let kept = if unit >= probability { scale } else { 0.0 };
            mask.push(kept);
            out.push(value * kept);
        }
        let history = self.history();
        unary(self, out, self.shape(), move |grad| {
            if let Some(history) = &history {
                let next: Vec<f32> = grad
                    .iter()
                    .zip(&mask)
                    .map(|(upstream, kept)| upstream * kept)
                    .collect();
                history.acc(&next);
            }
        })
    }

    /// Mean pairwise logistic loss, `mean(softplus(-(self - other)))`.
    /// Both tensors must have the same shape. This is BPR.
    pub fn bpr(&self, other: &Tensor) -> Result<Tensor, Error> {
        if self.shape() != other.shape() {
            return Err(Error::new(format!(
                "bpr shapes must match, found {:?} and {:?}",
                self.shape(),
                other.shape()
            )));
        }
        let positive = self.values();
        let negative = other.values();
        if positive.is_empty() {
            return Err(Error::new("bpr expects at least one pair"));
        }
        let scale = positive.len() as f32;
        let mut loss = 0.0;
        let mut d_positive = Vec::with_capacity(positive.len());
        let mut d_negative = Vec::with_capacity(positive.len());
        for (left, right) in positive.iter().zip(&negative) {
            let (value, grad) = softplus_neg(*left - *right);
            loss += value;
            d_positive.push(grad / scale);
            d_negative.push(-grad / scale);
        }
        loss /= scale;
        let left_h = self.history();
        let right_h = other.history();
        let parents = Tensor::parents(&[self, other]);
        Ok(Tensor::record(
            vec![loss],
            vec![],
            parents,
            Some(Box::new(move |grad| {
                let upstream = grad[0];
                if let Some(history) = &left_h {
                    history.acc(
                        &d_positive
                            .iter()
                            .map(|value| value * upstream)
                            .collect::<Vec<_>>(),
                    );
                }
                if let Some(history) = &right_h {
                    history.acc(
                        &d_negative
                            .iter()
                            .map(|value| value * upstream)
                            .collect::<Vec<_>>(),
                    );
                }
            })),
        ))
    }
}

fn softplus_neg(x: f32) -> (f32, f32) {
    // log(1 + exp(-x)), and its derivative -1 / (1 + exp(x)).
    let value = if x >= 0.0 {
        libm::log1pf(libm::expf(-x))
    } else {
        -x + libm::log1pf(libm::expf(x))
    };
    let grad = if x >= 80.0 {
        0.0
    } else {
        -1.0 / (1.0 + libm::expf(x))
    };
    (value, grad)
}

fn unary(
    input: &Tensor,
    values: Vec<f32>,
    shape: &[usize],
    backward: impl FnMut(&[f32]) + Send + 'static,
) -> Result<Tensor, Error> {
    let _ = input;
    let parents = Tensor::parents(&[input]);
    Ok(Tensor::record(
        values,
        shape.to_vec(),
        parents,
        Some(Box::new(backward)),
    ))
}

fn binary(
    left: &Tensor,
    right: &Tensor,
    values: Vec<f32>,
    shape: Vec<usize>,
    mut backward: impl FnMut(&[f32], &[usize], &[usize], &[usize]) + Send + 'static,
) -> Result<Tensor, Error> {
    let parents = Tensor::parents(&[left, right]);
    let left_shape = left.shape().to_vec();
    let right_shape = right.shape().to_vec();
    let out_shape = shape.clone();
    Ok(Tensor::record(
        values,
        shape,
        parents,
        Some(Box::new(move |grad| {
            backward(grad, &out_shape, &left_shape, &right_shape);
        })),
    ))
}

fn zip_broadcast(
    left: &[f32],
    left_shape: &[usize],
    right: &[f32],
    right_shape: &[usize],
    out_shape: &[usize],
    op: impl Fn(f32, f32) -> f32,
) -> Vec<f32> {
    let left_exp = expand(left, left_shape, out_shape);
    let right_exp = expand(right, right_shape, out_shape);
    left_exp
        .iter()
        .zip(&right_exp)
        .map(|(a, b)| op(*a, *b))
        .collect()
}

fn gelu(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + libm::erff(z))
}

fn gelu_prime(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let d_erf =
        std::f32::consts::FRAC_2_SQRT_PI * libm::expf(-z * z) * std::f32::consts::FRAC_1_SQRT_2;
    0.5 * (1.0 + libm::erff(z)) + 0.5 * x * d_erf
}

fn softmax_rows(values: &[f32], width: usize) -> Vec<f32> {
    let mut out = vec![0.0; values.len()];
    let rows = values.len() / width;
    for row in 0..rows {
        let start = row * width;
        let mut max = f32::NEG_INFINITY;
        for value in &values[start..start + width] {
            max = max.max(*value);
        }
        let mut sum = 0.0;
        for col in 0..width {
            let exp = libm::expf(values[start + col] - max);
            out[start + col] = exp;
            sum += exp;
        }
        for col in 0..width {
            out[start + col] /= sum;
        }
    }
    out
}

struct MatmulSpec {
    out_shape: Vec<usize>,
    batch: usize,
    rows: usize,
    contract: usize,
    cols: usize,
    right_batched: bool,
}

fn matmul_spec(left: &[usize], right: &[usize]) -> Result<MatmulSpec, Error> {
    if left.len() < 2 || right.len() < 2 {
        return Err(Error::new(format!(
            "matmul expects rank >= 2, found {left:?} and {right:?}"
        )));
    }
    let contract = left[left.len() - 1];
    let rows = left[left.len() - 2];
    if right.len() == 2 {
        if right[0] != contract {
            return Err(Error::new(format!(
                "matmul K mismatch: {left:?} @ {right:?}"
            )));
        }
        let cols = right[1];
        let batch = numel(&left[..left.len() - 2]);
        let mut out_shape = left[..left.len() - 2].to_vec();
        out_shape.push(rows);
        out_shape.push(cols);
        return Ok(MatmulSpec {
            out_shape,
            batch,
            rows,
            contract,
            cols,
            right_batched: false,
        });
    }
    if left.len() == 3 && right.len() == 3 && left[0] == right[0] && right[1] == contract {
        let batch = left[0];
        let cols = right[2];
        return Ok(MatmulSpec {
            out_shape: vec![batch, rows, cols],
            batch,
            rows,
            contract,
            cols,
            right_batched: true,
        });
    }
    Err(Error::new(format!(
        "matmul supports [..., k] @ [k, n] and [b, m, k] @ [b, k, n], found {left:?} @ {right:?}"
    )))
}

/// Batched `left @ right`, where `right` is shared when it is not batched.
fn gemm(
    left: &[f32],
    right: &[f32],
    batch: usize,
    rows: usize,
    contract: usize,
    cols: usize,
    right_batched: bool,
) -> Vec<f32> {
    let mut out = vec![0.0; batch * rows * cols];
    if right_batched || batch == 1 {
        for bat in 0..batch {
            let b0 = if right_batched {
                bat * contract * cols
            } else {
                0
            };
            kernels::gemm_nn(
                &left[bat * rows * contract..(bat + 1) * rows * contract],
                &right[b0..b0 + contract * cols],
                &mut out[bat * rows * cols..(bat + 1) * rows * cols],
                rows,
                contract,
                cols,
            );
        }
    } else {
        // A shared weight: the leading dims are just more rows.
        kernels::gemm_nn(left, right, &mut out, batch * rows, contract, cols);
    }
    out
}

/// `grad @ right^T`, per batch.
fn gemm_left_grad(
    grad: &[f32],
    right: &[f32],
    batch: usize,
    rows: usize,
    contract: usize,
    cols: usize,
    right_batched: bool,
) -> Vec<f32> {
    let mut out = vec![0.0; batch * rows * contract];
    if !right_batched {
        let right_t = kernels::transpose(right, contract, cols);
        kernels::gemm_nn(grad, &right_t, &mut out, batch * rows, cols, contract);
        return out;
    }
    for bat in 0..batch {
        let b0 = bat * contract * cols;
        let right_t = kernels::transpose(&right[b0..b0 + contract * cols], contract, cols);
        kernels::gemm_nn(
            &grad[bat * rows * cols..(bat + 1) * rows * cols],
            &right_t,
            &mut out[bat * rows * contract..(bat + 1) * rows * contract],
            rows,
            cols,
            contract,
        );
    }
    out
}

/// `left^T @ grad`, summed over the batch when `right` is shared.
fn gemm_right_grad(
    left: &[f32],
    grad: &[f32],
    batch: usize,
    rows: usize,
    contract: usize,
    cols: usize,
    right_batched: bool,
) -> Vec<f32> {
    let right_batch = if right_batched { batch } else { 1 };
    let mut out = vec![0.0; right_batch * contract * cols];
    let mut part = vec![0.0; contract * cols];
    for bat in 0..batch {
        let b0 = if right_batched {
            bat * contract * cols
        } else {
            0
        };
        let left_t = kernels::transpose(
            &left[bat * rows * contract..(bat + 1) * rows * contract],
            rows,
            contract,
        );
        kernels::gemm_nn(
            &left_t,
            &grad[bat * rows * cols..(bat + 1) * rows * cols],
            &mut part,
            contract,
            rows,
            cols,
        );
        for (slot, value) in out[b0..b0 + contract * cols].iter_mut().zip(&part) {
            *slot += *value;
        }
    }
    out
}

fn transpose_last(values: &[f32], shape: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let rank = shape.len();
    let rows = shape[rank - 2];
    let cols = shape[rank - 1];
    let batch = numel(&shape[..rank - 2]);
    let mut out = Vec::with_capacity(values.len());
    for bat in 0..batch {
        let block = &values[bat * rows * cols..(bat + 1) * rows * cols];
        out.extend_from_slice(&kernels::transpose(block, rows, cols));
    }
    let mut new_shape = shape.to_vec();
    new_shape[rank - 2] = cols;
    new_shape[rank - 1] = rows;
    (out, new_shape)
}

#[allow(clippy::needless_range_loop)]
fn layer_norm_forward(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    width: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let rows = input.len() / width;
    let mut output = vec![0.0; input.len()];
    let mut xhat = vec![0.0; input.len()];
    let mut rstd = vec![0.0; rows];
    for row in 0..rows {
        let start = row * width;
        let mut mean = 0.0;
        for value in &input[start..start + width] {
            mean += *value;
        }
        mean /= width as f32;
        let mut var = 0.0;
        for value in &input[start..start + width] {
            let delta = value - mean;
            var += delta * delta;
        }
        var /= width as f32;
        let inv = 1.0 / (var + eps).sqrt();
        rstd[row] = inv;
        for col in 0..width {
            let hat = (input[start + col] - mean) * inv;
            xhat[start + col] = hat;
            output[start + col] = hat * gamma[col] + beta[col];
        }
    }
    (output, xhat, rstd)
}

#[allow(clippy::needless_range_loop)]
fn cross_entropy_forward(
    logits: &[f32],
    targets: &[usize],
    batch: usize,
    classes: usize,
) -> (f32, Vec<f32>) {
    let mut loss = 0.0;
    let mut grad = vec![0.0; logits.len()];
    for row in 0..batch {
        let start = row * classes;
        let mut max = f32::NEG_INFINITY;
        for value in &logits[start..start + classes] {
            max = max.max(*value);
        }
        let mut sum = 0.0;
        for col in 0..classes {
            sum += libm::expf(logits[start + col] - max);
        }
        let target = targets[row];
        loss -= logits[start + target] - max - libm::logf(sum);
        for col in 0..classes {
            grad[start + col] = libm::expf(logits[start + col] - max) / sum;
        }
        grad[start + target] -= 1.0;
    }
    let scale = batch as f32;
    loss /= scale;
    for value in &mut grad {
        *value /= scale;
    }
    (loss, grad)
}

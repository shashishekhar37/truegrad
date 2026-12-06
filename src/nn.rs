use crate::tensor::Tensor;
use crate::Error;

/// Affine map `x @ weight.T + bias`, with `weight` stored as `[out, in]`
/// the way `torch.nn.Linear` stores it.
#[derive(Clone)]
pub struct Linear {
    /// `[out, in]`, as `torch.nn.Linear` stores it.
    pub weight: Tensor,
    /// `[out]`.
    pub bias: Tensor,
}

impl Linear {
    /// Normal weights scaled by `1/sqrt(in_features)`, bias zero. `seed` fixes the draw.
    pub fn new(in_features: usize, out_features: usize, seed: u64) -> Self {
        let scale = 1.0 / (in_features as f32).sqrt();
        let raw = Tensor::randn(&[out_features, in_features], seed);
        let weight = Tensor::from_vec(
            raw.to_vec().into_iter().map(|v| v * scale).collect(),
            &[out_features, in_features],
        )
        .expect("scaled weight length matches")
        .requires_grad();
        let bias = Tensor::zeros(&[out_features]).requires_grad();
        Self { weight, bias }
    }

    /// `input @ weight.T + bias`. `input` is `[..., in]`; the result is `[..., out]`.
    pub fn forward(&self, input: &Tensor) -> Result<Tensor, Error> {
        input.matmul_t(&self.weight)?.add(&self.bias)
    }

    /// The weight and the bias, sharing storage with this layer.
    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    /// Builds a layer from stored weights. `weight` is `[out, in]` and `bias` is `[out]`.
    pub fn from_weights(weight: Tensor, bias: Tensor) -> Result<Self, Error> {
        if weight.shape().len() != 2 {
            return Err(Error::new(format!(
                "linear weight must have shape [out, in], found {:?}",
                weight.shape()
            )));
        }
        let out = weight.shape()[0];
        if bias.shape() != [out] {
            return Err(Error::new(format!(
                "linear bias must have shape [{out}], found {:?}",
                bias.shape()
            )));
        }
        if out == 0 || weight.shape()[1] == 0 {
            return Err(Error::new("linear features must be greater than zero"));
        }
        Ok(Self { weight, bias })
    }
}

/// Row lookup. `weight` is `[table, dim]`.
#[derive(Clone)]
pub struct Embedding {
    /// `[table, dim]`.
    pub weight: Tensor,
}

impl Embedding {
    /// Normal rows scaled by `1/sqrt(dim)`. `seed` fixes the draw.
    pub fn new(table: usize, dim: usize, seed: u64) -> Self {
        let scale = 1.0 / (dim as f32).sqrt();
        let raw = Tensor::randn(&[table, dim], seed);
        let weight = Tensor::from_vec(
            raw.to_vec().into_iter().map(|v| v * scale).collect(),
            &[table, dim],
        )
        .expect("scaled embedding length matches")
        .requires_grad();
        Self { weight }
    }

    /// Rows for whole-number `ids`. The result has `ids`'s shape plus `[dim]`.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor, Error> {
        Tensor::embedding(&self.weight, ids)
    }

    /// The table, sharing storage with this layer.
    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    /// Builds a table from a stored `[table, dim]` weight.
    pub fn from_weights(weight: Tensor) -> Result<Self, Error> {
        if weight.shape().len() != 2 || weight.shape()[0] == 0 || weight.shape()[1] == 0 {
            return Err(Error::new(format!(
                "embedding weight must have shape [table, dim], found {:?}",
                weight.shape()
            )));
        }
        Ok(Self { weight })
    }
}

/// AdamW with the PyTorch defaults: betas `(0.9, 0.999)`, epsilon `1e-8`,
/// weight decay `0.01`.
pub struct AdamW {
    params: Vec<Tensor>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: i32,
    moments: Vec<(Vec<f32>, Vec<f32>)>,
}

impl AdamW {
    /// Optimizes `params` with learning rate `lr`. Each one must be a leaf from
    /// [`Tensor::requires_grad`].
    pub fn new(params: impl IntoIterator<Item = Tensor>, lr: f32) -> Self {
        let params: Vec<Tensor> = params.into_iter().collect();
        let moments = params
            .iter()
            .map(|param| (vec![0.0; param.numel()], vec![0.0; param.numel()]))
            .collect();
        Self {
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 0,
            moments,
        }
    }

    /// Decoupled weight decay. The default is `0.01`, as in `torch.optim.AdamW`.
    pub fn weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// One PyTorch AdamW update, then clears each parameter gradient.
    ///
    /// A non-finite weight, gradient, or update is refused before any weight
    /// is written, so a bad batch cannot leave a half-applied step.
    pub fn step(&mut self) -> Result<(), Error> {
        let next_step = self.step + 1;
        let bias1 = 1.0 - powi(self.beta1, next_step);
        let bias2 = 1.0 - powi(self.beta2, next_step);
        let step_size = self.lr / bias1;
        let bias2_sqrt = bias2.sqrt();
        let mut planned = Vec::with_capacity(self.params.len());
        for (index, param) in self.params.iter().enumerate() {
            let grad = raw_grad(param)?;
            let values = param.to_vec();
            if grad.len() != values.len() {
                return Err(Error::new(
                    "AdamW refused a gradient whose length does not match the weight",
                ));
            }
            if grad.iter().any(|value| !value.is_finite())
                || values.iter().any(|value| !value.is_finite())
            {
                return Err(Error::new(
                    "AdamW refused a non-finite weight or gradient and left the weights unchanged",
                ));
            }
            let (moment, second) = &self.moments[index];
            let mut next_moment = moment.clone();
            let mut next_second = second.clone();
            let mut next = values;
            if self.weight_decay != 0.0 {
                let keep = 1.0 - self.lr * self.weight_decay;
                for value in &mut next {
                    *value *= keep;
                }
            }
            for i in 0..next.len() {
                next_moment[i] = next_moment[i] * self.beta1 + grad[i] * (1.0 - self.beta1);
                next_second[i] =
                    next_second[i] * self.beta2 + grad[i] * grad[i] * (1.0 - self.beta2);
                let denom = next_second[i].sqrt() / bias2_sqrt + self.eps;
                next[i] -= step_size * next_moment[i] / denom;
            }
            if next.iter().any(|value| !value.is_finite()) {
                return Err(Error::new(
                    "AdamW refused a non-finite update and left the weights unchanged",
                ));
            }
            planned.push((next, next_moment, next_second));
        }
        for (index, (values, moment, second)) in planned.into_iter().enumerate() {
            self.params[index].replace_values(values);
            self.moments[index] = (moment, second);
            self.params[index].zero_grad();
        }
        self.step = next_step;
        Ok(())
    }
}

fn raw_grad(param: &Tensor) -> Result<Vec<f32>, Error> {
    let history = param
        .history()
        .ok_or_else(|| Error::new("AdamW expected a parameter created with requires_grad()"))?;
    history.grad().ok_or_else(|| {
        Error::new("gradient is empty; call backward() on a loss that uses this parameter")
    })
}

#[cfg(test)]
mod tests {
    use super::AdamW;
    use crate::Tensor;

    #[test]
    fn non_finite_gradient_does_not_change_weights() {
        let weight = Tensor::from_vec(vec![0.25, -0.5], &[2])
            .unwrap()
            .requires_grad();
        weight.history().unwrap().acc(&[f32::NAN, 0.1]);
        let before = weight.to_vec();
        let mut opt = AdamW::new([weight.clone()], 0.1);
        let err = opt.step().unwrap_err();
        assert!(err.to_string().contains("non-finite"), "{err}");
        assert_eq!(weight.to_vec(), before);
    }
}

/// `base^exp` by binary exponentiation, the algorithm of compiler-rt's
/// `__powisf2`, written out so the result cannot depend on the target.
fn powi(mut base: f32, exp: i32) -> f32 {
    let negative = exp < 0;
    let mut bits = exp.unsigned_abs();
    let mut result = 1.0f32;
    loop {
        if bits & 1 == 1 {
            result *= base;
        }
        bits >>= 1;
        if bits == 0 {
            break;
        }
        base *= base;
    }
    if negative {
        1.0 / result
    } else {
        result
    }
}

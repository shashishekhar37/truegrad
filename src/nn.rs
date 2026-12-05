use crate::tensor::Tensor;
use crate::Error;

/// Affine map `x @ weight.T + bias`, with `weight` stored as `[out, in]`
/// the way `torch.nn.Linear` stores it.
#[derive(Clone)]
pub struct Linear {
    pub weight: Tensor,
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

    pub fn forward(&self, input: &Tensor) -> Result<Tensor, Error> {
        input.matmul(&self.weight.transpose()?)?.add(&self.bias)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}

/// Row lookup. `weight` is `[table, dim]`.
#[derive(Clone)]
pub struct Embedding {
    pub weight: Tensor,
}

impl Embedding {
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

    pub fn forward(&self, ids: &Tensor) -> Result<Tensor, Error> {
        Tensor::embedding(&self.weight, ids)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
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

    pub fn weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// One PyTorch AdamW update, then clears each parameter gradient.
    pub fn step(&mut self) -> Result<(), Error> {
        self.step += 1;
        let bias1 = 1.0 - self.beta1.powi(self.step);
        let bias2 = 1.0 - self.beta2.powi(self.step);
        let step_size = self.lr / bias1;
        let bias2_sqrt = bias2.sqrt();
        for (index, param) in self.params.iter().enumerate() {
            let grad = param.grad()?.to_vec();
            let (moment, second) = &mut self.moments[index];
            let mut values = param.to_vec();
            if self.weight_decay != 0.0 {
                let keep = 1.0 - self.lr * self.weight_decay;
                for value in &mut values {
                    *value *= keep;
                }
            }
            for i in 0..values.len() {
                moment[i] = moment[i] * self.beta1 + grad[i] * (1.0 - self.beta1);
                second[i] = second[i] * self.beta2 + grad[i] * grad[i] * (1.0 - self.beta2);
                let denom = second[i].sqrt() / bias2_sqrt + self.eps;
                values[i] -= step_size * moment[i] / denom;
            }
            param.replace_values(values);
            param.zero_grad();
        }
        Ok(())
    }
}

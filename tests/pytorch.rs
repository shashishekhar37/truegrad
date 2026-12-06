//! Every op against PyTorch 2.15, forward value and gradient.
//!
//! `tests/fixtures/pytorch.txt` holds the inputs and PyTorch's outputs. It is
//! written by `scripts/pytorch_fixtures.py`; CI reruns that script with
//! `--check`, so the numbers below cannot drift from what PyTorch prints.

use std::collections::HashMap;

use truegrad::{AdamW, Linear, Tensor};

/// Largest absolute difference allowed from PyTorch.
const TOLERANCE: f32 = 2e-5;

struct Fixture {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Fixture {
    fn load() -> Self {
        let mut tensors = HashMap::new();
        for line in include_str!("fixtures/pytorch.txt").lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut parts = line.split(' ');
            let name = parts.next().expect("name").to_string();
            let shape = match parts.next().expect("shape") {
                "scalar" => Vec::new(),
                dims => dims.split('x').map(|dim| dim.parse().unwrap()).collect(),
            };
            let values: Vec<f32> = parts.map(|value| value.parse().unwrap()).collect();
            tensors.insert(name, (shape, values));
        }
        Self { tensors }
    }

    fn entry(&self, name: &str) -> &(Vec<usize>, Vec<f32>) {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("fixture has no tensor {name}"))
    }

    fn input(&self, name: &str) -> Tensor {
        let (shape, values) = self.entry(name);
        Tensor::from_vec(values.clone(), shape).unwrap()
    }

    fn leaf(&self, name: &str) -> Tensor {
        self.input(name).requires_grad()
    }

    /// Checks shape and values of `got` against the PyTorch tensor `name`.
    fn expect(&self, name: &str, got: &Tensor) {
        let (shape, want) = self.entry(name);
        assert_eq!(got.shape(), shape.as_slice(), "{name}: shape");
        for (index, (got, want)) in got.to_vec().iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() <= TOLERANCE,
                "{name}[{index}]: truegrad {got}, pytorch {want}"
            );
        }
    }

    fn expect_grad(&self, name: &str, leaf: &Tensor) {
        self.expect(&format!("{name}.grad"), &leaf.grad().unwrap());
    }
}

/// `sum(out * target)`, whose gradient with respect to `out` is `target`.
fn weighted_sum(out: &Tensor, target: &Tensor) -> Tensor {
    out.mul(target).unwrap().sum().unwrap()
}

#[test]
fn every_fixture_line_is_used() {
    let fx = Fixture::load();
    let cases = [
        "matmul_gelu",
        "layer_norm",
        "layer_norm_wide",
        "cross_entropy",
        "cross_entropy_wide",
        "mse",
        "embedding",
        "add_broadcast",
        "mul_broadcast",
        "relu",
        "gelu_range",
        "softmax",
        "matmul_edges",
        "matmul_batched",
        "matmul_shared",
        "transpose_reshape",
        "linear",
        "bpr",
        "adamw_one",
        "adamw_steps",
        "tower",
    ];
    for name in fx.tensors.keys() {
        let case = name.split('.').next().unwrap();
        assert!(cases.contains(&case), "fixture case {case} has no test");
    }
}

#[test]
fn matmul_gelu_mse() {
    let fx = Fixture::load();
    let x = fx.leaf("matmul_gelu.x");
    let w = fx.leaf("matmul_gelu.w");
    let y = x.matmul(&w).unwrap().gelu().unwrap();
    y.mse(&Tensor::zeros(y.shape()))
        .unwrap()
        .backward()
        .unwrap();
    fx.expect("matmul_gelu.y", &y);
    fx.expect_grad("matmul_gelu.x", &x);
    fx.expect_grad("matmul_gelu.w", &w);
}

#[test]
fn layer_norm() {
    let fx = Fixture::load();
    for case in ["layer_norm", "layer_norm_wide"] {
        let x = fx.leaf(&format!("{case}.x"));
        let gamma = fx.leaf(&format!("{case}.gamma"));
        let beta = fx.leaf(&format!("{case}.beta"));
        let y = x.layer_norm(&gamma, &beta).unwrap();
        let loss = if case == "layer_norm" {
            y.sum().unwrap()
        } else {
            weighted_sum(&y, &fx.input(&format!("{case}.target")))
        };
        loss.backward().unwrap();
        fx.expect(&format!("{case}.y"), &y);
        fx.expect_grad(&format!("{case}.x"), &x);
        fx.expect_grad(&format!("{case}.gamma"), &gamma);
        fx.expect_grad(&format!("{case}.beta"), &beta);
    }
}

#[test]
fn cross_entropy() {
    let fx = Fixture::load();
    for case in ["cross_entropy", "cross_entropy_wide"] {
        let logits = fx.leaf(&format!("{case}.logits"));
        let loss = logits
            .cross_entropy(&fx.input(&format!("{case}.classes")))
            .unwrap();
        loss.backward().unwrap();
        fx.expect(&format!("{case}.loss"), &loss);
        fx.expect_grad(&format!("{case}.logits"), &logits);
    }
}

#[test]
fn mse() {
    let fx = Fixture::load();
    let pred = fx.leaf("mse.pred");
    let loss = pred.mse(&fx.input("mse.goal")).unwrap();
    loss.backward().unwrap();
    fx.expect("mse.loss", &loss);
    fx.expect_grad("mse.pred", &pred);
}

#[test]
fn embedding_accumulates_repeated_ids() {
    let fx = Fixture::load();
    let table = fx.leaf("embedding.table");
    let out = Tensor::embedding(&table, &fx.input("embedding.ids")).unwrap();
    out.mul(&out).unwrap().sum().unwrap().backward().unwrap();
    fx.expect("embedding.out", &out);
    fx.expect_grad("embedding.table", &table);
}

#[test]
fn broadcast_add_and_mul() {
    let fx = Fixture::load();
    let left = fx.leaf("add_broadcast.left");
    let right = fx.leaf("add_broadcast.right");
    let out = left.add(&right).unwrap();
    out.sum().unwrap().backward().unwrap();
    fx.expect("add_broadcast.out", &out);
    fx.expect_grad("add_broadcast.left", &left);
    fx.expect_grad("add_broadcast.right", &right);

    let a = fx.leaf("mul_broadcast.a");
    let b = fx.leaf("mul_broadcast.b");
    let out = a.mul(&b).unwrap();
    weighted_sum(&out, &fx.input("mul_broadcast.target"))
        .backward()
        .unwrap();
    fx.expect("mul_broadcast.out", &out);
    fx.expect_grad("mul_broadcast.a", &a);
    fx.expect_grad("mul_broadcast.b", &b);
}

#[test]
fn activations() {
    let fx = Fixture::load();
    let x = fx.leaf("relu.x");
    let out = x.relu().unwrap();
    weighted_sum(&out, &fx.input("relu.target"))
        .backward()
        .unwrap();
    fx.expect("relu.out", &out);
    fx.expect_grad("relu.x", &x);

    let x = fx.leaf("gelu_range.x");
    let out = x.gelu().unwrap();
    out.sum().unwrap().backward().unwrap();
    fx.expect("gelu_range.out", &out);
    fx.expect_grad("gelu_range.x", &x);

    let x = fx.leaf("softmax.x");
    let out = x.softmax().unwrap();
    weighted_sum(&out, &fx.input("softmax.target"))
        .backward()
        .unwrap();
    fx.expect("softmax.out", &out);
    fx.expect_grad("softmax.x", &x);
}

#[test]
fn matmul_shapes() {
    let fx = Fixture::load();
    for case in ["matmul_edges", "matmul_batched", "matmul_shared"] {
        let a = fx.leaf(&format!("{case}.a"));
        let b = fx.leaf(&format!("{case}.b"));
        let out = a.matmul(&b).unwrap();
        weighted_sum(&out, &fx.input(&format!("{case}.target")))
            .backward()
            .unwrap();
        fx.expect(&format!("{case}.out"), &out);
        fx.expect_grad(&format!("{case}.a"), &a);
        fx.expect_grad(&format!("{case}.b"), &b);
    }
}

#[test]
fn transpose_then_reshape() {
    let fx = Fixture::load();
    let x = fx.leaf("transpose_reshape.x");
    let out = x.transpose().unwrap().reshape(&[8, 3]).unwrap();
    weighted_sum(&out, &fx.input("transpose_reshape.target"))
        .backward()
        .unwrap();
    fx.expect("transpose_reshape.out", &out);
    fx.expect_grad("transpose_reshape.x", &x);
}

#[test]
fn linear_matches_nn_linear() {
    let fx = Fixture::load();
    let x = fx.leaf("linear.x");
    let layer = Linear::from_weights(fx.leaf("linear.weight"), fx.leaf("linear.bias")).unwrap();
    let out = layer.forward(&x).unwrap();
    weighted_sum(&out, &fx.input("linear.target"))
        .backward()
        .unwrap();
    fx.expect("linear.out", &out);
    fx.expect_grad("linear.x", &x);
    fx.expect_grad("linear.weight", &layer.weight);
    fx.expect_grad("linear.bias", &layer.bias);
}

#[test]
fn bpr() {
    let fx = Fixture::load();
    let positive = fx.leaf("bpr.positive");
    let negative = fx.leaf("bpr.negative");
    let loss = positive.bpr(&negative).unwrap();
    loss.backward().unwrap();
    fx.expect("bpr.loss", &loss);
    fx.expect_grad("bpr.positive", &positive);
    fx.expect_grad("bpr.negative", &negative);
}

#[test]
fn adamw_matches_torch_optim() {
    let fx = Fixture::load();
    let param = fx.leaf("adamw_one.param");
    let mut optimizer = AdamW::new([param.clone()], 0.1);
    param
        .mul(&param)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    optimizer.step().unwrap();
    fx.expect("adamw_one.after", &param);

    let param = fx.leaf("adamw_steps.param");
    let coef = fx.input("adamw_steps.coef");
    let mut optimizer = AdamW::new([param.clone()], 0.01).weight_decay(0.05);
    for _ in 0..4 {
        let loss = param
            .mul(&param)
            .unwrap()
            .mul(&coef)
            .unwrap()
            .add(&param)
            .unwrap()
            .sum()
            .unwrap();
        loss.backward().unwrap();
        optimizer.step().unwrap();
    }
    fx.expect("adamw_steps.after", &param);
}

#[test]
fn ranker_tower() {
    let fx = Fixture::load();
    let first = Linear::from_weights(fx.input("tower.w0"), fx.input("tower.b0")).unwrap();
    let second = Linear::from_weights(fx.input("tower.w1"), fx.input("tower.b1")).unwrap();
    let user = second
        .forward(
            &first
                .forward(&fx.input("tower.users"))
                .unwrap()
                .gelu()
                .unwrap(),
        )
        .unwrap();
    let scores = user
        .matmul(&fx.input("tower.items").transpose().unwrap())
        .unwrap();
    fx.expect("tower.scores", &scores);
}

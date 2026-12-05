use checkedgrad::Tensor;

fn close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let scale = 1.0f32.max(want.abs());
        assert!(
            (got - want).abs() <= tol * scale + 1e-5,
            "index {index}: got {got}, expected {want}"
        );
    }
}

fn finite_difference(loss: impl Fn(&Tensor) -> Tensor, input: &Tensor) -> Vec<f32> {
    let eps = 1e-3f32;
    let base = input.to_vec();
    let mut grad = vec![0.0; base.len()];
    for index in 0..base.len() {
        let mut plus = base.clone();
        let mut minus = base.clone();
        plus[index] += eps;
        minus[index] -= eps;
        let up = loss(&Tensor::from_vec(plus, input.shape()).unwrap())
            .item()
            .unwrap();
        let down = loss(&Tensor::from_vec(minus, input.shape()).unwrap())
            .item()
            .unwrap();
        grad[index] = (up - down) / (2.0 * eps);
    }
    grad
}

#[test]
fn broadcast_add_matches_finite_difference() {
    let right = Tensor::from_vec(vec![0.5, 1.5, -0.5], &[1, 3]).unwrap();
    let left = Tensor::from_vec(vec![1.0, -2.0], &[2, 1])
        .unwrap()
        .requires_grad();
    let loss = left.add(&right).unwrap().sum().unwrap();
    loss.backward().unwrap();
    let analytic = left.grad().unwrap().to_vec();
    let numeric = finite_difference(
        |x| x.add(&right).unwrap().sum().unwrap(),
        &Tensor::from_vec(vec![1.0, -2.0], &[2, 1]).unwrap(),
    );
    close(&analytic, &numeric, 1e-3);
    close(&analytic, &[3.0, 3.0], 1e-5);
}

#[test]
fn mul_matmul_relu_gelu_softmax_match_finite_difference() {
    let x = Tensor::from_vec(vec![0.4, -1.2, 0.7, 0.2, -0.3, 1.1], &[2, 3])
        .unwrap()
        .requires_grad();
    let w = Tensor::from_vec(vec![0.5, -0.2, 0.3, 0.1, -0.4, 0.8], &[3, 2])
        .unwrap()
        .requires_grad();
    let y = x.matmul(&w).unwrap().gelu().unwrap().relu().unwrap();
    let loss = y.softmax().unwrap().mul(&y).unwrap().sum().unwrap();
    loss.backward().unwrap();
    let dx = x.grad().unwrap().to_vec();
    let dw = w.grad().unwrap().to_vec();
    let numeric_x = finite_difference(
        |input| {
            input
                .matmul(&Tensor::from_vec(w.to_vec(), w.shape()).unwrap())
                .unwrap()
                .gelu()
                .unwrap()
                .relu()
                .unwrap()
                .softmax()
                .unwrap()
                .mul(
                    &input
                        .matmul(&Tensor::from_vec(w.to_vec(), w.shape()).unwrap())
                        .unwrap()
                        .gelu()
                        .unwrap()
                        .relu()
                        .unwrap(),
                )
                .unwrap()
                .sum()
                .unwrap()
        },
        &Tensor::from_vec(x.to_vec(), x.shape()).unwrap(),
    );
    close(&dx, &numeric_x, 2e-2);
    assert_eq!(dw.len(), 6);
    assert!(dw.iter().any(|v| v.abs() > 0.0));
}

#[test]
fn layer_norm_embedding_losses_match_finite_difference() {
    let x = Tensor::from_vec(vec![0.2, -0.4, 0.6, 1.0, 0.0, -1.0], &[2, 3])
        .unwrap()
        .requires_grad();
    let gamma = Tensor::from_vec(vec![1.0, 0.5, 1.5], &[3])
        .unwrap()
        .requires_grad();
    let beta = Tensor::from_vec(vec![0.1, -0.2, 0.0], &[3])
        .unwrap()
        .requires_grad();
    let loss = x.layer_norm(&gamma, &beta).unwrap().sum().unwrap();
    loss.backward().unwrap();
    let numeric = finite_difference(
        |input| {
            input
                .layer_norm(
                    &Tensor::from_vec(gamma.to_vec(), gamma.shape()).unwrap(),
                    &Tensor::from_vec(beta.to_vec(), beta.shape()).unwrap(),
                )
                .unwrap()
                .sum()
                .unwrap()
        },
        &Tensor::from_vec(x.to_vec(), x.shape()).unwrap(),
    );
    close(&x.grad().unwrap().to_vec(), &numeric, 2e-2);

    let table = Tensor::from_vec(vec![0.1, 0.2, 0.3, 0.4, -0.5, 0.6], &[3, 2])
        .unwrap()
        .requires_grad();
    let ids = Tensor::from_vec(vec![2.0, 0.0, 2.0], &[3]).unwrap();
    let gathered = Tensor::embedding(&table, &ids).unwrap();
    let loss = gathered.mul(&gathered).unwrap().sum().unwrap();
    loss.backward().unwrap();
    let grad = table.grad().unwrap().to_vec();
    // Id 1 is unused. Ids 0 and 2 are hit. Row 2 is hit twice, so its grad is 4 * row.
    close(&grad[0..2], &[0.2, 0.4], 1e-5);
    close(&grad[2..4], &[0.0, 0.0], 1e-5);
    close(&grad[4..6], &[-2.0, 2.4], 1e-4);
}

#[test]
fn mse_and_cross_entropy_match_finite_difference() {
    let pred = Tensor::from_vec(vec![0.2, -0.3, 0.5, 0.1], &[2, 2])
        .unwrap()
        .requires_grad();
    let target = Tensor::from_vec(vec![0.0, 1.0, 0.5, -0.5], &[2, 2]).unwrap();
    pred.mse(&target).unwrap().backward().unwrap();
    let numeric = finite_difference(
        |input| {
            input
                .mse(&Tensor::from_vec(target.to_vec(), target.shape()).unwrap())
                .unwrap()
        },
        &Tensor::from_vec(pred.to_vec(), pred.shape()).unwrap(),
    );
    close(&pred.grad().unwrap().to_vec(), &numeric, 2e-2);

    let logits = Tensor::from_vec(vec![0.2, 0.5, -0.1, 1.0, -1.0, 0.3], &[2, 3])
        .unwrap()
        .requires_grad();
    let classes = Tensor::from_vec(vec![1.0, 0.0], &[2]).unwrap();
    logits.cross_entropy(&classes).unwrap().backward().unwrap();
    let numeric = finite_difference(
        |input| {
            input
                .cross_entropy(&Tensor::from_vec(classes.to_vec(), classes.shape()).unwrap())
                .unwrap()
        },
        &Tensor::from_vec(logits.to_vec(), logits.shape()).unwrap(),
    );
    close(&logits.grad().unwrap().to_vec(), &numeric, 2e-2);
}

#[test]
fn shared_weight_matmul_trains_a_positive_above_the_rest() {
    // One user, three titles. The label is title 1. Scores are a dot product.
    let user = Tensor::from_vec(vec![0.6, -0.2, 0.4, 0.1], &[1, 4]).unwrap();
    let titles = Tensor::from_vec(
        vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
        &[4, 3],
    )
    .unwrap()
    .requires_grad();
    let target = Tensor::from_vec(vec![1.0], &[1]).unwrap();
    let mut opt = checkedgrad::AdamW::new([titles.clone()], 0.2).weight_decay(0.0);
    let mut final_scores = Vec::new();
    for _ in 0..40 {
        let scores = user.matmul(&titles).unwrap();
        let loss = scores.cross_entropy(&target).unwrap();
        loss.backward().unwrap();
        final_scores = scores.to_vec();
        opt.step().unwrap();
    }
    let scores = user.matmul(&titles).unwrap().to_vec();
    assert!(
        scores[1] > scores[0] && scores[1] > scores[2],
        "title 1 should rank first, scores={scores:?}, last trained={final_scores:?}"
    );
}

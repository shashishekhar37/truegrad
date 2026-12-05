#![allow(clippy::excessive_precision)]

use checkedgrad::{AdamW, Tensor};

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "length");
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= 2e-5,
            "index {index}: got {got}, pytorch {want}"
        );
    }
}

/// Numbers below were produced by PyTorch 2.15 (`F.gelu`, `F.layer_norm`,
/// `F.cross_entropy`, `F.mse_loss`, `F.embedding`, `AdamW`).
#[test]
fn forward_and_backward_match_pytorch_2_15() {
    let x = Tensor::from_vec(vec![0.2, -0.4, 0.6, 1.0, 0.0, -1.0], &[2, 3])
        .unwrap()
        .requires_grad();
    let w = Tensor::from_vec(vec![0.5, -0.2, 0.3, 0.1, -0.4, 0.8], &[3, 2])
        .unwrap()
        .requires_grad();
    let y = x.matmul(&w).unwrap().gelu().unwrap();
    let zeros = Tensor::zeros(y.shape());
    y.mse(&zeros).unwrap().backward().unwrap();
    close(
        &y.to_vec(),
        &[-0.1033323, 0.26216871, 0.73434591, -0.15865526],
    );
    close(
        &x.grad().unwrap().to_vec(),
        &[
            -0.02872147,
            0.00591669,
            0.09032138,
            0.19243838,
            0.11691705,
            -0.1497208,
        ],
    );
    close(
        &w.grad().unwrap().to_vec(),
        &[
            0.38444987,
            0.02765428,
            0.00614113,
            -0.04209013,
            -0.39673212,
            0.05652598,
        ],
    );

    let x = Tensor::from_vec(vec![0.2, -0.4, 0.6, 1.0, 0.0, -1.0], &[2, 3])
        .unwrap()
        .requires_grad();
    let gamma = Tensor::from_vec(vec![1.0, 0.5, 1.5], &[3])
        .unwrap()
        .requires_grad();
    let beta = Tensor::from_vec(vec![0.1, -0.2, 0.0], &[3]).unwrap();
    let y = x.layer_norm(&gamma, &beta).unwrap();
    y.sum().unwrap().backward().unwrap();
    close(
        &y.to_vec(),
        &[
            0.2622166,
            -0.8488664,
            1.70327449,
            1.32473564,
            -0.2,
            -1.83710337,
        ],
    );
    close(
        &x.grad().unwrap().to_vec(),
        &[
            -0.16007257,
            0.06395674,
            0.09611583,
            0.30617929,
            -0.61236781,
            0.30618846,
        ],
    );
    close(
        &gamma.grad().unwrap().to_vec(),
        &[1.38695216, -1.29773283, -0.08921933],
    );

    let logits = Tensor::from_vec(vec![0.2, 0.5, -0.1, 1.0, -1.0, 0.3], &[2, 3])
        .unwrap()
        .requires_grad();
    let classes = Tensor::from_vec(vec![1.0, 0.0], &[2]).unwrap();
    let loss = logits.cross_entropy(&classes).unwrap();
    loss.backward().unwrap();
    assert!((loss.item().unwrap() - 0.65907389).abs() < 2e-5);
    close(
        &logits.grad().unwrap().to_vec(),
        &[
            0.16177684,
            -0.28162408,
            0.11984723,
            -0.19361255,
            0.04146504,
            0.15214752,
        ],
    );

    let pred = Tensor::from_vec(vec![0.2, -0.3, 0.5, 0.1], &[2, 2])
        .unwrap()
        .requires_grad();
    let goal = Tensor::from_vec(vec![0.0, 1.0, 0.5, -0.5], &[2, 2]).unwrap();
    let loss = pred.mse(&goal).unwrap();
    loss.backward().unwrap();
    assert!((loss.item().unwrap() - 0.52249992).abs() < 2e-5);
    close(&pred.grad().unwrap().to_vec(), &[0.1, -0.65, 0.0, 0.3]);

    let table = Tensor::from_vec(vec![0.1, 0.2, 0.3, 0.4, -0.5, 0.6], &[3, 2])
        .unwrap()
        .requires_grad();
    let ids = Tensor::from_vec(vec![2.0, 0.0, 2.0], &[3]).unwrap();
    let gathered = Tensor::embedding(&table, &ids).unwrap();
    gathered
        .mul(&gathered)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    close(
        &table.grad().unwrap().to_vec(),
        &[0.2, 0.4, 0.0, 0.0, -2.0, 2.4],
    );

    let left = Tensor::from_vec(vec![1.0, -2.0], &[2, 1])
        .unwrap()
        .requires_grad();
    let right = Tensor::from_vec(vec![0.5, 1.5, -0.5], &[1, 3]).unwrap();
    let sum = left.add(&right).unwrap();
    close(&sum.to_vec(), &[1.5, 2.5, 0.5, -1.5, -0.5, -2.5]);
    sum.sum().unwrap().backward().unwrap();
    close(&left.grad().unwrap().to_vec(), &[3.0, 3.0]);
}

#[test]
fn adamw_one_step_matches_pytorch() {
    let param = Tensor::from_vec(vec![0.5, -0.25], &[2])
        .unwrap()
        .requires_grad();
    let loss = param.mul(&param).unwrap().sum().unwrap();
    loss.backward().unwrap();
    let mut opt = AdamW::new([param.clone()], 0.1);
    opt.step().unwrap();
    close(&param.to_vec(), &[0.39950001, -0.14975002]);
}

//! A shelf ranker: one household vector, a few title embeddings, a score per title.
//!
//! The same `forward` that produces the loss is the function a recs service would call.
//! Run it with `cargo run --example ranker`.

use checkedgrad::{AdamW, Tensor};

fn scores(user: &Tensor, titles: &Tensor) -> checkedgrad::Result<Tensor> {
    // user is [1, dim], titles is [dim, n]. Each column is one title.
    user.matmul(titles)
}

fn main() -> checkedgrad::Result<()> {
    let user = Tensor::from_vec(vec![0.6, -0.2, 0.4, 0.1], &[1, 4])?;
    let titles = Tensor::from_vec(
        vec![
            0.20, 0.00, 0.05, 0.00, 0.10, 0.00, 0.00, 0.10, 0.00, -0.10, 0.15, 0.00,
        ],
        &[4, 3],
    )?
    .requires_grad();
    // Class 1 is the title this household actually played.
    let played = Tensor::from_vec(vec![1.0], &[1])?;
    let mut opt = AdamW::new([titles.clone()], 0.15).weight_decay(0.0);

    let before = scores(&user, &titles)?.to_vec();
    for _ in 0..30 {
        let loss = scores(&user, &titles)?.cross_entropy(&played)?;
        loss.backward()?;
        opt.step()?;
    }
    let after = scores(&user, &titles)?.to_vec();

    println!("scores before training: {before:?}");
    println!("scores after training:  {after:?}");
    let best = after
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index)
        .unwrap();
    println!("top title after training: {best}");
    if best != 1 {
        eprintln!("expected the played title (1) to rank first");
        std::process::exit(1);
    }
    Ok(())
}

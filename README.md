# checkedgrad

Eager f32 tensors in Rust. Mark a leaf with `requires_grad()`, build a small network, call `backward()` on a scalar loss, and step with AdamW. The forward value and the gradient of every shipped operation match PyTorch 2.15.

The point of the crate is a ranker you can train and serve from one function. A recommendation service loads the same weights the training loop just wrote and calls the same `forward`. There is no second copy of GELU, layer norm, or the feature order.

```rust
fn main() -> checkedgrad::Result<()> {
    let user = checkedgrad::Tensor::from_vec(vec![0.6, -0.2, 0.4, 0.1], &[1, 4])?;
    let titles = checkedgrad::Tensor::from_vec(
        vec![0.2, 0.0, 0.05, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, -0.1, 0.15, 0.0],
        &[4, 3],
    )?
    .requires_grad();
    let played = checkedgrad::Tensor::from_vec(vec![1.0], &[1])?;
    let scores = user.matmul(&titles)?;
    scores.cross_entropy(&played)?.backward()?;
    println!("{:?}", titles.grad()?.to_vec());
    Ok(())
}
```

`cargo run --example ranker` trains that shelf. Before training the scores are about `[0.11, 0.04, 0.03]`. After thirty steps the played title is the one with the highest score.

## Install

From a clone of this repository:

```bash
cargo test
cargo run --example ranker
```

Publishing to [crates.io](https://crates.io/) is one command after you log in with your own token. See [Publish](#publish-to-cratesio) below. This repository does not publish the crate for you.

```toml
[dependencies]
checkedgrad = "0.1"
```

Rust 1.83 or newer.

## What a caller gets

- One concrete `Tensor`. Weight and bias are ordinary values, and they join the same graph when you multiply them.
- A reverse-mode gradient for add, multiply, matrix multiply, sum, ReLU, GELU (the exact erf form), softmax, layer norm, embedding, mean squared error, and cross-entropy.
- AdamW with PyTorch's defaults: betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01`.
- A test that replays PyTorch 2.15 numbers, plus a finite-difference check that does not trust those files.

Class ids and embedding ids are whole numbers stored in f32, which is exact through 16,777,216. A streaming or pay-TV catalog fits in that range.

## Use cases

**A rail ranker.** A household opens the app. A retriever has already chosen about a hundred titles. This crate turns one user vector and those title embeddings into a hundred scores, and the app shows the top ten. Training calls `forward` with `backward`. The recs service calls `forward` and reads the values. Layer norm epsilon and the GELU formula are the PyTorch ones, so a score of 0.82 in the nightly job is a score of 0.82 on the request.

**A model that lives inside a Rust service.** The binary that answers the request is the binary that can fine-tune the same linear layer or embedding on a fresh batch. No Python process sits beside it, and the memory layout is the `Vec<f32>` you allocated.

**A check before a serving rewrite.** If a team already has a PyTorch ranker and a hand-written scorer in the service, they can run one batch through both this crate and PyTorch. The crate's tests treat a mismatch larger than `2e-5` as a failure. That is the gap that swaps two titles on a rail.

**A set-top or a phone build.** The scoring path is Rust and f32. A box that cannot start a Python interpreter can still dot a user vector with a shelf of title vectors.

## How this helps a production recommendation system

Take a home-screen or video-on-demand team at a company the size of Cox or Disney. The model in front of the subscriber is small: an embedding per title, a vector for the household, a short network. The catalog is thousands to a few tens of thousands of titles, not a web-scale id space.

The expensive production bug is two copies of that function. The notebook uses PyTorch's erf GELU. The service uses a tanh approximation. On one title the notebook says 0.82 and the service says 0.79. The next title goes the other way. The notebook ranks the first title higher. The app shows the second title first. Offline NDCG, computed with the notebook, goes up. The A/B test, computed with the service, stays flat.

`checkedgrad` is the copy both sides call.

1. Export a batch of household vectors, title ids, and the title that was played.
2. `Embedding` and `Linear` (or a single `matmul`) produce scores. `cross_entropy` is the loss. `AdamW::step` writes the new weights into the same tensors.
3. Compare one batch with PyTorch. The operations in this crate already do that in `tests/pytorch.rs`.
4. The service keeps those tensors and calls `forward` for each request. Scoring a hundred candidates is a handful of matrix multiplies, which fits a home-screen latency budget.

The retriever that produced the hundred titles can stay the system the company already runs. The multi-GPU job that trains a giant retrieval model on the full play log stays in PyTorch. This library is the last function in the chain: user vector and candidate vectors in, scores out, same numbers in training and in the request.

## Operations

| Method | PyTorch equivalent |
| --- | --- |
| `add`, `mul` | `torch.add`, `torch.mul`, with broadcasting |
| `matmul` | `torch.matmul` for `[..., k] @ [k, n]` and `[b, m, k] @ [b, k, n]` |
| `sum` | `torch.sum` over every element |
| `relu`, `gelu` | `torch.relu`, `nn.GELU` (exact erf) |
| `softmax` | `torch.softmax` on the last dimension |
| `layer_norm` | `F.layer_norm`, epsilon `1e-5`, affine weight and bias |
| `Tensor::embedding` | `F.embedding` |
| `mse` | `F.mse_loss`, mean reduction |
| `cross_entropy` | `F.cross_entropy`, mean over the batch |
| `AdamW` | `torch.optim.AdamW` |

`transpose` swaps the last two dimensions. `reshape` keeps the same values. `Linear` stores its weight as `[out, in]`, matching `nn.Linear`.

## Publish to crates.io

The crate name `checkedgrad` was free when this package was prepared. Confirm that before you publish, because crates.io names are permanent.

1. Create a crates.io account and an API token: <https://crates.io/settings/tokens>.
2. From this directory:

```bash
cargo login
cargo publish --dry-run
cargo publish
```

`cargo login` stores the token in your cargo credentials. Do not put the token in the repository or in a chat. `cargo publish` uploads version `0.1.0` under your account. A later change is a new version number; crates.io does not replace an uploaded version.

This package was checked with `cargo publish --dry-run` locally. Uploading still has to be you, because the token belongs to your crates.io user.

## Scope of 0.1

CPU, f32, one thread, and the operation list above. Matrix multiply is a plain kernel, which is the right size for a shelf of about a hundred titles and for the tests. A CUDA backend is a later crate, and it has to pass the same PyTorch comparisons before it ships.

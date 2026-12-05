# truegrad

Eager f32 tensors in Rust, plus a slate ranker that serves the file it trained.

A retriever has already chosen a shelf of titles. `Ranker::score` turns one household vector and those title ids into one score per title. Training calls that function, runs `backward`, and steps AdamW. `Ranker::save` writes a versioned checkpoint. The service calls `Ranker::load` and the same `score`. The loaded model does not build a gradient tape. GELU in the user tower is the exact erf form, and the forward value and the gradient of every shipped tensor operation match PyTorch 2.15.

```rust
fn main() -> truegrad::Result<()> {
    let ranker = truegrad::Ranker::new(4, 8, 4, 5, 1)?;
    let users = truegrad::Tensor::from_vec(vec![0.2, -0.1, 0.0, 0.4, 0.3, 0.1, -0.2, 0.5], &[2, 4])?;
    let candidates = truegrad::Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 1.0, 4.0], &[2, 3])?;
    let scores = ranker.score(&users, &candidates)?;
    ranker.save("ranker.tgr")?;
    let served = truegrad::Ranker::load("ranker.tgr")?;
    println!("{:?}", served.score(&users, &candidates)?.to_vec());
    assert_eq!(scores.to_vec(), served.score(&users, &candidates)?.to_vec());
    Ok(())
}
```

`cargo run --example ranker` is the training job: 48 titles, shelves of 8, 40 AdamW steps, then a reload. It prints held-out loss and hit@1, and it exits with an error if training does not lift the shelf or the loaded scores differ. Each training row is a household feature vector, the title ids on that shelf, and the column that was played. The played value is a column index, not a title id.

## Install

From a clone of this repository:

```bash
cargo test
cargo run --example ranker
```

Publishing to [crates.io](https://crates.io/) is one command after you log in with your own token. See [Publish](#publish-to-cratesio) below. This repository does not publish the crate for you.

```toml
[dependencies]
truegrad = "0.2"
```

Rust 1.83 or newer.

## What a caller gets

- `Ranker`: a user tower (`Linear`, exact-erf GELU, `Linear`) and a title embedding. The score is a dot product over the titles on the shelf.
- A `TGR1` checkpoint. `save` syncs a temporary file and renames it into place. `load` checks the magic, the sizes, every tensor name and shape, and refuses a truncated file, trailing bytes, or a non-finite weight.
- Inputs that fail closed. `Tensor::from_vec` refuses NaN and infinity. `AdamW::step` checks every gradient before it writes any weight, so one bad batch does not leave a half-updated model.
- One concrete `Tensor`, and a reverse-mode gradient for add, multiply, matrix multiply, sum, ReLU, GELU, softmax, layer norm, embedding, mean squared error, and cross-entropy.
- AdamW with PyTorch's defaults: betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01`.
- A test that replays PyTorch 2.15 numbers, plus a finite-difference check that does not trust those files.

Class ids and embedding ids are whole numbers stored in f32, which is exact through 16,777,216. A catalog of a million titles at 64 dimensions fits in one checkpoint. Larger than that is refused rather than allocated.

## Use cases

**A rail ranker.** A household opens the app. A retriever has already chosen about a hundred titles. `Ranker::score` turns one user vector and those title ids into a hundred scores, and the app shows the top ten. Training calls `score` with `backward`. The recs service loads `ranker.tgr` and calls `score`. The GELU formula is the PyTorch one, so a score of 0.82 in the nightly job is a score of 0.82 on the request.

**A model that lives inside a Rust service.** The binary that answers the request is the binary that can fine-tune the same linear layer or embedding on a fresh batch. No Python process sits beside it, and the memory layout is the `Vec<f32>` you allocated.

**A check before a serving rewrite.** If a team already has a PyTorch ranker and a hand-written scorer in the service, they can run one batch through both this crate and PyTorch. The crate's tests treat a mismatch larger than `2e-5` as a failure. That is the gap that swaps two titles on a rail.

**A set-top or a phone build.** The scoring path is Rust and f32. A box that cannot start a Python interpreter can still dot a user vector with a shelf of title vectors.

## How this helps a production recommendation system

Take a home-screen or video-on-demand team at a company the size of Cox or Disney. The model in front of the subscriber is small: an embedding per title, a vector for the household, a short network. The catalog is thousands to a few tens of thousands of titles, not a web-scale id space.

The expensive production bug is two copies of that function. The notebook uses PyTorch's erf GELU. The service uses a tanh approximation. On one title the notebook says 0.82 and the service says 0.79. The next title goes the other way. The notebook ranks the first title higher. The app shows the second title first. Offline NDCG, computed with the notebook, goes up. The A/B test, computed with the service, stays flat.

`truegrad` is the copy both sides call.

1. Export a batch of household vectors, the title ids on each shelf, and the column that was played.
2. `Ranker::loss` is cross-entropy over that shelf. `AdamW::step` writes the new weights, or refuses the step if a gradient is not finite.
3. `Ranker::save` writes `ranker.tgr`. The service starts by calling `Ranker::load`. Scoring a hundred candidates is one user tower and one batched dot product.
4. Compare one batch of the underlying ops with PyTorch. Those checks live in `tests/pytorch.rs`.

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

The crate name `truegrad` was free when this package was prepared. Confirm that before you publish, because crates.io names are permanent.

1. Create a crates.io account and an API token: <https://crates.io/settings/tokens>.
2. From this directory:

```bash
cargo login
cargo publish --dry-run
cargo publish
```

`cargo login` stores the token in your cargo credentials. Do not put the token in the repository or in a chat. `cargo publish` uploads version `0.2.0` under your account. A later change is a new version number; crates.io does not replace an uploaded version. `0.1.0` did not include the ranker or the checkpoint.

This package was checked with `cargo publish --dry-run` locally. Uploading still has to be you, because the token belongs to your crates.io user.

## Scope of 0.2

CPU, f32, one thread. The ranker is the last function in the chain: household features and a shelf of title ids in, scores out. The retriever that built the shelf, the feature store, and a multi-GPU retrieval model stay where they are.

Matrix multiply is a plain kernel, which is the right size for a shelf of about a hundred titles. One training step at a time is the contract. Load a fresh `Ranker` in the request process instead of training on the request thread. A CUDA backend is a later crate, and it has to pass the same PyTorch comparisons before it ships.

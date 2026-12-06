# truegrad

The expensive production bug is two copies of the scoring function.

A recommendation model is trained in one library and served by another. The copies disagree on a GELU, a dropout mask, or a feature mean, and the title the notebook ranked first is not the title the app shows. truegrad is one function and one file. Training calls `score`. The service calls `load` and the same `score`. `verify_serving_equivalence` requires the f32 scores to match. `validate_checkpoint` rejects a file that is truncated, the wrong shape, or whose bytes no longer match the stored hash.

The software addresses a longstanding engineering challenge in machine learning: a recommendation model has to behave the same way during training and in the production request. The framework verifies that equivalence and refuses a corrupted or incompatible checkpoint.

A retriever has already chosen the shelf. `Ranker::score` turns one household vector and those title ids into one score per title. GELU in the user tower is the exact erf form, and the forward value and the gradient of every shipped tensor operation match PyTorch 2.15.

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
truegrad = "0.4"
```

Rust 1.83 or newer.

## Ranking

`Ranker::builder` adds the pieces a shelf model actually uses.

- Hidden layers, exact-erf GELU between them, and dropout. `eval` skips dropout, so a request does not draw a new mask.
- `fit_feature_norm` stores a per-feature mean and inverse standard deviation in the checkpoint. A zero-variance column uses `1e-6`.
- `user_embedding` and `context_embedding`. `unknown_item_id` and `unknown_user_id` send any id outside the table to a reserved row instead of failing the request.
- `score_candidates` scores a slate that can differ per row. `score_shared` encodes one shelf once and dots it with the whole batch. `rank_top_k` returns the highest titles in that slate. `retrieve_and_rank` scores the real catalog and returns the top `k`, leaving the unknown row out.
- `bpr_loss` is the pairwise logistic loss. `loss` remains cross-entropy over a slate.
- `ndcg_at_k`, `mean_average_precision`, `mrr`, `precision_at_k`, and `recall_at_k`.

```bash
cargo run --example streaming
cargo run --example netflix
cargo run --example youtube
cargo run --example news
```

`streaming` is the request a service actually sees. A user arrives, a retriever has returned 500 title ids, and the ranker returns the top 20 plus the feature that moved the winning score. `netflix`, `youtube`, and `news` are synthetic catalogs. Each one demonstrates end-to-end training, evaluation, save/load validation, and inference. They do not report an accuracy number, because a synthetic shelf can be made to look as good as the generator allows.

## Why a title won

`explain` puts each user feature back to its stored mean, one at a time, and records how the score of one title moves. A positive contribution means the real feature raised that score. The tower is not linear, so the contributions do not add up to the score.

```rust
let why = ranker.explain(&users, &item_ids)?;
let contributions = ranker.feature_contributions(&users, &item_ids)?;
```

`item_ids` is `[batch]`, one title per row. Dropout is off for this call.

## Train the file you serve

```rust
let report = ranker.verify_serving_equivalence(&users, &candidates)?;
println!("{report}");
let card = Ranker::validate_checkpoint("ranker.tgr")?;
println!("{}", card.to_json());
```

`verify_serving_equivalence` scores in eval mode, writes the checkpoint, loads it, and requires the same f32 values. `model_hash` is the SHA-256 of the weight bytes. `validate_checkpoint` checks the magic, the sizes, every tensor name and shape, and that hash. A short file, trailing bytes, or a flipped weight is an error. `metadata` returns the card:

```json
{"format":2,"version":"0.4.0","embedding_dim":8,"features":8,"catalog":24,"hidden":[24,12],"dropout":0.1,"trained_steps":40,"trained_at":"2026-12-06T02:12:08Z","model_hash":"43c8a4f01241d183258e1bdc3fa2214606d71e5a4cd58a257811f79a6a91c9b3"}
```

`trained_at` is UTC. `0.2` files (`TGR1`) still load. New files are `TGR2`.

One fixed tower, checked against PyTorch 2.15, prints:

```text
PyTorch score = 0.006814
TrueGrad score = 0.006814
Difference = 0.000000
```

The same three-way line holds for the other two titles in that fixture (`0.000106` and `0.001751`).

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

`cargo login` stores the token in your cargo credentials. Do not put the token in the repository or in a chat. `cargo publish` uploads version `0.4.0` under your account. A later change is a new version number; crates.io does not replace an uploaded version. `0.3.0` is the ranker with metrics and `TGR2`. `0.4.0` adds `explain`, the streaming request example, and the comparison harness.

This package was checked with `cargo publish --dry-run` locally. Uploading still has to be you, because the token belongs to your crates.io user.

## Benchmark

`compare/run.sh` builds three release binaries, one library each, and times the same forward: width 64, erf GELU, one CPU thread, 10 warmup calls, 100 measured calls. The shelf scores 64 users against 100 titles. The request scores one user against 500 titles and keeps the top 20. Load is that library reading a checkpoint of the same weights. Peak resident memory is the process that contains only that library.

Measured on this Linux machine. Re-run the script on the machine you want to quote. Candle is 0.11.1 with its own GEMM. tch-rs is 0.27, linked to PyTorch 2.15, and the tensors stay on CPU.

| Task | truegrad | Candle 0.11.1 | tch-rs 0.27 |
| --- | --- | --- | --- |
| Score 64 × 100 | 0.907 ms | 0.040 ms | 0.025 ms |
| Throughput | 1,102 calls/s | 25,189 calls/s | 39,946 calls/s |
| One user, 500 titles, top 20 | 0.067 ms | 0.012 ms | 0.015 ms |
| Load the checkpoint | 0.670 ms | 0.043 ms | 0.063 ms |
| Checkpoint | 162,063 bytes | 161,280 bytes | 164,435 bytes |
| Process peak RSS | 3.4 MB | 3.9 MB | 368 MB |

truegrad's load also checks the hash and every tensor shape. Candle and tch-rs are faster at the multiply. The truegrad process is about 3.4 MB. The tch-rs process, because it maps libtorch, is 368 MB. A single request of 500 titles is 0.067 ms in a truegrad release build, which is the call in `cargo run --release --example streaming`.

## Scope of 0.4

CPU, f32, one thread. The ranker is the last function in the chain: household features, optional user and context ids, and a shelf of title ids in, scores out. The retriever that built the shelf, the feature store, and a multi-GPU retrieval model stay where they are.

Matrix multiply is a plain kernel, which is the right size for a shelf of about a hundred titles. One training step at a time is the contract. Load a fresh `Ranker` in the request process and call `eval`, which `load` already does. A CUDA backend is a later crate, and it has to pass the same PyTorch comparisons before it ships.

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
truegrad = "0.3"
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
cargo run --example netflix
cargo run --example youtube
cargo run --example news
```

`netflix` is a streaming shelf with a device context, two hidden layers, and dropout. On the synthetic held-out shelves, NDCG@3 went from 0.420 to 0.897. `youtube` trains user and video ids with BPR; MRR went from 0.397 to 1.000. `news` fits feature norm, accepts an unknown article id, and lifted recall@2 from 0.575 to 0.975. These are synthetic catalogs, not those companies' models.

## Train the file you serve

```rust
let report = ranker.verify_serving_equivalence(&users, &candidates)?;
println!("{report}");
let card = Ranker::validate_checkpoint("ranker.tgr")?;
println!("{}", card.to_json());
```

`verify_serving_equivalence` scores in eval mode, writes the checkpoint, loads it, and requires the same f32 values. `model_hash` is the SHA-256 of the weight bytes. `validate_checkpoint` checks the magic, the sizes, every tensor name and shape, and that hash. A short file, trailing bytes, or a flipped weight is an error. `metadata` returns the card:

```json
{"format":2,"version":"0.3.0","embedding_dim":8,"features":8,"catalog":24,"hidden":[24,12],"dropout":0.1,"trained_steps":40,"trained_at":"2026-12-06T02:12:08Z","model_hash":"43c8a4f01241d183258e1bdc3fa2214606d71e5a4cd58a257811f79a6a91c9b3"}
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

`cargo login` stores the token in your cargo credentials. Do not put the token in the repository or in a chat. `cargo publish` uploads version `0.3.0` under your account. A later change is a new version number; crates.io does not replace an uploaded version. `0.2.0` is the first ranker. `0.3.0` adds the metrics, the pairwise loss, the embeddings, and the `TGR2` card.

This package was checked with `cargo publish --dry-run` locally. Uploading still has to be you, because the token belongs to your crates.io user.

## Benchmark

`cargo run --release --example bench` on this machine, one thread, release build:

| Task | truegrad |
| --- | --- |
| Rank 100 candidates, batch 64, dim 64 | 0.974 ms |
| Load the checkpoint | 0.246 ms |
| Checkpoint file | 59,663 bytes |
| `bench` binary | 628 KB |

Candle and tch-rs are not linked, so this table does not invent a time for them. Re-run the example on the machine you want to quote.

## Scope of 0.3

CPU, f32, one thread. The ranker is the last function in the chain: household features, optional user and context ids, and a shelf of title ids in, scores out. The retriever that built the shelf, the feature store, and a multi-GPU retrieval model stay where they are.

Matrix multiply is a plain kernel, which is the right size for a shelf of about a hundred titles. One training step at a time is the contract. Load a fresh `Ranker` in the request process and call `eval`, which `load` already does. A CUDA backend is a later crate, and it has to pass the same PyTorch comparisons before it ships.

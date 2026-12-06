# truegrad

[![crates.io](https://img.shields.io/crates/v/truegrad.svg)](https://crates.io/crates/truegrad)
[![docs.rs](https://img.shields.io/docsrs/truegrad)](https://docs.rs/truegrad)
[![CI](https://github.com/shashishekhar37/truegrad/actions/workflows/ci.yml/badge.svg)](https://github.com/shashishekhar37/truegrad/actions/workflows/ci.yml)
[![license](https://img.shields.io/crates/l/truegrad.svg)](#license)

A slate ranker in Rust that serves the checkpoint it trained, with the same
f32 scores in training and in the request.

The expensive production bug in a recommender is two copies of the scoring
function. The notebook uses PyTorch's erf GELU; the service uses a tanh
approximation, or a different feature mean, or forgets to turn dropout off.
On one title the notebook says 0.82 and the service says 0.79. Offline NDCG
goes up; the A/B test stays flat.

truegrad is one function and one file. Training calls `Ranker::score`, runs
`backward`, and steps AdamW. `Ranker::save` writes a hashed checkpoint. The
service calls `Ranker::load` and the same `score`.
`verify_serving_equivalence` requires the f32 scores to match, and
`validate_checkpoint` rejects a file that is truncated, has the wrong
shapes, or whose bytes no longer match the stored hash.

```rust
use truegrad::{Ranker, Tensor};

fn main() -> truegrad::Result<()> {
    let ranker = Ranker::new(4, 8, 4, 5, 1)?; // 4 features, hidden 8, dim 4, 5 titles
    let users = Tensor::from_vec(vec![0.2, -0.1, 0.0, 0.4, 0.3, 0.1, -0.2, 0.5], &[2, 4])?;
    let shelves = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 1.0, 4.0], &[2, 3])?;

    ranker.eval();
    let scores = ranker.score(&users, &shelves)?;
    ranker.save("ranker.tgr")?;

    let served = Ranker::load("ranker.tgr")?;
    assert_eq!(scores.to_vec(), served.score(&users, &shelves)?.to_vec());
    Ok(())
}
```

## Install

```bash
cargo add truegrad
```

or in `Cargo.toml`:

```toml
[dependencies]
truegrad = "0.5"
```

Rust 1.83 or newer. The only dependency is `libm`.

## What it guarantees, and how that is checked

| Guarantee | Checked by |
| --- | --- |
| Every op's forward value and gradient match PyTorch 2.15 within `2e-5`. | `tests/pytorch.rs` reads `tests/fixtures/pytorch.txt`, which `scripts/pytorch_fixtures.py` writes from PyTorch. CI reruns the script against PyTorch and fails if a number moved. |
| Gradients are right even where PyTorch is not consulted. | `tests/gradcheck.rs`: central finite differences. |
| A score is the same f32 bits on every call, thread, release, and OS. | `tests/compat.rs` loads a checkpoint written by 0.4.0 and requires 0.4.0's exact scores, and pins the weight hash of a training run, which CI checks on Linux, macOS, and Windows. `tests/threads.rs` scores one shared model from 8 threads. |
| A damaged checkpoint is an error, never a model and never a panic. | `tests/corruption.rs` truncates a checkpoint at every length and flips every byte. |
| NaN and infinity never get in. | `Tensor::from_vec` refuses them; `AdamW::step` checks every gradient before writing any weight; scores are checked before they are returned. |

The kernels are written so the speed comes from register tiling, not from
reordering a sum. A faster release does not move a score.

## Ranking

`Ranker::builder` adds the pieces a shelf model actually uses.

- Hidden layers with exact-erf GELU between them, and dropout. `eval` turns
  dropout off, so a request does not draw a new mask. `load` returns a model
  already in eval mode.
- `fit_feature_norm` stores a per-feature mean and inverse standard
  deviation in the checkpoint. A zero-variance column uses `1e-6`.
- `user_embedding` and `context_embedding`. `unknown_item_id` and
  `unknown_user_id` send an id outside the table to a reserved row instead of
  failing the request.
- `score_candidates` scores a slate that can differ per row. `score_shared`
  encodes one shelf once for the whole batch. `rank_top_k` returns the best
  titles in each slate. `retrieve_and_rank` scores the whole catalog and
  returns the top `k`, leaving the unknown row out.
- `loss` is cross-entropy over a slate. `bpr_loss` is the pairwise logistic
  loss.
- `ndcg_at_k`, `mean_average_precision`, `mrr`, `precision_at_k`, and
  `recall_at_k`.

```bash
cargo run --release --example ranker      # train, save, reload, check
cargo run --release --example streaming   # retrieve 500, rank 20, explain
cargo run --release --example home_shelf  # device context, two hidden layers, dropout
cargo run --release --example watch_next  # user ids, BPR, MRR
cargo run --release --example news        # feature norm, a cold-start article id
```

`streaming` is the request a service sees: a user arrives, a retriever has
returned 500 title ids, and the ranker returns the top 20 and the feature
that moved the winning score. The other examples train on synthetic
catalogs. They show training, evaluation, checkpoint validation, and
inference end to end; they do not report an accuracy number, because a
synthetic shelf looks as good as its generator allows.

## Why a title won

`explain` puts each user feature back to its stored mean, one at a time, and
records how the score of one title moves. A positive contribution means the
real feature raised the score. The tower is not linear, so the contributions
do not add up to the score.

```rust
let why = ranker.explain(&users, &item_ids)?; // item_ids: [batch], one title per row
println!("{:?}", why.contributions.to_vec());  // [batch, user_dim]
```

## Train the file you serve

```rust
let report = ranker.verify_serving_equivalence(&users, &candidates)?;
println!("{report}");
let card = Ranker::validate_checkpoint("ranker.tgr")?;
println!("{}", card.to_json());
```

`verify_serving_equivalence` scores in eval mode, writes the checkpoint,
loads it, and requires the same f32 values. `model_hash` is the SHA-256 of
the weight bytes. `validate_checkpoint` checks the magic, the sizes, every
tensor name and shape, and that hash. The card from
`cargo run --release --example home_shelf`:

```json
{"format":2,"version":"0.5.0","embedding_dim":8,"features":8,"catalog":24,"hidden":[24,12],"dropout":0.1,"user_table":0,"context_table":4,"unknown_items":false,"unknown_users":false,"trained_steps":40,"trained_at":"2026-12-06T03:53:09Z","model_hash":"42dd7ed2679efff227bc9a6530285ea5fb004cb5a07190f9c66975176abdb9e7"}
```

New files are `TGR2`. `TGR1` files from 0.2 still load. `save` writes a
temporary file, syncs it, and renames it into place, so a crash never leaves
half a checkpoint at the path the service reads.

## Serving

A `Ranker` is `Send + Sync`. Load it once and share it, for example in an
`Arc`, across request threads. The title table is read in place: a request
copies only the rows on its own shelf, never the catalog, so a large catalog
costs one table in memory however many threads score against it.

Class ids and embedding ids are whole numbers stored in f32, which is exact
through 16,777,216. A catalog of a million titles at 64 dimensions fits in one
checkpoint; a tensor larger than 64 million values is refused rather than
allocated.

## Operations

| Method | PyTorch equivalent |
| --- | --- |
| `add`, `mul` | `torch.add`, `torch.mul`, with broadcasting |
| `matmul` | `torch.matmul` for `[..., k] @ [k, n]` and `[b, m, k] @ [b, k, n]` |
| `sum` | `torch.sum` over every element |
| `relu`, `gelu` | `torch.relu`, `nn.GELU` (exact erf) |
| `softmax` | `torch.softmax` on the last dimension |
| `layer_norm` | `F.layer_norm`, epsilon `1e-5`, affine weight and bias |
| `transpose`, `reshape` | `x.transpose(-1, -2)`, `x.reshape` (a view) |
| `Tensor::embedding` | `F.embedding` |
| `mse` | `F.mse_loss`, mean reduction |
| `cross_entropy` | `F.cross_entropy`, mean over the batch |
| `bpr` | `F.softplus(-(pos - neg)).mean()` |
| `dropout` | `F.dropout` in training mode, with its own seeded mask |
| `Linear` | `nn.Linear`, weight stored as `[out, in]` |
| `AdamW` | `torch.optim.AdamW`, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01` |

## Benchmark

`compare/run.sh` builds one release binary per library and times the same
forward: width 64, a hidden layer of 64, erf GELU, one CPU thread. The shelf
call scores 64 users against 100 titles. The request call scores one user
against 500 titles and keeps the top 20. Load reads that library's own
checkpoint of the same weights. Each figure is the median of 11 batches after
a 300 ms warm-up.

One core of an Apple M5 Pro, macOS. Candle 0.11.1. tch-rs 0.27 on libtorch
2.15, CPU tensors.

| | truegrad 0.5 | truegrad 0.4 | Candle 0.11.1 | tch-rs 0.27 |
| --- | --- | --- | --- | --- |
| Score 64 users × 100 titles | 0.053 ms | 0.894 ms | 0.032 ms | 0.012 ms |
| One user, 500 titles, top 20 | 0.012 ms | 0.046 ms | 0.0085 ms | 0.0056 ms |
| Load the checkpoint | 0.137 ms | 0.456 ms | 0.030 ms | 0.052 ms |
| Peak process memory | 3.3 MB | 3.3 MB | 3.3 MB | 88 MB |

Candle and libtorch multiply faster: they use fused multiply-add and
vendor BLAS, which round differently from one machine to the next. truegrad
gives up that last factor to keep every score bit-identical across releases
and machines. Its load also hashes the weights and checks every shape.
Arm CPUs hash with the SHA-2 instructions; on x86-64 the hash is portable
code, so load is slower there. Re-run the script on the machine you want to
quote.

## Scope

CPU, f32, one thread per call. The ranker is the last function in the
chain: household features, optional user and context ids, and a shelf of
title ids in; scores out. The retriever that built the shelf, the feature
store, and a large retrieval model trained on the full play log stay where
they are.

A GPU backend would be a separate crate, and it would have to pass the same
PyTorch fixtures before it ships.

## Development

```bash
cargo test                           # everything, including the 0.4 compatibility fixture
cargo clippy --all-targets -- -D warnings
cargo run --release --example bench  # quick timing without other libraries

# Regenerate or check the PyTorch reference numbers
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/pip install numpy==2.5.5
.venv/bin/python scripts/pytorch_fixtures.py --check
```

See [CHANGELOG.md](CHANGELOG.md) for what changed in each release.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

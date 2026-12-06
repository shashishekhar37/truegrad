# Changelog

All notable changes to this crate. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate
follows [Semantic Versioning](https://semver.org/) as Cargo applies it to
`0.x` releases: a change to the minor number may break the API.

## [0.5.1] - 2026-12-06

### Performance

- SHA-256 uses the x86 SHA extensions (SHA-NI) when the CPU has them, as it
  already used the Arm SHA-2 instructions, so checkpoint load and
  `model_hash` no longer fall back to portable code on most x86-64 servers.
  CI fails if a runner that has the instructions does not use them.

## [0.5.0] - 2026-12-06

### Scores and checkpoints

No serving change: a `TGR2` or `TGR1` checkpoint written by 0.4 loads and
scores with the same f32 bits (`tests/compat.rs` holds 0.5 to a fixture
written by 0.4.0).

Training is now bit-identical across operating systems. 0.4 took `exp`,
`ln`, `cos`, and `powf` from the platform's math library, so the same seed
and data gave slightly different weights on Linux, macOS, and Windows. 0.5
takes them from `libm`, which the crate already used for GELU. As a result,
`Tensor::randn` initial weights and trained weights can differ from 0.4 in
the last bits on a given machine, and are the same on every machine from now
on. CI pins a training run's weight hash on all four platforms.

### Performance

Measured on one core of an Apple M5 Pro with `compare/run.sh`, 0.4.0 and
0.5.0 timed by the same harness:

| | 0.4.0 | 0.5.0 |
| --- | --- | --- |
| Score 64 users × 100 titles | 0.894 ms | 0.053 ms |
| One user, 500 titles, top 20 | 0.046 ms | 0.012 ms |
| Load a 162 KB checkpoint | 0.456 ms | 0.137 ms |

- Matrix multiply uses a register-tiled kernel. Each output is still summed
  in the order of the triple loop, which is why no score moved.
- A linear layer and the user-title dot product multiply by the transposed
  weight or title rows in place, instead of building the transpose first.
- `reshape` returns a view of the same storage instead of a copy.
- Broadcasting `add`, `mul`, and their gradients walk rows instead of
  recomputing strides per element (about 100× faster).
- SHA-256 uses the Arm SHA-2 instructions when the CPU has them, and no
  longer copies the whole checkpoint to pad it.
- An embedding lookup borrows the table instead of copying it. A request
  against a large catalog no longer copies every title vector.
- Tensors hold their values in an `RwLock`, so request threads that share
  one `Ranker` read the weights at the same time.
- Top-k selects the best `k` before sorting them. Ties still go to the
  earlier column.

### Fixed

- `transpose` on a tensor with a zero-sized dimension panicked with a
  division by zero.

### Testing and tooling

- `scripts/pytorch_fixtures.py` writes every PyTorch reference number to
  `tests/fixtures/pytorch.txt`, and CI reruns it against PyTorch 2.15. The
  PyTorch tests grew from 2 to 14 and now cover softmax, ReLU, GELU over
  `[-6, 6]`, matmul at sizes that are not a multiple of the tile, batched and
  shared-weight matmul, broadcast `mul`, transpose and reshape, `nn.Linear`,
  BPR, layer-norm bias gradients, and AdamW with weight decay over several
  steps.
- `tests/corruption.rs` truncates a checkpoint at every length and flips
  every byte: each is an error, never a panic, and a flipped weight or hash
  byte never loads.
- `tests/threads.rs` scores one shared `Ranker` from eight threads and
  requires the same bits as one thread.
- CI runs on Linux x86-64 and Arm, macOS, and Windows, checks Rust 1.83,
  runs every example, builds the docs and the package with warnings as
  errors, and checks formatting and Clippy.
- Every public item is documented, and the crate page has a training and
  serving example that runs as a doctest.

### Changed

- The `netflix` and `youtube` examples are now `home_shelf` and
  `watch_next`. They were never tied to those services.
- `reshape` shares storage with its input, like a PyTorch view. The only
  in-place write is `AdamW::step` updating a parameter, and a reshape of
  that parameter now sees the update, as a view in PyTorch does.
- `compare/run.sh` warms up for 300 ms and reports the median of 11 batches,
  runs on macOS, and reports peak memory there too.

## [0.4.0] - 2026-12-06

- `Ranker::explain` and `feature_contributions`: how each user feature moves
  one title's score.
- `streaming` example: retrieve 500 titles, rank the top 20, explain the
  winner.
- `compare/`: the same forward timed in truegrad, Candle, and tch-rs.

## [0.3.0] - 2026-12-06

- `TGR2` checkpoints with a SHA-256 of the weights and a model card.
  `TGR1` files still load.
- `RankerBuilder`: several hidden layers, dropout, user and context
  embeddings, and unknown-id rows.
- `score_shared`, `rank_top_k`, `retrieve_and_rank`, BPR loss, and NDCG,
  MAP, MRR, precision, and recall.
- `verify_serving_equivalence` and `validate_checkpoint`.

## [0.2.0] - 2026-12-05

- `Ranker`: a user tower and a title embedding that train and serve through
  one `score` function, saved as a checked `TGR1` file.
- `AdamW::step` refuses a non-finite gradient before writing any weight.

## [0.1.0] - 2026-12-05

- Eager f32 tensors with reverse-mode gradients for add, mul, matmul, sum,
  ReLU, GELU, softmax, layer norm, embedding, MSE, and cross-entropy, checked
  against PyTorch.

[0.5.1]: https://github.com/shashishekhar37/truegrad/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/shashishekhar37/truegrad/compare/84d0711...v0.5.0
[0.4.0]: https://github.com/shashishekhar37/truegrad/commit/84d0711
[0.3.0]: https://github.com/shashishekhar37/truegrad/commit/425839c
[0.2.0]: https://github.com/shashishekhar37/truegrad/commit/0e60a2f
[0.1.0]: https://github.com/shashishekhar37/truegrad/commit/a36cba8

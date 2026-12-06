//! Same scoring work in truegrad, Candle, and tch-rs.
//!
//! One process runs one library, so the memory figure is that process.
//!
//! ```text
//! OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
//!   cargo run --release -- truegrad
//! ```
//!
//! The forward is `Linear → exact-or-library GELU → Linear → gather → dot`
//! with width 64. The shelf call scores 64 users against 100 titles. The
//! request call scores 1 user against 500 titles and keeps the top 20.
//! Load is the library's own checkpoint of that model, timed after the file
//! is already written.

use std::time::Instant;

#[cfg(feature = "candle")]
use candle_core::{Device, Tensor};

const DIM: usize = 64;
const HIDDEN: usize = 64;
const SHELF_BATCH: usize = 64;
const SHELF: usize = 100;
const REQUEST: usize = 500;
const TOP: usize = 20;
const WARMUP: u32 = 10;
const ROUNDS: u32 = 100;
const LOADS: u32 = 20;

fn main() {
    let which = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "truegrad".to_string());
    // Rayon and OpenMP read these when their pools start.
    std::env::set_var("RAYON_NUM_THREADS", "1");
    std::env::set_var("OMP_NUM_THREADS", "1");
    std::env::set_var("MKL_NUM_THREADS", "1");
    let report = match which.as_str() {
        "truegrad" => truegrad_report(),
        "candle" => candle_entry(),
        "tch" => tch_entry(),
        other => {
            eprintln!("usage: truegrad-compare [truegrad|candle|tch]");
            eprintln!("unknown library {other}");
            std::process::exit(2);
        }
    };
    match report {
        Ok(report) => println!("{report}"),
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}

struct Report {
    library: &'static str,
    shelf_ms: f64,
    request_ms: f64,
    load_ms: f64,
    rss_kib: u64,
    checkpoint_bytes: u64,
    gelu: &'static str,
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let calls = 1_000.0 / self.shelf_ms;
        let scores = calls * (SHELF_BATCH * SHELF) as f64;
        writeln!(f, "library={}", self.library)?;
        writeln!(f, "gelu={}", self.gelu)?;
        writeln!(f, "threads=1")?;
        writeln!(f, "shelf_batch={SHELF_BATCH}")?;
        writeln!(f, "shelf={SHELF}")?;
        writeln!(f, "shelf_ms={:.4}", self.shelf_ms)?;
        writeln!(f, "shelf_calls_per_s={calls:.1}")?;
        writeln!(f, "shelf_scores_per_s={scores:.0}")?;
        writeln!(f, "request_candidates={REQUEST}")?;
        writeln!(f, "request_top={TOP}")?;
        writeln!(f, "request_ms={:.4}", self.request_ms)?;
        writeln!(f, "load_ms={:.4}", self.load_ms)?;
        writeln!(f, "checkpoint_bytes={}", self.checkpoint_bytes)?;
        write!(f, "rss_kib={}", self.rss_kib)
    }
}

/// Median milliseconds per call over 11 batches of `rounds` calls, after
/// `warmup` calls and at least 300 ms of warm-up so the core is at speed.
fn time_ms(warmup: u32, rounds: u32, mut body: impl FnMut()) -> f64 {
    let warm = Instant::now();
    let mut calls = 0;
    while calls < warmup || warm.elapsed().as_millis() < 300 {
        body();
        calls += 1;
    }
    let mut samples: Vec<f64> = (0..11)
        .map(|_| {
            let started = Instant::now();
            for _ in 0..rounds {
                body();
            }
            started.elapsed().as_secs_f64() * 1_000.0 / f64::from(rounds)
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn top_ids(scores: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.select_nth_unstable_by(k - 1, |left, right| {
        scores[*right].total_cmp(&scores[*left])
    });
    order.truncate(k);
    order.sort_by(|left, right| scores[*right].total_cmp(&scores[*left]));
    order
}

/// Peak resident memory of this process, in KiB.
fn rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest
                .split_whitespace()
                .next()
                .unwrap_or("0")
                .parse()
                .unwrap_or(0);
        }
    }
    peak_rss_getrusage()
}

#[cfg(unix)]
fn peak_rss_getrusage() -> u64 {
    // SAFETY: `getrusage` writes one `rusage` struct into the zeroed value.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return 0;
        }
        usage
    };
    let max = usage.ru_maxrss as u64;
    // macOS reports bytes; Linux and the BSDs report KiB.
    if cfg!(target_os = "macos") {
        max / 1024
    } else {
        max
    }
}

#[cfg(not(unix))]
fn peak_rss_getrusage() -> u64 {
    0
}

fn truegrad_report() -> Result<Report, String> {
    let ranker = truegrad::Ranker::builder(DIM, DIM, REQUEST)
        .hidden_layers(&[HIDDEN])
        .seed(1)
        .build()
        .map_err(|err| err.to_string())?;
    ranker.eval();
    let path = std::env::temp_dir().join("truegrad-compare.tgr");
    ranker.save(&path).map_err(|err| err.to_string())?;
    let bytes = std::fs::metadata(&path)
        .map_err(|err| err.to_string())?
        .len();
    let load_ms = time_ms(3, LOADS, || {
        truegrad::Ranker::load(&path).expect("checkpoint loads");
    });
    let users = truegrad::Tensor::from_vec(vec![0.01; SHELF_BATCH * DIM], &[SHELF_BATCH, DIM])
        .map_err(|err| err.to_string())?;
    let shelf_ids = truegrad::Tensor::from_vec((0..SHELF).map(|id| id as f32).collect(), &[SHELF])
        .map_err(|err| err.to_string())?;
    let shelf_ms = time_ms(WARMUP, ROUNDS, || {
        ranker
            .score_shared(&users, &shelf_ids)
            .expect("shelf score")
            .to_vec();
    });
    let request_user =
        truegrad::Tensor::from_vec(vec![0.01; DIM], &[1, DIM]).map_err(|err| err.to_string())?;
    let request_ids =
        truegrad::Tensor::from_vec((0..REQUEST).map(|id| id as f32).collect(), &[1, REQUEST])
            .map_err(|err| err.to_string())?;
    let request_ms = time_ms(WARMUP, ROUNDS, || {
        let scores = ranker
            .score_candidates(&request_user, &request_ids)
            .expect("request score")
            .to_vec();
        let _ = top_ids(&scores, TOP);
    });
    Ok(Report {
        library: "truegrad",
        shelf_ms,
        request_ms,
        load_ms,
        rss_kib: rss_kib(),
        checkpoint_bytes: bytes,
        gelu: "erf",
    })
}

fn candle_entry() -> Result<Report, String> {
    #[cfg(feature = "candle")]
    {
        candle_report()
    }
    #[cfg(not(feature = "candle"))]
    {
        Err("candle was not linked; rebuild with --features candle".to_string())
    }
}

fn tch_entry() -> Result<Report, String> {
    #[cfg(feature = "tch")]
    {
        tch_report()
    }
    #[cfg(not(feature = "tch"))]
    {
        Err("tch was not linked; rebuild with --features tch".to_string())
    }
}

#[cfg(feature = "candle")]
fn candle_report() -> Result<Report, String> {
    let device = Device::Cpu;
    let model = CandleModel::new(&device)?;
    let path = std::env::temp_dir().join("truegrad-compare-candle.bin");
    model.write(&path)?;
    let bytes = std::fs::metadata(&path)
        .map_err(|err| err.to_string())?
        .len();
    let load_ms = time_ms(3, LOADS, || {
        CandleModel::read(&path, &device).expect("candle load");
    });
    let shelf_ms = time_ms(WARMUP, ROUNDS, || {
        let scores = model.scores(SHELF_BATCH, SHELF).expect("candle shelf");
        let _ = candle_values(&scores).expect("candle values");
    });
    let request_ms = time_ms(WARMUP, ROUNDS, || {
        let scores = model.scores(1, REQUEST).expect("candle request");
        let values = candle_values(&scores).expect("candle values");
        let _ = top_ids(&values, TOP);
    });
    Ok(Report {
        library: "candle",
        shelf_ms,
        request_ms,
        load_ms,
        rss_kib: rss_kib(),
        checkpoint_bytes: bytes,
        gelu: "erf",
    })
}

#[cfg(feature = "candle")]
fn candle_values(scores: &Tensor) -> Result<Vec<f32>, String> {
    scores
        .flatten_all()
        .map_err(show)?
        .to_vec1::<f32>()
        .map_err(show)
}

#[cfg(feature = "candle")]
struct CandleModel {
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    items: Tensor,
    users_shelf: Tensor,
    users_one: Tensor,
}

#[cfg(feature = "candle")]
impl CandleModel {
    fn new(device: &Device) -> Result<Self, String> {
        let w1 = fill(HIDDEN * DIM, &[HIDDEN, DIM], 0.01, device)?;
        let b1 = fill(HIDDEN, &[HIDDEN], 0.0, device)?;
        let w2 = fill(DIM * HIDDEN, &[DIM, HIDDEN], 0.01, device)?;
        let b2 = fill(DIM, &[DIM], 0.0, device)?;
        let items = fill(REQUEST * DIM, &[REQUEST, DIM], 0.01, device)?;
        let users_shelf = fill(SHELF_BATCH * DIM, &[SHELF_BATCH, DIM], 0.01, device)?;
        let users_one = fill(DIM, &[1, DIM], 0.01, device)?;
        Ok(Self {
            w1,
            b1,
            w2,
            b2,
            items,
            users_shelf,
            users_one,
        })
    }

    fn scores(&self, batch: usize, slate: usize) -> Result<Tensor, String> {
        let users = if batch == 1 {
            &self.users_one
        } else {
            &self.users_shelf
        };
        let hidden = users
            .matmul(&self.w1.t().map_err(show)?)
            .map_err(show)?
            .broadcast_add(&self.b1)
            .map_err(show)?
            .gelu_erf()
            .map_err(show)?;
        let user = hidden
            .matmul(&self.w2.t().map_err(show)?)
            .map_err(show)?
            .broadcast_add(&self.b2)
            .map_err(show)?;
        let ids = Tensor::arange(0, slate as i64, device_of(&self.items)).map_err(show)?;
        let table = self.items.index_select(&ids, 0).map_err(show)?;
        user.matmul(&table.t().map_err(show)?).map_err(show)
    }

    fn write(&self, path: &std::path::Path) -> Result<(), String> {
        let mut bytes = Vec::new();
        for tensor in [&self.w1, &self.b1, &self.w2, &self.b2, &self.items] {
            bytes.extend(
                tensor
                    .flatten_all()
                    .map_err(show)?
                    .to_vec1::<f32>()
                    .map_err(show)?
                    .into_iter()
                    .flat_map(f32::to_le_bytes),
            );
        }
        std::fs::write(path, bytes).map_err(|err| err.to_string())
    }

    fn read(path: &std::path::Path, device: &Device) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|err| err.to_string())?;
        let mut values = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks(4) {
            let chunk: [u8; 4] = chunk
                .try_into()
                .map_err(|_| "short candle file".to_string())?;
            values.push(f32::from_le_bytes(chunk));
        }
        let mut at = 0usize;
        let next = |values: &[f32], at: &mut usize, count: usize| -> Vec<f32> {
            let end = *at + count;
            let out = values[*at..end].to_vec();
            *at = end;
            out
        };
        let w1 = Tensor::from_vec(next(&values, &mut at, HIDDEN * DIM), (HIDDEN, DIM), device)
            .map_err(show)?;
        let b1 =
            Tensor::from_vec(next(&values, &mut at, HIDDEN), (HIDDEN,), device).map_err(show)?;
        let w2 = Tensor::from_vec(next(&values, &mut at, DIM * HIDDEN), (DIM, HIDDEN), device)
            .map_err(show)?;
        let b2 = Tensor::from_vec(next(&values, &mut at, DIM), (DIM,), device).map_err(show)?;
        let items = Tensor::from_vec(
            next(&values, &mut at, REQUEST * DIM),
            (REQUEST, DIM),
            device,
        )
        .map_err(show)?;
        let users_shelf = fill(SHELF_BATCH * DIM, &[SHELF_BATCH, DIM], 0.01, device)?;
        let users_one = fill(DIM, &[1, DIM], 0.01, device)?;
        Ok(Self {
            w1,
            b1,
            w2,
            b2,
            items,
            users_shelf,
            users_one,
        })
    }
}

#[cfg(feature = "candle")]
fn fill(count: usize, shape: &[usize], value: f32, device: &Device) -> Result<Tensor, String> {
    Tensor::from_vec(vec![value; count], shape, device).map_err(show)
}

#[cfg(feature = "candle")]
fn device_of(tensor: &Tensor) -> &Device {
    tensor.device()
}

#[cfg(feature = "candle")]
fn show(err: impl std::fmt::Display) -> String {
    err.to_string()
}

#[cfg(feature = "tch")]
fn tch_report() -> Result<Report, String> {
    tch::set_num_threads(1);
    let model = TchModel::new()?;
    let path = std::env::temp_dir().join("truegrad-compare.ot");
    model.write(&path)?;
    let bytes = std::fs::metadata(&path)
        .map_err(|err| err.to_string())?
        .len();
    let load_ms = time_ms(3, LOADS, || {
        TchModel::read(&path).expect("tch load");
    });
    let shelf_ms = time_ms(WARMUP, ROUNDS, || {
        let scores = model.forward(&model.users_shelf, SHELF);
        let _ = scores_to_vec(&scores);
    });
    let request_ms = time_ms(WARMUP, ROUNDS, || {
        let scores = model.forward(&model.users_one, REQUEST);
        let values = scores_to_vec(&scores);
        let _ = top_ids(&values, TOP);
    });
    Ok(Report {
        library: "tch",
        shelf_ms,
        request_ms,
        load_ms,
        rss_kib: rss_kib(),
        checkpoint_bytes: bytes,
        gelu: "erf",
    })
}

#[cfg(feature = "tch")]
struct TchModel {
    w1: tch::Tensor,
    b1: tch::Tensor,
    w2: tch::Tensor,
    b2: tch::Tensor,
    items: tch::Tensor,
    users_shelf: tch::Tensor,
    users_one: tch::Tensor,
}

#[cfg(feature = "tch")]
impl TchModel {
    fn new() -> Result<Self, String> {
        Ok(Self {
            w1: tch_fill(&[HIDDEN as i64, DIM as i64], 0.01),
            b1: tch_fill(&[HIDDEN as i64], 0.0),
            w2: tch_fill(&[DIM as i64, HIDDEN as i64], 0.01),
            b2: tch_fill(&[DIM as i64], 0.0),
            items: tch_fill(&[REQUEST as i64, DIM as i64], 0.01),
            users_shelf: tch_fill(&[SHELF_BATCH as i64, DIM as i64], 0.01),
            users_one: tch_fill(&[1, DIM as i64], 0.01),
        })
    }

    fn forward(&self, users: &tch::Tensor, slate: usize) -> tch::Tensor {
        let hidden = (users.matmul(&self.w1.transpose(0, 1)) + &self.b1).gelu("none");
        let user = hidden.matmul(&self.w2.transpose(0, 1)) + &self.b2;
        let table = self.items.narrow(0, 0, slate as i64);
        user.matmul(&table.transpose(0, 1))
    }

    fn write(&self, path: &std::path::Path) -> Result<(), String> {
        tch::Tensor::save_multi(
            &[
                ("w1", &self.w1),
                ("b1", &self.b1),
                ("w2", &self.w2),
                ("b2", &self.b2),
                ("items", &self.items),
            ],
            path,
        )
        .map_err(|err| err.to_string())
    }

    fn read(path: &std::path::Path) -> Result<Self, String> {
        let loaded = tch::Tensor::load_multi(path).map_err(|err| err.to_string())?;
        let mut named = std::collections::HashMap::new();
        for (name, tensor) in loaded {
            named.insert(name, tensor);
        }
        let take = |named: &mut std::collections::HashMap<String, tch::Tensor>, key: &str| {
            named.remove(key).ok_or_else(|| format!("missing {key}"))
        };
        let mut named = named;
        Ok(Self {
            w1: take(&mut named, "w1")?,
            b1: take(&mut named, "b1")?,
            w2: take(&mut named, "w2")?,
            b2: take(&mut named, "b2")?,
            items: take(&mut named, "items")?,
            users_shelf: tch_fill(&[SHELF_BATCH as i64, DIM as i64], 0.01),
            users_one: tch_fill(&[1, DIM as i64], 0.01),
        })
    }
}

#[cfg(feature = "tch")]
fn tch_fill(shape: &[i64], value: f32) -> tch::Tensor {
    tch::Tensor::full(
        shape,
        f64::from(value),
        (tch::Kind::Float, tch::Device::Cpu),
    )
}

#[cfg(feature = "tch")]
fn scores_to_vec(scores: &tch::Tensor) -> Vec<f32> {
    let size = scores.numel();
    let mut values = vec![0.0f32; size];
    scores.copy_data(&mut values, size);
    values
}

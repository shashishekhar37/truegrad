//! Two-tower slate ranker.
//!
//! Training and the request path call [`Ranker::score`]. Training writes a
//! versioned file with [`Ranker::save`]. The service reads it with
//! [`Ranker::load`] and does not build a gradient tape.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::nn::{Embedding, Linear};
use crate::tensor::Tensor;
use crate::Error;

const MAGIC: &[u8; 4] = b"TGR1";
const MAX_NAME: usize = 64;
const MAX_RANK: usize = 8;
const MAX_VALUES: usize = 64_000_000;

const USER_HIDDEN_WEIGHT: &str = "user_hidden.weight";
const USER_HIDDEN_BIAS: &str = "user_hidden.bias";
const USER_OUT_WEIGHT: &str = "user_out.weight";
const USER_OUT_BIAS: &str = "user_out.bias";
const ITEMS_WEIGHT: &str = "items.weight";

/// Sizes stored in the checkpoint header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankerConfig {
    /// Width of one household feature vector.
    pub user_dim: usize,
    /// Width of the hidden layer in the user tower.
    pub hidden: usize,
    /// Width of the shared embedding space.
    pub embed_dim: usize,
    /// Number of title rows in the item table.
    pub catalog: usize,
}

/// One training slate.
///
/// `users` is `[batch, user_dim]`. `candidates` is `[batch, slate]` of title
/// ids in `0..catalog`. `played_index` is `[batch]` and names the column of
/// `candidates` that was played. It is a column index, not a title id.
pub struct SlateBatch {
    pub users: Tensor,
    pub candidates: Tensor,
    pub played_index: Tensor,
}

/// User tower `Linear → GELU → Linear`, item embedding, score by dot product.
///
/// The item ids are the titles a retriever already picked. This model ranks
/// that shelf. `new` and `load_for_training` record gradients. `load` is the
/// serving constructor and records none.
#[derive(Clone)]
pub struct Ranker {
    config: RankerConfig,
    user_hidden: Linear,
    user_out: Linear,
    items: Embedding,
}

impl std::fmt::Debug for Ranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ranker")
            .field("user_dim", &self.config.user_dim)
            .field("hidden", &self.config.hidden)
            .field("embed_dim", &self.config.embed_dim)
            .field("catalog", &self.config.catalog)
            .finish()
    }
}

impl Ranker {
    /// Draws a trainable model. `seed` fixes the initial weights.
    pub fn new(
        user_dim: usize,
        hidden: usize,
        embed_dim: usize,
        catalog: usize,
        seed: u64,
    ) -> Result<Self, Error> {
        let config = RankerConfig {
            user_dim,
            hidden,
            embed_dim,
            catalog,
        };
        check_config(config)?;
        Ok(Self {
            config,
            user_hidden: Linear::new(user_dim, hidden, seed),
            user_out: Linear::new(hidden, embed_dim, seed.wrapping_add(1)),
            items: Embedding::new(catalog, embed_dim, seed.wrapping_add(2)),
        })
    }

    pub fn config(&self) -> RankerConfig {
        self.config
    }

    /// Weights in checkpoint order: user hidden, user output, item table.
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = self.user_hidden.parameters();
        params.extend(self.user_out.parameters());
        params.extend(self.items.parameters());
        params
    }

    /// Scores every candidate. The result is `[batch, slate]`. A larger value
    /// ranks that title higher. This is the function the service calls.
    pub fn score(&self, users: &Tensor, candidates: &Tensor) -> Result<Tensor, Error> {
        let batch = check_users(users, self.config.user_dim)?;
        let slate = check_candidates(candidates, batch)?;
        let user = self.user_vector(users)?;
        let user = user.reshape(&[batch, 1, self.config.embed_dim])?;
        let items = self.items.forward(candidates)?.transpose()?;
        let scores = user.matmul(&items)?;
        scores.reshape(&[batch, slate])
    }

    /// Mean cross-entropy of [`Ranker::score`] against `played_index`.
    pub fn loss(&self, batch: &SlateBatch) -> Result<Tensor, Error> {
        let scores = self.score(&batch.users, &batch.candidates)?;
        let batch_size = scores.shape()[0];
        if batch.played_index.shape() != [batch_size] {
            return Err(Error::new(format!(
                "played_index must have shape [{batch_size}], found {:?}",
                batch.played_index.shape()
            )));
        }
        scores.cross_entropy(&batch.played_index)
    }

    /// Writes a `TGR1` file and replaces `path` only after the bytes are synced.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = path.as_ref();
        let bytes = self.checkpoint_bytes()?;
        let tmp = partial_path(path)?;
        let write_result = (|| -> Result<(), Error> {
            let mut file = File::create(&tmp).map_err(|err| io_error(&tmp, err))?;
            file.write_all(&bytes).map_err(|err| io_error(&tmp, err))?;
            file.sync_all().map_err(|err| io_error(&tmp, err))?;
            fs::rename(&tmp, path).map_err(|err| io_error(path, err))?;
            Ok(())
        })();
        if write_result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        write_result
    }

    /// Loads a checkpoint for serving. The weights do not record a gradient.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        load_checkpoint(path.as_ref(), false)
    }

    /// Loads a checkpoint and marks every weight as a training leaf.
    pub fn load_for_training(path: impl AsRef<Path>) -> Result<Self, Error> {
        load_checkpoint(path.as_ref(), true)
    }

    fn user_vector(&self, users: &Tensor) -> Result<Tensor, Error> {
        let hidden = self.user_hidden.forward(users)?.gelu()?;
        self.user_out.forward(&hidden)
    }

    fn checkpoint_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        for value in [
            self.config.user_dim,
            self.config.hidden,
            self.config.embed_dim,
            self.config.catalog,
        ] {
            push_u32(&mut out, u32_dim(value)?)?;
        }
        let tensors = [
            (USER_HIDDEN_WEIGHT, &self.user_hidden.weight),
            (USER_HIDDEN_BIAS, &self.user_hidden.bias),
            (USER_OUT_WEIGHT, &self.user_out.weight),
            (USER_OUT_BIAS, &self.user_out.bias),
            (ITEMS_WEIGHT, &self.items.weight),
        ];
        for (name, tensor) in tensors {
            push_tensor(&mut out, name, tensor)?;
        }
        Ok(out)
    }
}

fn check_config(config: RankerConfig) -> Result<(), Error> {
    for (name, value) in [
        ("user_dim", config.user_dim),
        ("hidden", config.hidden),
        ("embed_dim", config.embed_dim),
        ("catalog", config.catalog),
    ] {
        if value == 0 {
            return Err(Error::new(format!("{name} must be greater than zero")));
        }
    }
    let _ = checked_values(config.catalog, config.embed_dim, "items.weight")?;
    Ok(())
}

fn check_users(users: &Tensor, user_dim: usize) -> Result<usize, Error> {
    if users.shape().len() != 2 || users.shape()[1] != user_dim {
        return Err(Error::new(format!(
            "users must have shape [batch, {user_dim}], found {:?}",
            users.shape()
        )));
    }
    let batch = users.shape()[0];
    if batch == 0 {
        return Err(Error::new("users batch must be greater than zero"));
    }
    if users.to_vec().iter().any(|value| !value.is_finite()) {
        return Err(Error::new("users contains a non-finite value"));
    }
    Ok(batch)
}

fn check_candidates(candidates: &Tensor, batch: usize) -> Result<usize, Error> {
    if candidates.shape().len() != 2 || candidates.shape()[0] != batch {
        return Err(Error::new(format!(
            "candidates must have shape [{batch}, slate], found {:?}",
            candidates.shape()
        )));
    }
    let slate = candidates.shape()[1];
    if slate == 0 {
        return Err(Error::new("candidate slate must be greater than zero"));
    }
    Ok(slate)
}

fn load_checkpoint(path: &Path, train: bool) -> Result<Ranker, Error> {
    let bytes = fs::read(path).map_err(|err| io_error(path, err))?;
    let mut cur = Cursor::new(&bytes);
    let magic = cur.bytes(4)?;
    if magic != MAGIC {
        return Err(Error::new(
            "checkpoint is not a truegrad ranker file (expected TGR1)",
        ));
    }
    let config = RankerConfig {
        user_dim: cur.u32()? as usize,
        hidden: cur.u32()? as usize,
        embed_dim: cur.u32()? as usize,
        catalog: cur.u32()? as usize,
    };
    check_config(config)?;
    let expected = [
        (USER_HIDDEN_WEIGHT, vec![config.hidden, config.user_dim]),
        (USER_HIDDEN_BIAS, vec![config.hidden]),
        (USER_OUT_WEIGHT, vec![config.embed_dim, config.hidden]),
        (USER_OUT_BIAS, vec![config.embed_dim]),
        (ITEMS_WEIGHT, vec![config.catalog, config.embed_dim]),
    ];
    let mut loaded = Vec::with_capacity(expected.len());
    for (name, shape) in expected {
        loaded.push(cur.tensor(name, &shape)?);
    }
    if cur.at != bytes.len() {
        return Err(Error::new("checkpoint has trailing bytes"));
    }
    let mut user_hidden = Linear::from_weights(loaded.remove(0), loaded.remove(0))?;
    let mut user_out = Linear::from_weights(loaded.remove(0), loaded.remove(0))?;
    let mut items = Embedding::from_weights(loaded.remove(0))?;
    if train {
        user_hidden.weight = user_hidden.weight.requires_grad();
        user_hidden.bias = user_hidden.bias.requires_grad();
        user_out.weight = user_out.weight.requires_grad();
        user_out.bias = user_out.bias.requires_grad();
        items.weight = items.weight.requires_grad();
    }
    Ok(Ranker {
        config,
        user_hidden,
        user_out,
        items,
    })
}

fn push_u32(out: &mut Vec<u8>, value: u32) -> Result<(), Error> {
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

fn u32_dim(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::new("checkpoint dimension does not fit in u32"))
}

fn push_tensor(out: &mut Vec<u8>, name: &str, tensor: &Tensor) -> Result<(), Error> {
    if name.len() > MAX_NAME {
        return Err(Error::new("checkpoint tensor name is too long"));
    }
    let values = tensor.to_vec();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(format!(
            "checkpoint refused non-finite values in {name}"
        )));
    }
    push_u32(out, name.len() as u32)?;
    out.extend_from_slice(name.as_bytes());
    push_u32(out, u32_dim(tensor.shape().len())?)?;
    for dim in tensor.shape() {
        push_u32(out, u32_dim(*dim)?)?;
    }
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn checked_values(rows: usize, cols: usize, name: &str) -> Result<usize, Error> {
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| Error::new(format!("{name} is too large")))?;
    if count > MAX_VALUES {
        return Err(Error::new(format!(
            "{name} has {count} values, and the checkpoint limit is {MAX_VALUES}"
        )));
    }
    Ok(count)
}

fn partial_path(path: &Path) -> Result<PathBuf, Error> {
    let name = path.file_name().ok_or_else(|| {
        Error::new(format!(
            "checkpoint path {} needs a file name",
            path.display()
        ))
    })?;
    let mut partial = name.to_os_string();
    partial.push(".partial");
    Ok(path.with_file_name(partial))
}

fn io_error(path: &Path, err: std::io::Error) -> Error {
    Error::new(format!("checkpoint {}: {err}", path.display()))
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn u32(&mut self) -> Result<u32, Error> {
        let bytes = self.bytes(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let end = self
            .at
            .checked_add(len)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| Error::new("checkpoint ended early"))?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn tensor(&mut self, expected_name: &str, expected_shape: &[usize]) -> Result<Tensor, Error> {
        let name_len = self.u32()? as usize;
        if name_len > MAX_NAME {
            return Err(Error::new("checkpoint tensor name is too long"));
        }
        let name = std::str::from_utf8(self.bytes(name_len)?)
            .map_err(|_| Error::new("checkpoint tensor name is not utf-8"))?;
        if name != expected_name {
            return Err(Error::new(format!(
                "checkpoint tensor {name} was expected to be {expected_name}"
            )));
        }
        let rank = self.u32()? as usize;
        if rank > MAX_RANK {
            return Err(Error::new(format!(
                "checkpoint tensor {expected_name} rank {rank} is too high"
            )));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(self.u32()? as usize);
        }
        if shape != expected_shape {
            return Err(Error::new(format!(
                "checkpoint tensor {expected_name} has shape {shape:?}, expected {expected_shape:?}"
            )));
        }
        let mut count = 1usize;
        for dim in &shape {
            count = count.checked_mul(*dim).ok_or_else(|| {
                Error::new(format!("checkpoint tensor {expected_name} is too large"))
            })?;
        }
        if count > MAX_VALUES {
            return Err(Error::new(format!(
                "checkpoint tensor {expected_name} exceeds {MAX_VALUES} values"
            )));
        }
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            let raw = self.bytes(4)?;
            let value = f32::from_le_bytes(raw.try_into().expect("4 bytes"));
            if !value.is_finite() {
                return Err(Error::new(format!(
                    "checkpoint tensor {expected_name} contains a non-finite value"
                )));
            }
            values.push(value);
        }
        Tensor::from_vec(values, &shape)
    }
}

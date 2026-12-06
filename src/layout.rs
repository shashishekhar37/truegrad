use crate::Error;

pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

pub(crate) fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        strides[index] = strides[index + 1].saturating_mul(shape[index + 1]);
    }
    strides
}

pub(crate) fn broadcast_shapes(left: &[usize], right: &[usize]) -> Result<Vec<usize>, Error> {
    let rank = left.len().max(right.len());
    let mut out = Vec::with_capacity(rank);
    for dim in 0..rank {
        let left_len = dim_at(left, rank, dim);
        let right_len = dim_at(right, rank, dim);
        if left_len == right_len || left_len == 1 || right_len == 1 {
            out.push(left_len.max(right_len));
        } else {
            return Err(Error::new(format!(
                "cannot broadcast shapes {left:?} and {right:?}"
            )));
        }
    }
    Ok(out)
}

fn dim_at(shape: &[usize], rank: usize, dim: usize) -> usize {
    if dim < rank - shape.len() {
        1
    } else {
        shape[dim - (rank - shape.len())]
    }
}

/// Stride of `shape` aligned onto `out_shape`. A broadcast axis has stride 0.
pub(crate) fn broadcast_strides(shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let strides = contiguous_strides(shape);
    let pad = out_shape.len() - shape.len();
    let mut mapped = vec![0usize; out_shape.len()];
    for dim in 0..out_shape.len() {
        if dim < pad {
            continue;
        }
        let src = dim - pad;
        if shape[src] != 1 || out_shape[dim] == 1 {
            mapped[dim] = strides[src];
        }
    }
    mapped
}

/// Calls `row(out_start, src_base, src_stride)` once per run of the last
/// output dimension, in increasing output order. `src_base` is the offset of
/// the run's first element in the source; `src_stride` is 0 on a broadcast axis.
fn for_each_row(out_shape: &[usize], mapped: &[usize], mut row: impl FnMut(usize, usize, usize)) {
    let total = numel(out_shape);
    if total == 0 {
        return;
    }
    let rank = out_shape.len();
    if rank == 0 {
        row(0, 0, 0);
        return;
    }
    let inner = out_shape[rank - 1];
    let inner_stride = mapped[rank - 1];
    let mut coord = vec![0usize; rank - 1];
    let mut base = 0usize;
    let mut out_start = 0usize;
    loop {
        row(out_start, base, inner_stride);
        out_start += inner;
        let mut dim = rank - 1;
        loop {
            if dim == 0 {
                return;
            }
            dim -= 1;
            coord[dim] += 1;
            base += mapped[dim];
            if coord[dim] < out_shape[dim] {
                break;
            }
            base -= mapped[dim] * coord[dim];
            coord[dim] = 0;
        }
    }
}

pub(crate) fn expand(data: &[f32], shape: &[usize], out_shape: &[usize]) -> Vec<f32> {
    if shape == out_shape {
        return data.to_vec();
    }
    let mapped = broadcast_strides(shape, out_shape);
    let inner = out_shape.last().copied().unwrap_or(1);
    let mut out = Vec::with_capacity(numel(out_shape));
    for_each_row(out_shape, &mapped, |_, base, stride| match stride {
        0 => out.extend(std::iter::repeat_n(data[base], inner)),
        1 => out.extend_from_slice(&data[base..base + inner]),
        _ => out.extend((0..inner).map(|col| data[base + col * stride])),
    });
    out
}

/// Sum `grad` (shaped `from`) down to `to`, which is `from` with broadcast axes removed.
///
/// Elements are added in increasing index order of `grad`.
pub(crate) fn reduce_to(grad: &[f32], from: &[usize], to: &[usize]) -> Vec<f32> {
    if from == to {
        return grad.to_vec();
    }
    let mut out = vec![0.0; numel(to)];
    let mapped = broadcast_strides(to, from);
    let inner = from.last().copied().unwrap_or(1);
    for_each_row(from, &mapped, |start, base, stride| {
        let run = &grad[start..start + inner];
        match stride {
            0 => {
                let slot = &mut out[base];
                for value in run {
                    *slot += *value;
                }
            }
            _ => {
                for (col, value) in run.iter().enumerate() {
                    out[base + col * stride] += *value;
                }
            }
        }
    });
    out
}

pub(crate) fn as_index(value: f32, limit: usize, what: &str) -> Result<usize, Error> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
        return Err(Error::new(format!(
            "{what} index {value} is not a whole number"
        )));
    }
    let index = value as usize;
    if index >= limit {
        return Err(Error::new(format!(
            "{what} index {index} is outside 0..{limit}"
        )));
    }
    Ok(index)
}

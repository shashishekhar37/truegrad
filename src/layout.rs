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

pub(crate) fn offset_at(index: usize, out_shape: &[usize], mapped: &[usize]) -> usize {
    if out_shape.is_empty() {
        return 0;
    }
    let strides = contiguous_strides(out_shape);
    let mut rest = index;
    let mut offset = 0usize;
    for dim in 0..out_shape.len() {
        let coord = rest / strides[dim];
        rest %= strides[dim];
        offset += coord * mapped[dim];
    }
    offset
}

pub(crate) fn expand(data: &[f32], shape: &[usize], out_shape: &[usize]) -> Vec<f32> {
    let mapped = broadcast_strides(shape, out_shape);
    let mut out = vec![0.0; numel(out_shape)];
    for index in 0..out.len() {
        out[index] = data[offset_at(index, out_shape, &mapped)];
    }
    out
}

/// Sum `grad` (shaped `from`) down to `to`, which is `from` with broadcast axes removed.
#[allow(clippy::needless_range_loop)]
pub(crate) fn reduce_to(grad: &[f32], from: &[usize], to: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0; numel(to)];
    let to_strides = contiguous_strides(to);
    let pad = from.len() - to.len();
    let from_strides = contiguous_strides(from);
    for index in 0..grad.len() {
        let mut rest = index;
        let mut offset = 0usize;
        for dim in 0..from.len() {
            let coord = rest / from_strides[dim];
            rest %= from_strides[dim];
            if dim < pad {
                continue;
            }
            let dst = dim - pad;
            if to[dst] != 1 {
                offset += coord * to_strides[dst];
            }
        }
        out[offset] += grad[index];
    }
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

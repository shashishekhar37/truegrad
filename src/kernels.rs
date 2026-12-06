//! Dense f32 kernels.
//!
//! Every output element is `0.0 + a[0]*b[0] + a[1]*b[1] + ...`, added in
//! increasing order of the contracted index, the same order as the textbook
//! triple loop. The speed comes from register tiling, not from reordering
//! the sum, so a score computed by this crate does not change from one
//! release to the next when the kernel gets faster.

/// Rows of the output held in registers at once.
const MR: usize = 4;
/// Columns of the output held in registers at once.
const NR: usize = 8;

/// `out[m, n] = a[m, k] @ b[k, n]`. `out` is overwritten.
pub(crate) fn gemm_nn(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }
    let full_cols = n - n % NR;
    let mut row = 0;
    while row + MR <= m {
        let mut col = 0;
        while col < full_cols {
            let acc = tile::<MR>(a, row, k, b, n, col);
            for (r, values) in acc.iter().enumerate() {
                let start = (row + r) * n + col;
                out[start..start + NR].copy_from_slice(values);
            }
            col += NR;
        }
        row += MR;
    }
    while row < m {
        let mut col = 0;
        while col < full_cols {
            let acc = tile::<1>(a, row, k, b, n, col);
            out[row * n + col..row * n + col + NR].copy_from_slice(&acc[0]);
            col += NR;
        }
        row += 1;
    }
    if full_cols == n {
        return;
    }
    // The last `n - full_cols` (< NR) columns: copy them into a zero-padded
    // panel one tile wide and run the same tile. The padding columns are
    // separate sums, so they cannot change a real one, and are not stored.
    let width = n - full_cols;
    let mut panel = vec![0.0f32; k * NR];
    for p in 0..k {
        panel[p * NR..p * NR + width].copy_from_slice(&b[p * n + full_cols..(p + 1) * n]);
    }
    for_row_blocks(m, |row, rows| {
        let block = tile_rows(a, row, rows, k, &panel, NR, 0);
        store(out, n, row, rows, full_cols, width, &block);
    });
}

/// Calls `f(first_row, rows)` for blocks of `MR` rows, then single rows.
#[inline(always)]
fn for_row_blocks(m: usize, mut f: impl FnMut(usize, usize)) {
    let mut row = 0;
    while row + MR <= m {
        f(row, MR);
        row += MR;
    }
    while row < m {
        f(row, 1);
        row += 1;
    }
}

/// `rows` (`MR` or 1) rows of `a` against `NR` columns of `b` starting at `col`.
#[inline(always)]
fn tile_rows(
    a: &[f32],
    row: usize,
    rows: usize,
    k: usize,
    b: &[f32],
    b_stride: usize,
    col: usize,
) -> [[f32; NR]; MR] {
    let mut block = [[0.0f32; NR]; MR];
    if rows == MR {
        block = tile::<MR>(a, row, k, b, b_stride, col);
    } else {
        block[0] = tile::<1>(a, row, k, b, b_stride, col)[0];
    }
    block
}

/// One `R x NR` block of the output, accumulated in registers. Each entry
/// is `0.0 + a[r][0] * b[0][c] + a[r][1] * b[1][c] + ...` in that order.
#[inline(always)]
fn tile<const R: usize>(
    a: &[f32],
    row: usize,
    k: usize,
    b: &[f32],
    b_stride: usize,
    col: usize,
) -> [[f32; NR]; R] {
    let mut acc = [[0.0f32; NR]; R];
    let a_rows: [&[f32]; R] = std::array::from_fn(|r| &a[(row + r) * k..(row + r + 1) * k]);
    for p in 0..k {
        let b_row: &[f32; NR] = b[p * b_stride + col..p * b_stride + col + NR]
            .try_into()
            .expect("tile width");
        for r in 0..R {
            let scale = a_rows[r][p];
            for c in 0..NR {
                acc[r][c] += scale * b_row[c];
            }
        }
    }
    acc
}

fn store(
    out: &mut [f32],
    n: usize,
    row: usize,
    rows: usize,
    col: usize,
    width: usize,
    block: &[[f32; NR]; MR],
) {
    for (r, values) in block.iter().take(rows).enumerate() {
        let start = (row + r) * n + col;
        out[start..start + width].copy_from_slice(&values[..width]);
    }
}

/// Below this many rows of `a`, [`gemm_nt`] reads `b` in place; at or above
/// it, transposing `b` once and running the vectorized [`gemm_nn`] is faster.
const NT_DIRECT_MAX_ROWS: usize = 4;

/// `out[m, n] = a[m, k] @ b[n, k]^T`, without the caller transposing `b`.
/// Same summation order as [`gemm_nn`] on the transposed `b`.
pub(crate) fn gemm_nt(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(out.len(), m * n);
    if m >= NT_DIRECT_MAX_ROWS {
        let b_t = transpose(b, n, k);
        gemm_nn(a, &b_t, out, m, k, n);
        return;
    }
    // A few rows against many columns: every column is an independent sum,
    // so NR of them run side by side while each stays in `p` order.
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let out_row = &mut out[i * n..(i + 1) * n];
        let mut col = 0;
        while col + NR <= n {
            let b_rows: [&[f32]; NR] =
                std::array::from_fn(|c| &b[(col + c) * k..(col + c + 1) * k]);
            let mut acc = [0.0f32; NR];
            for (p, scale) in a_row.iter().enumerate() {
                for c in 0..NR {
                    acc[c] += scale * b_rows[c][p];
                }
            }
            out_row[col..col + NR].copy_from_slice(&acc);
            col += NR;
        }
        for (c, slot) in out_row.iter_mut().enumerate().skip(col) {
            let b_row = &b[c * k..(c + 1) * k];
            let mut sum = 0.0f32;
            for (x, y) in a_row.iter().zip(b_row) {
                sum += x * y;
            }
            *slot = sum;
        }
    }
}

/// Row-major `[rows, cols]` to `[cols, rows]`.
pub(crate) fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(values.len(), rows * cols);
    let mut out = vec![0.0; values.len()];
    const BLOCK: usize = 16;
    for r0 in (0..rows).step_by(BLOCK) {
        for c0 in (0..cols).step_by(BLOCK) {
            for r in r0..(r0 + BLOCK).min(rows) {
                for c in c0..(c0 + BLOCK).min(cols) {
                    out[c * rows + r] = values[r * cols + c];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{gemm_nn, gemm_nt, transpose};

    fn naive(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                out[i * n + j] = sum;
            }
        }
        out
    }

    fn values(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state % 2000) as f32 / 997.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn tiled_gemm_is_bit_identical_to_the_triple_loop() {
        for &(m, k, n) in &[
            (1, 1, 1),
            (1, 7, 3),
            (3, 5, 9),
            (4, 8, 8),
            (5, 13, 17),
            (9, 64, 33),
            (64, 64, 100),
            (2, 0, 3),
        ] {
            let a = values(m * k, (m * 31 + k) as u32);
            let b = values(k * n, (n * 17 + k) as u32);
            let mut out = vec![f32::NAN; m * n];
            gemm_nn(&a, &b, &mut out, m, k, n);
            let want = naive(&a, &b, m, k, n);
            let same = out
                .iter()
                .zip(&want)
                .all(|(got, want)| got.to_bits() == want.to_bits());
            assert!(same, "gemm {m}x{k}x{n} differs from the triple loop");
        }
    }

    #[test]
    fn gemm_nt_is_bit_identical_to_the_triple_loop() {
        for &(m, k, n) in &[
            (1, 64, 500),
            (2, 7, 9),
            (3, 5, 17),
            (4, 8, 8),
            (9, 13, 21),
            (1, 0, 3),
        ] {
            let a = values(m * k, (m * 13 + k) as u32);
            let b = values(n * k, (n * 7 + k) as u32);
            let b_t = transpose(&b, n, k);
            let mut out = vec![f32::NAN; m * n];
            gemm_nt(&a, &b, &mut out, m, k, n);
            let want = naive(&a, &b_t, m, k, n);
            let same = out
                .iter()
                .zip(&want)
                .all(|(got, want)| got.to_bits() == want.to_bits());
            assert!(same, "gemm_nt {m}x{k}x{n} differs from the triple loop");
        }
    }

    #[test]
    fn transpose_round_trips() {
        let a = values(37 * 19, 5);
        let t = transpose(&a, 37, 19);
        assert_eq!(t[3 * 37 + 2], a[2 * 19 + 3]);
        assert_eq!(transpose(&t, 19, 37), a);
    }
}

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
    if k == 0 {
        out.fill(0.0);
        return;
    }
    let full_cols = n - n % NR;
    let mut row = 0;
    while row + MR <= m {
        let mut col = 0;
        while col < full_cols {
            tile::<MR>(a, b, out, row, col, k, n);
            col += NR;
        }
        edge_cols(a, b, out, row, MR, full_cols, k, n);
        row += MR;
    }
    while row < m {
        let mut col = 0;
        while col < full_cols {
            tile::<1>(a, b, out, row, col, k, n);
            col += NR;
        }
        edge_cols(a, b, out, row, 1, full_cols, k, n);
        row += 1;
    }
}

/// One `R x NR` block of the output, accumulated in registers.
#[inline(always)]
fn tile<const R: usize>(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    row: usize,
    col: usize,
    k: usize,
    n: usize,
) {
    let mut acc = [[0.0f32; NR]; R];
    let a_rows: [&[f32]; R] = std::array::from_fn(|r| &a[(row + r) * k..(row + r + 1) * k]);
    for p in 0..k {
        let b_row: &[f32; NR] = b[p * n + col..p * n + col + NR]
            .try_into()
            .expect("tile width");
        for r in 0..R {
            let scale = a_rows[r][p];
            for c in 0..NR {
                acc[r][c] += scale * b_row[c];
            }
        }
    }
    for (r, values) in acc.iter().enumerate() {
        let start = (row + r) * n + col;
        out[start..start + NR].copy_from_slice(values);
    }
}

/// The columns past the last full tile, one output at a time.
#[allow(clippy::too_many_arguments)]
fn edge_cols(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    row: usize,
    rows: usize,
    from: usize,
    k: usize,
    n: usize,
) {
    for r in row..row + rows {
        let a_row = &a[r * k..(r + 1) * k];
        for c in from..n {
            let mut sum = 0.0f32;
            for (p, value) in a_row.iter().enumerate() {
                sum += value * b[p * n + c];
            }
            out[r * n + c] = sum;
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
    use super::{gemm_nn, transpose};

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
    fn transpose_round_trips() {
        let a = values(37 * 19, 5);
        let t = transpose(&a, 37, 19);
        assert_eq!(t[3 * 37 + 2], a[2 * 19 + 3]);
        assert_eq!(transpose(&t, 19, 37), a);
    }
}

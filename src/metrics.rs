//! Ranking metrics for a slate.
//!
//! Scores and relevance are row-major `[batch, slate]`. Relevance is graded
//! and non-negative. A value above zero is a hit for precision, recall, MAP,
//! and MRR. NDCG uses `2^relevance - 1`, and relevance above 16 is rejected
//! so the gain stays finite.

use crate::Error;

/// NDCG at `k`, averaged over rows. A row with no relevance contributes 0.
pub fn ndcg_at_k(scores: &[f32], relevance: &[f32], slate: usize, k: usize) -> Result<f32, Error> {
    reduce(scores, relevance, slate, k, |order, rel, cutoff| {
        let dcg = discounted_gain(order, rel, cutoff);
        let mut ideal: Vec<usize> = (0..rel.len()).collect();
        ideal.sort_by(|&left, &right| rel[right].total_cmp(&rel[left]).then(left.cmp(&right)));
        let idcg = discounted_gain(&ideal, rel, cutoff);
        if idcg == 0.0 {
            0.0
        } else {
            dcg / idcg
        }
    })
}

/// Mean average precision at `k`.
pub fn mean_average_precision(
    scores: &[f32],
    relevance: &[f32],
    slate: usize,
    k: usize,
) -> Result<f32, Error> {
    reduce(scores, relevance, slate, k, |order, rel, cutoff| {
        let total = rel.iter().filter(|value| **value > 0.0).count();
        if total == 0 {
            return 0.0;
        }
        let mut hits = 0.0;
        let mut sum = 0.0;
        for (rank, index) in order.iter().take(cutoff).enumerate() {
            if rel[*index] > 0.0 {
                hits += 1.0;
                sum += hits / (rank + 1) as f32;
            }
        }
        sum / total as f32
    })
}

/// Mean reciprocal rank of the first hit. `k` limits how far down the list a
/// hit still counts.
pub fn mrr(scores: &[f32], relevance: &[f32], slate: usize, k: usize) -> Result<f32, Error> {
    reduce(scores, relevance, slate, k, |order, rel, cutoff| {
        for (rank, index) in order.iter().take(cutoff).enumerate() {
            if rel[*index] > 0.0 {
                return 1.0 / (rank + 1) as f32;
            }
        }
        0.0
    })
}

/// Hits in the top `k`, divided by the number of positions considered.
pub fn precision_at_k(
    scores: &[f32],
    relevance: &[f32],
    slate: usize,
    k: usize,
) -> Result<f32, Error> {
    reduce(scores, relevance, slate, k, |order, rel, cutoff| {
        let hits = order
            .iter()
            .take(cutoff)
            .filter(|index| rel[**index] > 0.0)
            .count();
        hits as f32 / cutoff as f32
    })
}

/// Hits in the top `k`, divided by the number of relevant titles in the row.
/// A row with no relevant titles contributes 0.
pub fn recall_at_k(
    scores: &[f32],
    relevance: &[f32],
    slate: usize,
    k: usize,
) -> Result<f32, Error> {
    reduce(scores, relevance, slate, k, |order, rel, cutoff| {
        let total = rel.iter().filter(|value| **value > 0.0).count();
        if total == 0 {
            return 0.0;
        }
        let hits = order
            .iter()
            .take(cutoff)
            .filter(|index| rel[**index] > 0.0)
            .count();
        hits as f32 / total as f32
    })
}

fn reduce(
    scores: &[f32],
    relevance: &[f32],
    slate: usize,
    k: usize,
    row_metric: impl Fn(&[usize], &[f32], usize) -> f32,
) -> Result<f32, Error> {
    if slate == 0 || k == 0 {
        return Err(Error::new("ranking metrics need a slate and k above zero"));
    }
    if scores.len() != relevance.len() || scores.is_empty() || scores.len() % slate != 0 {
        return Err(Error::new(
            "scores and relevance must be non-empty and share a [batch, slate] layout",
        ));
    }
    if relevance
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(Error::new("relevance must be finite and >= 0"));
    }
    if relevance.iter().any(|value| *value > 16.0) {
        return Err(Error::new(
            "relevance must be <= 16 so NDCG gain stays finite",
        ));
    }
    if scores.iter().any(|value| !value.is_finite()) {
        return Err(Error::new("ranking scores must be finite"));
    }
    let cutoff = k.min(slate);
    let rows = scores.len() / slate;
    let mut total = 0.0;
    for row in 0..rows {
        let start = row * slate;
        let row_scores = &scores[start..start + slate];
        let row_rel = &relevance[start..start + slate];
        let mut order: Vec<usize> = (0..slate).collect();
        order.sort_by(|&left, &right| {
            row_scores[right]
                .total_cmp(&row_scores[left])
                .then(left.cmp(&right))
        });
        total += row_metric(&order, row_rel, cutoff);
    }
    Ok(total / rows as f32)
}

fn discounted_gain(order: &[usize], relevance: &[f32], cutoff: usize) -> f32 {
    let mut gain = 0.0;
    for (rank, index) in order.iter().take(cutoff).enumerate() {
        let rel = relevance[*index];
        gain += (libm::powf(2.0, rel) - 1.0) / libm::log2f((rank + 2) as f32);
    }
    gain
}

#[cfg(test)]
mod tests {
    use super::{mean_average_precision, mrr, ndcg_at_k, precision_at_k, recall_at_k};

    #[test]
    fn hand_checked_slate() {
        let scores = [3.0, 1.0, 2.0];
        let relevance = [0.0, 1.0, 0.0];
        let ndcg = ndcg_at_k(&scores, &relevance, 3, 3).unwrap();
        assert!((ndcg - 0.5).abs() < 1e-6, "{ndcg}");
        let map = mean_average_precision(&scores, &relevance, 3, 3).unwrap();
        assert!((map - 1.0 / 3.0).abs() < 1e-6, "{map}");
        let reciprocal = mrr(&scores, &relevance, 3, 3).unwrap();
        assert!((reciprocal - 1.0 / 3.0).abs() < 1e-6, "{reciprocal}");
        assert_eq!(precision_at_k(&scores, &relevance, 3, 1).unwrap(), 0.0);
        assert_eq!(recall_at_k(&scores, &relevance, 3, 1).unwrap(), 0.0);
        let precision = precision_at_k(&scores, &relevance, 3, 3).unwrap();
        assert!((precision - 1.0 / 3.0).abs() < 1e-6, "{precision}");
        assert_eq!(recall_at_k(&scores, &relevance, 3, 3).unwrap(), 1.0);
    }
}

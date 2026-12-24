//! Out-of-bag predictions and scores.

use super::aggregation::argmax;

/// Accumulates each row's predictions from the members that never drew it.
pub struct OobTotals {
    sum: Vec<Vec<f64>>,
    members: Vec<usize>,
}

impl OobTotals {
    pub fn new(n: usize, width: usize) -> Self {
        Self {
            sum: vec![vec![0.0; width]; n],
            members: vec![0; n],
        }
    }

    /// Add one member's outputs for its out-of-bag `rows`.
    pub fn add(&mut self, rows: &[usize], outputs: &[Vec<f64>]) {
        for (&r, out) in rows.iter().zip(outputs) {
            for (t, v) in self.sum[r].iter_mut().zip(out) {
                *t += v;
            }
            self.members[r] += 1;
        }
    }

    /// Mean output per row; `None` for a row that no member left out.
    pub fn finish(self) -> Vec<Option<Vec<f64>>> {
        self.sum
            .into_iter()
            .zip(self.members)
            .map(|(sum, k)| (k > 0).then(|| sum.iter().map(|v| v / k as f64).collect()))
            .collect()
    }
}

/// Out-of-bag score over rows with a target, positive weight and at least one
/// out-of-bag member.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum OobScore {
    Regression {
        rmse: f64,
        /// `None` when the scored targets are constant.
        r2: Option<f64>,
        rows: usize,
    },
    Classification {
        log_loss: f64,
        accuracy: f64,
        rows: usize,
    },
}

pub fn score(
    predictions: &[Option<Vec<f64>>],
    y: &[Option<f64>],
    w: &[f64],
    classification: bool,
) -> Option<OobScore> {
    let used: Vec<(&[f64], f64, f64)> = predictions
        .iter()
        .zip(y)
        .zip(w)
        .filter_map(|((p, y), &w)| {
            let (p, y) = (p.as_deref()?, (*y)?);
            (w > 0.0 && y.is_finite()).then_some((p, y, w))
        })
        .collect();
    let total: f64 = used.iter().map(|u| u.2).sum();
    if used.is_empty() {
        return None;
    }
    let rows = used.len();
    let average = |f: &dyn Fn(&(&[f64], f64, f64)) -> f64| {
        used.iter().map(|u| f(u) * u.2).sum::<f64>() / total
    };
    Some(if classification {
        OobScore::Classification {
            log_loss: average(&|(p, y, _)| -p[*y as usize].clamp(1e-15, 1.0 - 1e-15).ln()),
            accuracy: average(&|(p, y, _)| f64::from(argmax(p) == *y as usize)),
            rows,
        }
    } else {
        let mse = average(&|(p, y, _)| (p[0] - y).powi(2));
        let mean = average(&|(_, y, _)| *y);
        let var = average(&|(_, y, _)| (y - mean).powi(2));
        OobScore::Regression {
            rmse: mse.sqrt(),
            r2: (var > 0.0).then(|| 1.0 - mse / var),
            rows,
        }
    })
}

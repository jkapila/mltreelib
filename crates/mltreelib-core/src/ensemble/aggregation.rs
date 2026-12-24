//! Combining member outputs. Sums run in member order, then divide, so a
//! hand-built bag reproduces the result bit for bit.

/// Uniform mean over members of one value per row.
pub fn mean(members: &[Vec<f64>]) -> Vec<f64> {
    let n = members.first().map_or(0, Vec::len);
    let mut total = vec![0.0; n];
    for member in members {
        for (t, v) in total.iter_mut().zip(member) {
            *t += v;
        }
    }
    total.iter().map(|t| t / members.len() as f64).collect()
}

/// Uniform mean over members of one class distribution per row.
pub fn mean_proba(members: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let mut total = members.first().cloned().unwrap_or_default();
    for member in members.iter().skip(1) {
        for (t, row) in total.iter_mut().zip(member) {
            for (t, v) in t.iter_mut().zip(row) {
                *t += v;
            }
        }
    }
    for row in &mut total {
        row.iter_mut().for_each(|v| *v /= members.len() as f64);
    }
    total
}

/// Largest value's index; an exact tie goes to the higher index, so a binary
/// probability of 0.5 is class 1, as in `ModelTree`.
pub fn argmax(values: &[f64]) -> usize {
    (0..values.len())
        .max_by(|&a, &b| values[a].total_cmp(&values[b]))
        .unwrap_or(0)
}

/// Plurality vote per row over each member's most probable class. A tied vote
/// goes to the tied class with the higher mean probability.
pub fn plurality(members: &[Vec<Vec<f64>>]) -> Vec<usize> {
    let mean = mean_proba(members);
    mean.iter()
        .enumerate()
        .map(|(row, probs)| {
            let mut votes = vec![0usize; probs.len()];
            for member in members {
                votes[argmax(&member[row])] += 1;
            }
            (0..votes.len())
                .max_by(|&a, &b| votes[a].cmp(&votes[b]).then(probs[a].total_cmp(&probs[b])))
                .unwrap_or(0)
        })
        .collect()
}

//! Row sampling for ensemble members.

use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// `m` rows drawn from `0..n` with replacement, in draw order. A row drawn
/// twice appears twice.
pub fn bootstrap(n: usize, m: usize, seed: u64) -> Vec<usize> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..m).map(|_| rng.gen_range(0..n as u64) as usize).collect()
}

/// `m` distinct rows from `0..n`, in ascending order (all rows when `m >= n`,
/// so a full sample is the training data unchanged).
pub fn subsample(n: usize, m: usize, seed: u64) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..n).collect();
    if m < n {
        rows.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
        rows.truncate(m);
        rows.sort_unstable();
    }
    rows
}

/// In-bag count per row. A row is out-of-bag when its count is 0.
pub fn counts(rows: &[usize], n: usize) -> Vec<u32> {
    let mut out = vec![0; n];
    for &r in rows {
        out[r] += 1;
    }
    out
}

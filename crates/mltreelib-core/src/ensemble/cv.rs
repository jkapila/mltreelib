//! Cross-validation splits with stable fold identity (needed by stacking,
//! Spec 30). Same block sizes as `mltreelib.data.kfold`; the shuffle stream
//! differs, so the two do not produce the same folds for the same seed.

use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..n).collect();
    rows.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    rows
}

/// The test fold (`0..k`) of every row: a seeded shuffle cut into `k` blocks
/// whose sizes differ by at most one.
pub fn kfold(n: usize, k: usize, seed: u64) -> Result<Vec<usize>, String> {
    if k < 2 || k > n {
        return Err(format!("k must be between 2 and {n} rows, got {k}"));
    }
    let mut fold = vec![0; n];
    for (position, row) in shuffled(n, seed).into_iter().enumerate() {
        // The first n % k folds hold one extra row.
        let (size, extra) = (n / k, n % k);
        let long = extra * (size + 1);
        fold[row] = if position < long {
            position / (size + 1)
        } else {
            extra + (position - long) / size
        };
    }
    Ok(fold)
}

/// One fold per row.
pub fn leave_one_out(n: usize) -> Result<Vec<usize>, String> {
    if n < 2 {
        return Err("leave-one-out needs at least 2 rows".into());
    }
    Ok((0..n).collect())
}

/// `repeats` independent `(train, test)` splits, rows ascending.
pub fn monte_carlo(
    n: usize,
    test_fraction: f64,
    repeats: usize,
    seed: u64,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>, String> {
    let test = (n as f64 * test_fraction).round() as usize;
    if test == 0 || test >= n {
        return Err("test_fraction must leave at least one train and one test row".into());
    }
    Ok((0..repeats)
        .map(|r| {
            let mut rows = shuffled(n, super::derive_seed(seed, r, 0));
            let mut train = rows.split_off(test);
            train.sort_unstable();
            rows.sort_unstable();
            (train, rows)
        })
        .collect())
}

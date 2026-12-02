use mltreelib_core::rules::cf_to_z;

#[test]
fn cf_to_z_is_monotone_decreasing_and_matches_c45() {
    let cfs = [0.001, 0.01, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9];
    for w in cfs.windows(2) {
        assert!(cf_to_z(w[0]) > cf_to_z(w[1]), "z must fall as CF rises");
    }
    assert!((cf_to_z(0.25) - 0.6744897502).abs() < 1e-6);
    assert!(cf_to_z(0.5).abs() < 1e-9);
}

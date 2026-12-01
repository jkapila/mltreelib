use mltreelib_core::cluster::UnsupervisedProximityForest;

#[test]
fn test_unsupervised_random_forest_two_blobs() {
    let mut data: Vec<Vec<f64>> = Vec::new();
    // Blob 1 around (0, 0)
    for i in 0..20 {
        let offset = (i as f64) * 0.05;
        data.push(vec![0.0 + offset, 0.0 - offset]);
    }
    // Blob 2 around (20, 20)
    for i in 0..20 {
        let offset = (i as f64) * 0.05;
        data.push(vec![20.0 + offset, 20.0 - offset]);
    }
    // Outlier point
    data.push(vec![100.0, 100.0]);

    let mut urf = UnsupervisedProximityForest::new(30, 6, 2, 42);
    urf.fit(&data, 2);

    assert_eq!(urf.proximity_matrix.len(), data.len());
    assert_eq!(urf.proximity_matrix[0].len(), data.len());

    // Diagonal elements of proximity matrix must be 1.0 (a point shares leaf with itself)
    for i in 0..data.len() {
        assert!(
            (urf.proximity_matrix[i][i] - 1.0).abs() < 1e-6,
            "Self-proximity should be 1.0"
        );
    }

    // Proximity between points within Blob 1 should be much higher than between Blob 1 and Blob 2
    let within_blob1 = urf.proximity_matrix[0][1];
    let across_blobs = urf.proximity_matrix[0][25];
    assert!(
        within_blob1 >= across_blobs,
        "Within blob proximity {} should be >= cross blob proximity {}",
        within_blob1,
        across_blobs
    );

    // Cluster labels should have length N and target 2 clusters
    assert_eq!(urf.cluster_labels.len(), data.len());
    let mut unique_labels = urf.cluster_labels.clone();
    unique_labels.sort();
    unique_labels.dedup();
    assert_eq!(unique_labels.len(), 2);

    // Points in Blob 1 should mostly share the same cluster label
    let label_blob1 = urf.cluster_labels[0];
    let mut count_same = 0;
    for &l in &urf.cluster_labels[0..20] {
        if l == label_blob1 {
            count_same += 1;
        }
    }
    assert!(count_same >= 16, "Most points in blob 1 should share cluster label");

    // Outlier score test: outlier at (100, 100) should have low total proximity / high outlier score
    let outlier_idx = data.len() - 1;
    let outlier_score = urf.outlier_scores[outlier_idx];
    let normal_score = urf.outlier_scores[0];
    assert!(
        outlier_score >= normal_score,
        "Outlier score {} should be >= normal score {}",
        outlier_score,
        normal_score
    );

    // Pairwise distance matrix check
    let dist_matrix = urf.pairwise_distances();
    assert_eq!(dist_matrix.len(), data.len());
    assert!((dist_matrix[0][0] - 0.0).abs() < 1e-6);
    assert_eq!(urf.distances(&data), dist_matrix);

    let query = [vec![0.25, -0.27], vec![20.23, 19.71]];
    let expected_labels: Vec<_> = urf
        .distances(&query)
        .iter()
        .map(|row| {
            let (closest, _) = row
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap();
            urf.cluster_labels[closest]
        })
        .collect();
    assert_eq!(urf.predict(&query), expected_labels);
}

#[test]
fn test_urf_snapshot_round_trip_and_rejects_bad_encoding() {
    let data: Vec<Vec<f64>> = (0..12).map(|i| vec![i as f64, (i % 3) as f64]).collect();
    let mut model = UnsupervisedProximityForest::new(4, 4, 2, 42);
    model.fit(&data, 2);
    let snapshot = model.to_json().unwrap();
    let restored = UnsupervisedProximityForest::from_json(&snapshot).unwrap();
    assert_eq!(restored.cluster_labels, model.cluster_labels);
    let mut broken: serde_json::Value = serde_json::from_str(&snapshot).unwrap();
    broken["model"]["training_encodings"][0][0] = serde_json::json!(999999);
    assert!(UnsupervisedProximityForest::from_json(&broken.to_string()).is_err());
}

/// Two Gaussian blobs 8 sigma apart plus one far outlier (last row).
fn blobs_with_outlier() -> Vec<Vec<f64>> {
    let mut s: u64 = 7;
    let mut u = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((s >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    };
    let mut data = Vec::new();
    for i in 0..200 {
        let c = if i < 100 { 0.0 } else { 8.0 };
        data.push(
            (0..3)
                .map(|_| {
                    let (a, b) = (u(), u());
                    c + (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
                })
                .collect(),
        );
    }
    data.push(vec![40.0, 40.0, 40.0]);
    data
}

#[test]
fn urf_separates_gaussian_blobs_and_flags_outlier() {
    let data = blobs_with_outlier();
    let mut urf = UnsupervisedProximityForest::new(50, 6, 4, 42);
    urf.fit(&data, 3);
    let p = &urf.proximity_matrix;
    let (mut w, mut nw, mut b, mut nb) = (0.0, 0, 0.0, 0);
    for i in 0..200 {
        for j in (i + 1)..200 {
            if (i < 100) == (j < 100) {
                w += p[i][j];
                nw += 1;
            } else {
                b += p[i][j];
                nb += 1;
            }
        }
    }
    let (w, b) = (w / nw as f64, b / nb as f64);
    println!("within {w} between {b}");
    assert!(b < 0.5 * w, "between {b} should be < 0.5 * within {w}");

    // purity of the two big clusters against the blobs
    let mut hit = 0;
    for blob in 0..2 {
        let mut counts = std::collections::HashMap::new();
        for i in (blob * 100)..(blob * 100 + 100) {
            *counts.entry(urf.cluster_labels[i]).or_insert(0) += 1;
        }
        hit += counts.values().max().unwrap();
    }
    assert!(hit as f64 / 200.0 >= 0.95, "purity {hit}/200");

    let s = &urf.outlier_scores;
    let top = (0..s.len()).max_by(|&a, &c| s[a].partial_cmp(&s[c]).unwrap()).unwrap();
    assert_eq!(top, 200, "planted outlier should score highest");
    assert!(s.iter().any(|&v| v != s[0]));
}

#[test]
fn urf_is_deterministic_per_seed() {
    let data = blobs_with_outlier();
    let fit = |seed| {
        let mut m = UnsupervisedProximityForest::new(10, 6, 4, seed);
        m.fit(&data, 2);
        m
    };
    let (a, b, c) = (fit(1), fit(1), fit(2));
    assert_eq!(a.proximity_matrix, b.proximity_matrix);
    assert_eq!(a.outlier_scores, b.outlier_scores);
    assert_ne!(a.proximity_matrix, c.proximity_matrix);
}

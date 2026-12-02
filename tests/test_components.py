"""Tests for ComponentModel and unified ModelReport."""

import pytest
from mltreelib.components import ComponentModel
from mltreelib.report import ModelReport


def test_pca_component_model_lifecycle(tmp_path):
    # Linear dataset with small noise
    data = [
        [float(i), 2.0 * float(i) + 0.1 * (i % 3), 0.5 * float(i)]
        for i in range(50)
    ]

    model = ComponentModel(kind="pca", n_components=2, standardize=True)
    assert model.config()["kind"] == "pca"
    assert model.config()["n_components"] == 2

    # Verify absence of set_params
    assert not hasattr(model, "set_params")

    # Fit and transform
    model.fit(data)
    scores = model.transform(data)
    assert len(scores) == 50
    assert len(scores[0]) == 2

    # Direct properties
    comps = model.components_
    assert len(comps) == 2
    assert len(comps[0]) == 3

    ev = model.explained_variance_
    evr = model.explained_variance_ratio_
    assert ev is not None and len(ev) == 2
    assert evr is not None and len(evr) == 2
    assert sum(evr) > 0.95

    # Inverse transform and reconstruct
    reconstructed = model.reconstruct(data)
    assert len(reconstructed) == 50
    inv = model.inverse_transform(scores)
    assert len(inv) == 50

    # Reconstruction errors
    errs = model.score_samples(data)
    assert len(errs) == 50
    assert sum(errs) / 50.0 < 0.1

    # Report
    rep = model.report
    assert isinstance(rep, ModelReport)
    assert rep.title == "Principal Component Analysis"
    txt = rep.to_text()
    assert "1. OBJECTIVE" in txt
    assert "2. LEARNER" in txt
    assert "3. CONTROLLER" in txt
    assert "4. DIAGNOSTICS" in txt
    md = rep.to_markdown()
    assert "## 1. Objective" in md
    d = rep.to_dict()
    assert d["objective"]["name"] == "Maximum Variance Subspace Projection"

    # Persistence round trip (JSON)
    json_str = model.to_json()
    loaded_json = ComponentModel.from_json(json_str)
    loaded_scores = loaded_json.transform(data)
    for r1, r2 in zip(scores, loaded_scores):
        for v1, v2 in zip(r1, r2):
            assert abs(v1 - v2) < 1e-6

    # Persistence round trip (File)
    model_path = tmp_path / "pca_model.json"
    model.save(model_path)
    loaded_file = ComponentModel.load(model_path)
    file_scores = loaded_file.transform(data)
    for r1, r2 in zip(scores, file_scores):
        for v1, v2 in zip(r1, r2):
            assert abs(v1 - v2) < 1e-6


def test_svd_component_model():
    data = [[float(i), 3.0 * float(i)] for i in range(1, 30)]
    model = ComponentModel(kind="svd", n_components=1)
    scores = model.fit_transform(data)
    assert len(scores) == 29
    assert len(scores[0]) == 1

    model.reconstruct(data)
    errs = model.score_samples(data)
    assert max(errs) < 1e-6


def test_whitening_component_model():
    data = [
        [float(i) * 0.1, 1.5 * float(i) * 0.1 + (i % 5) * 0.2]
        for i in range(60)
    ]
    model = ComponentModel(kind="whitening", whitening_kind="zca")
    scores = model.fit_transform(data)
    assert len(scores) == 60
    assert len(scores[0]) == 2

    # Invert
    restored = model.inverse_transform(scores)
    for row_orig, row_rest in zip(data, restored):
        for v1, v2 in zip(row_orig, row_rest):
            assert abs(v1 - v2) < 1e-4


def test_fastica_component_model():
    # Two independent mixed signals
    s1 = [1.0 if (i % 8) < 4 else -1.0 for i in range(100)]
    s2 = [(i % 10) / 5.0 - 1.0 for i in range(100)]
    mixed = [[0.7 * s1[i] + 0.3 * s2[i], 0.2 * s1[i] - 0.8 * s2[i]] for i in range(100)]

    model = ComponentModel(kind="ica", n_components=2, seed=42)
    sources = model.fit_transform(mixed)
    assert len(sources) == 100
    assert len(sources[0]) == 2

    model.reconstruct(mixed)
    errs = model.score_samples(mixed)
    assert sum(errs) / 100.0 < 0.1


def test_nmf_component_model():
    # Non-negative combinations of basis factors
    data = [
        [float(i % 4 + 1), float(i % 3 + 2), float(i % 5 + 1)]
        for i in range(40)
    ]
    model = ComponentModel(kind="nmf", n_components=2, seed=42)
    w = model.fit_transform(data)
    assert len(w) == 40
    assert len(w[0]) == 2

    # All factors in components must be non-negative
    for row in model.components_:
        for val in row:
            assert val >= 0.0

    errs = model.score_samples(data)
    assert sum(errs) / 40.0 < 1.0


def test_invalid_input_handling():
    model = ComponentModel(kind="pca")
    with pytest.raises(ValueError, match="not fitted"):
        model.transform([[1.0, 2.0]])

    # Missing value handling
    with pytest.raises(ValueError, match="Missing or non-finite"):
        model.fit([[1.0, None], [2.0, 3.0]])

    # NMF negative values
    nmf = ComponentModel(kind="nmf")
    with pytest.raises(ValueError, match="non-negative"):
        nmf.fit([[1.0, -2.0], [3.0, 4.0]])


def test_pca_rotations_varimax_quartimax_promax():
    # 4-feature dataset with two underlying factor clusters
    data = [
        [
            float(i) * 0.1,
            2.0 * float(i) * 0.1 + (i % 3) * 0.05,
            (i % 7) * 1.5,
            -1.2 * (i % 7) * 1.5 + (i % 5) * 0.02,
        ]
        for i in range(100)
    ]

    # Raw PCA has no rotation matrix
    raw_pca = ComponentModel(kind="pca", n_components=2, rotation="none")
    raw_pca.fit(data)
    assert raw_pca.rotation_matrix_ is None

    # Varimax
    varimax_pca = ComponentModel(kind="pca", n_components=2, rotation="varimax")
    varimax_pca.fit(data)
    assert varimax_pca.rotation_matrix_ is not None
    rot_mat = varimax_pca.rotation_matrix_
    assert len(rot_mat) == 2
    assert len(rot_mat[0]) == 2
    # Verify orthogonality: column 0 dot column 1 approx 0
    dot_cross = rot_mat[0][0] * rot_mat[0][1] + rot_mat[1][0] * rot_mat[1][1]
    assert abs(dot_cross) < 1e-4

    # Other Orthomax rotations
    for rot in ["quartimax", "equamax", "parsimax", "biquartimax"]:
        m = ComponentModel(kind="pca", n_components=2, rotation=rot)
        m.fit(data)
        assert m.rotation_matrix_ is not None

    # Promax oblique rotation
    promax_pca = ComponentModel(kind="pca", n_components=2, rotation="promax", promax_m=4.0)
    promax_pca.fit(data)
    assert promax_pca.rotation_matrix_ is not None


def test_varimax_uses_rotated_pca_basis_and_maximizes_numpy_criterion():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    factors = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.35], [0.35, 1.0]], size=500)
    quant, verbal = factors.T
    data = np.column_stack(
        [
            500 + 100 * (weight * quant + rng.normal(0.0, noise, 500))
            for weight, noise in ((0.85, 0.3), (0.80, 0.35), (0.75, 0.35), (0.70, 0.4))
        ]
        + [
            500 + 100 * (weight * verbal + rng.normal(0.0, noise, 500))
            for weight, noise in ((0.85, 0.3), (0.80, 0.35), (0.75, 0.35), (0.70, 0.4))
        ]
    ).tolist()

    raw = ComponentModel(kind="pca", n_components=2, rotation="none").fit(data)
    rotated = ComponentModel(kind="pca", n_components=2, rotation="varimax").fit(data)
    raw_vectors = np.asarray(raw.components_, dtype=float).T
    rotation = np.asarray(rotated.rotation_matrix_, dtype=float)
    rotated_vectors = np.asarray(rotated.components_, dtype=float).T
    np.testing.assert_allclose(rotated_vectors, raw_vectors @ rotation, atol=1e-12, rtol=1e-12)

    def criterion(values):
        p = values.shape[0]
        return np.sum(values**4) - np.sum(np.sum(values**2, axis=0) ** 2) / p

    def numpy_varimax(values, gamma=1.0, max_iter=1000, tol=1e-12):
        p, k = values.shape
        rotation = np.eye(k)
        previous = 0.0
        for _ in range(max_iter):
            projected = values @ rotation
            target = projected**3 - gamma / p * projected @ np.diag(np.diag(projected.T @ projected))
            u, singular, vh = np.linalg.svd(values.T @ target)
            rotation = u @ vh
            current = singular.sum()
            if current < previous * (1.0 + tol):
                break
            previous = current
        return values @ rotation

    expected = numpy_varimax(raw_vectors)
    actual = rotated_vectors
    assert criterion(actual) == pytest.approx(criterion(expected), rel=1e-12, abs=1e-14)


def test_nmf_solvers_and_regularization():
    data = [
        [float(i % 5 + 1), float(i % 4 + 2), float(i % 6 + 1)]
        for i in range(50)
    ]

    # Multiplicative Updates (MU)
    model_mu = ComponentModel(kind="nmf", n_components=2, solver="mu", seed=42)
    model_mu.fit(data)
    assert model_mu.reconstruction_error_ is not None
    assert model_mu.config()["solver"] == "mu"

    # Projected ALS
    model_als = ComponentModel(kind="nmf", n_components=2, solver="als", l2_reg=0.01, seed=42)
    model_als.fit(data)
    assert model_als.reconstruction_error_ is not None
    assert model_als.config()["solver"] == "als"
    assert model_als.score_samples(data)[0] >= 0.0

    # Hierarchical ALS (HALS) with L1/L2
    model_hals = ComponentModel(
        kind="nmf",
        n_components=2,
        solver="hals",
        l1_reg=0.005,
        l2_reg=0.01,
        seed=42,
    )
    model_hals.fit(data)
    assert model_hals.reconstruction_error_ is not None
    assert model_hals.config()["solver"] == "hals"
    assert sum(model_hals.score_samples(data)) / 50.0 < 1.5


def test_factor_analysis_model_lifecycle(tmp_path):
    data = [
        [
            0.8 * float(i % 10) + 0.1 * (i % 3),
            0.7 * float(i % 10) + 0.15 * (i % 4),
            0.9 * float(i % 7) + 0.05 * (i % 2),
            0.75 * float(i % 7) + 0.2 * (i % 5),
        ]
        for i in range(80)
    ]

    # Orthogonal Varimax FA
    fa = ComponentModel(kind="fa", n_components=2, rotation="varimax")
    fa.fit(data)

    assert fa.config()["kind"] == "fa"
    assert fa.n_components == 2
    assert fa.loadings_ is not None
    assert len(fa.loadings_) == 4
    assert len(fa.loadings_[0]) == 2

    # Communalities and Uniquenesses sum to 1.0 on correlation scale
    comms = fa.communalities_
    uniqs = fa.uniquenesses_
    assert comms is not None and len(comms) == 4
    assert uniqs is not None and len(uniqs) == 4
    for c, u in zip(comms, uniqs):
        assert abs((c + u) - 1.0) < 1e-3

    # Transform and Reconstruct
    scores = fa.transform(data)
    assert len(scores) == 80
    assert len(scores[0]) == 2

    recon = fa.reconstruct(data)
    assert len(recon) == 80
    assert len(recon[0]) == 4

    # Report
    rep = fa.report
    assert rep.title == "Exploratory Factor Analysis"
    assert "mean_communality" in rep.to_markdown()

    # Serialization roundtrip
    fa_path = tmp_path / "fa_model.json"
    fa.save(fa_path)
    loaded_fa = ComponentModel.load(fa_path)
    loaded_scores = loaded_fa.transform(data)
    for s1, s2 in zip(scores, loaded_scores):
        for v1, v2 in zip(s1, s2):
            assert abs(v1 - v2) < 1e-6


def test_factor_analysis_schmid_leiman():
    data = [
        [
            0.8 * float(i % 10) + 0.1 * (i % 3),
            0.7 * float(i % 10) + 0.15 * (i % 4),
            0.9 * float(i % 7) + 0.05 * (i % 2),
            0.75 * float(i % 7) + 0.2 * (i % 5),
        ]
        for i in range(80)
    ]

    # Oblique Promax FA
    fa_promax = ComponentModel(kind="factor_analysis", n_components=2, rotation="promax", promax_m=4.0)
    fa_promax.fit(data)

    assert fa_promax.factor_correlations_ is not None
    assert len(fa_promax.factor_correlations_) == 2

    # Schmid-Leiman hierarchical bifactor decomposition
    bifactor, second_order = fa_promax.schmid_leiman()
    assert len(bifactor) == 4
    # 1 general factor (col 0) + 2 group factors (cols 1, 2) = 3 columns
    assert len(bifactor[0]) == 3
    assert len(second_order) == 2


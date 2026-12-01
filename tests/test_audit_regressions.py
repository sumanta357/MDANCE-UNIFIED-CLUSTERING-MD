"""Regression tests for the audit's critical clustering defects.

Each test pins one correction and fails against the pre-fix code:

1. eQual reports cluster *members* (feature rows), not frame indices, so the
   labels must be built by mapping those rows back to their frames.
2. mdBirch's internal tolerance must not shrink as the system grows; a pair at
   pairwise MSD ``T`` merges exactly when the threshold reaches ``T``.
3. A cluster medoid minimises the distance to its own cluster's members, not
   to every frame in the trajectory.
4. The MSD matrix has an exactly-zero diagonal, and the silhouette metric is
   reported even when a caller hands in a matrix with a rounding residual
   there.
5. Above ``features.max_frames_for_full_matrix`` the distance matrix is None;
   K selection and the GROMACS benchmark must degrade to coordinate-based /
   skipped behaviour instead of crashing on ``None``.
6. Dispersion includes one-frame clusters (they must not be silently dropped),
   and a partition with no two-member cluster is reported as undefined rather
   than as a perfect 0.
7. Silhouette excludes noise (-1) from being scored as a cluster and
   symmetrises the matrix it is given.
8. ``run_all`` records failed attempts, so per-method coverage reports a real
   ``failed_solutions`` count (it used to count errors among successes, i.e.
   always 0).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mdance_pipeline import clustering, features, validation  # noqa: E402


def two_blobs(n=20, n_atoms=2, seed=0):
    """Two tight Gaussian blobs placed far apart like two conformations."""
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 0.1, size=(n, n_atoms * 3))
    B = rng.normal(0, 0.1, size=(n, n_atoms * 3)) + 3.0
    return np.vstack([A, B])


# --------------------------------------------------------------------------
# 1. eQual label extraction
# --------------------------------------------------------------------------

def test_equal_labels_map_rows_back_to_frames():
    """Cluster members are coordinate rows; labels must be frame indices."""
    n = 12
    X = np.arange(n * 6, dtype=float).reshape(n, 6)
    clusters = {0: list(X[[0, 1, 2]]), 1: list(X[[7, 8]])}

    labels = clustering.labels_from_rows(clusters, X)

    assert labels.tolist() == [0, 0, 0, -1, -1, -1, -1, 1, 1, -1, -1, -1]
    # the defect produced labels taken from coordinate values (>> n_clusters)
    assert labels.max() < len(clusters)


def test_equal_labels_handle_duplicate_rows_without_double_labelling():
    """Identical frames all belong to one cluster; every frame keeps a label."""
    X = np.zeros((4, 3))
    X[1] = X[0]                      # duplicate conformation
    X[2] = X[3] = [5.0, 5.0, 5.0]    # second duplicate pair
    clusters = {0: [X[0], X[1]], 1: [X[2], X[3]]}

    labels = clustering.labels_from_rows(clusters, X)

    assert labels.tolist() == [0, 0, 1, 1]


def test_run_equal_labels_are_dense_cluster_ids():
    """End-to-end: labels are 0..k-1 and cover only clustered frames."""
    X = two_blobs(n=12, n_atoms=2, seed=2)
    sol = clustering.run_equal(X, 2, threshold=0.5, seed_method="greedy",
                               min_samples=0.05)

    assert sol.error is None, sol.error
    ids = np.unique(sol.labels[sol.labels >= 0])
    assert sol.n_clusters == len(ids) >= 2
    assert ids.tolist() == list(range(sol.n_clusters))
    assert int(sol.labels.max()) < sol.n_clusters


# --------------------------------------------------------------------------
# 2. mdBirch threshold scaling
# --------------------------------------------------------------------------

def test_mdbirch_threshold_independent_of_system_size():
    """Same physical tolerance at any size: t = sqrt(2*T/3) for Cartesian."""
    t_small = clustering.mdbirch_threshold(1.0, 3 * 10, 10)
    t_big = clustering.mdbirch_threshold(1.0, 3 * 500, 500)

    assert t_small == pytest.approx(np.sqrt(2.0 / 3.0))
    assert t_big == pytest.approx(t_small)
    # the old mapping divided by n_features, shrinking ~sqrt(N_atoms)
    old_big = 2.0 * np.sqrt(1.0 / (3 * 500))
    assert t_big > 4.0 * old_big


def test_mdbirch_threshold_infers_atoms_from_feature_count():
    """Without an explicit N_atoms, Cartesian features imply 3 per atom."""
    assert (clustering.mdbirch_threshold(0.6, 90)
            == pytest.approx(clustering.mdbirch_threshold(0.6, 90, 30)))


def test_mdbirch_merge_boundary_matches_pipeline_msd():
    """A two-frame pair at pairwise MSD T merges iff threshold >= T."""
    n_atoms, delta = 4, 0.5
    X = np.zeros((2, 3 * n_atoms))
    X[1] = delta
    T = features.pairwise_msd(X[0], X[1], n_atoms)
    assert T == pytest.approx(1.5 * delta ** 2)

    merged = clustering.run_mdbirch(X, T, n_atoms=n_atoms)
    assert merged.error is None, merged.error
    assert merged.n_clusters == 1

    split = clustering.run_mdbirch(X, T * 0.5, n_atoms=n_atoms)
    assert split.error is None, split.error
    assert split.n_clusters == 2


# --------------------------------------------------------------------------
# 3. Cluster medoids
# --------------------------------------------------------------------------

def test_cluster_medoid_ignores_frames_outside_the_cluster():
    """A frame near another cluster must not displace the true medoid."""
    # d(0,1)=1, d(0,2)=1, d(1,2)=2 -> frame 0 is the within-cluster medoid.
    # Frame 1 is close to cluster 1 (d=1) while 0 and 2 are far from it, which
    # makes frame 1 the argmin of the *whole-row* mean (the old defect).
    D = np.zeros((5, 5))
    D[0, 1] = D[1, 0] = 1.0
    D[0, 2] = D[2, 0] = 1.0
    D[1, 2] = D[2, 1] = 2.0
    D[1, 3] = D[3, 1] = 1.0
    D[1, 4] = D[4, 1] = 1.0
    for i in (0, 2):
        for j in (3, 4):
            D[i, j] = D[j, i] = 9.0
    D[3, 4] = D[4, 3] = 1.0

    labels = np.array([0, 0, 0, 1, 1])

    assert int(np.argmin(D[[0, 1, 2]].mean(axis=1))) == 1   # whole-row mean
    assert validation.cluster_medoids(D, labels)[0] == 0    # within-cluster


def test_cluster_medoids_covers_every_cluster():
    X = two_blobs(n=16, n_atoms=2, seed=3)
    D = features.msd_pairwise_chunked(X, 2, chunk_size=8, dtype=np.float64)
    labels = np.array([0] * 16 + [1] * 16)

    meds = validation.cluster_medoids(D, labels)

    assert sorted(meds) == [0, 1]
    for c, m in meds.items():
        own = D[np.ix_(np.flatnonzero(labels == c),
                       np.flatnonzero(labels == c))].mean(axis=1)
        assert m in np.flatnonzero(labels == c)
        assert own.min() == pytest.approx(own[list(np.flatnonzero(labels == c))
                                               .index(m)])


# --------------------------------------------------------------------------
# 4. Diagonal / silhouette
# --------------------------------------------------------------------------

def test_msd_matrix_diagonal_is_exactly_zero():
    """Rounding residuals on the diagonal break precomputed-metric checks."""
    X = two_blobs(n=10, n_atoms=3, seed=4) * 50.0   # amplifies the residual
    for dtype in (np.float64, np.float32):
        D = features.msd_pairwise_chunked(X, 3, chunk_size=4, dtype=dtype)
        assert np.count_nonzero(np.diagonal(D)) == 0


def test_silhouette_reported_for_residual_diagonal():
    """A tiny non-zero diagonal must not turn the silhouette into None."""
    X = two_blobs(n=10, n_atoms=2, seed=5)
    D = features.msd_pairwise_chunked(X, 2, chunk_size=8, dtype=np.float64)
    labels = np.array([0] * 10 + [1] * 10)
    clean = validation.silhouette_msd(D, labels)
    assert clean is not None

    Dr = D.copy()
    Dr[np.diag_indices_from(Dr)] = 3e-12
    trimmed = validation.silhouette_msd(Dr, labels)

    assert trimmed is not None
    assert trimmed == pytest.approx(clean)


# --------------------------------------------------------------------------
# 5. No distance matrix (n above max_frames_for_full_matrix)
# --------------------------------------------------------------------------

def test_without_distance_matrix_k_selection_uses_coordinates(tmp_path):
    """D=None must not abort the K scan; dispersion comes from coordinates."""
    import copy

    from mdance_pipeline import gromacs_bench, k_selection
    from mdance_pipeline.config import DEFAULT_CONFIG

    X = two_blobs(n=10, n_atoms=3, seed=11)
    n_atoms = 3
    D = features.msd_pairwise_chunked(X, n_atoms, dtype=np.float64)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["k_selection"].update({"k_min": 2, "k_max": 4, "stability_repeats": 1})
    labels = np.array([0] * 10 + [1] * 10)

    from_coords = k_selection.within_cluster_dispersion(
        None, labels, X=X, n_atoms=n_atoms)
    from_matrix = k_selection.within_cluster_dispersion(D, labels)
    assert np.isfinite(from_coords)
    assert from_coords == pytest.approx(from_matrix, rel=1e-9)
    with pytest.raises(ValueError):
        k_selection.within_cluster_dispersion(None, labels)

    out = tmp_path / "ks_none"
    report = k_selection.run(X, None, n_atoms, cfg, str(out))
    assert report["metrics"]
    assert all(np.isfinite(r["dispersion"]) for r in report["metrics"])
    assert (out / "k_selection.csv").is_file()

    # GROMACS benchmark has nothing to run on: it reports and returns empty
    bench = gromacs_bench.benchmark([], None, X, cfg, _logger(tmp_path),
                                    {"selection": "all", "n_atoms": 9},
                                    str(tmp_path / "bench"))
    assert bench == {}


def _logger(tmp_path):
    """Tiny logger for functions that log but do not require the pipeline one."""
    import logging

    lg = logging.getLogger(f"audit-{id(tmp_path)}")
    lg.addHandler(logging.NullHandler())
    lg.setLevel(logging.CRITICAL)
    return lg


# --------------------------------------------------------------------------
# 6. Singleton clusters in the dispersion metric
# --------------------------------------------------------------------------

def test_dispersion_includes_singleton_clusters_and_flags_degenerate():
    """Every cluster is summed; an all-singleton partition has no dispersion."""
    from mdance_pipeline.k_selection import within_cluster_dispersion

    X = two_blobs(n=11, n_atoms=2, seed=21)
    D = features.msd_pairwise_chunked(X, 2, dtype=np.float64)
    labels = np.array([0] * 5 + [1] * 5 + [2])      # last frame is a singleton

    total = 0.0
    for c in (0, 1, 2):
        idx = np.flatnonzero(labels == c)
        if idx.size < 2:
            continue                                # singleton term is exactly 0
        block = D[np.ix_(idx, idx)]
        total += block[np.triu_indices(idx.size, k=1)].sum() / idx.size

    got = within_cluster_dispersion(D, labels)
    assert np.isfinite(got)
    assert got == pytest.approx(total)
    # the singleton frame is part of the partition, not an error/noise frame
    assert within_cluster_dispersion(D, np.array([0] * 5 + [1] * 5 + [-1])) \
        == pytest.approx(got)

    # no cluster has two members -> no within-cluster spread to measure;
    # reporting 0.0 here would make an over-fragmented partition look perfect
    degenerate = within_cluster_dispersion(D, np.arange(len(labels)))
    assert np.isnan(degenerate)


# --------------------------------------------------------------------------
# 7. Noise and asymmetry in the silhouette
# --------------------------------------------------------------------------

def test_silhouette_excludes_noise_and_symmetrises_matrix():
    from sklearn.metrics import silhouette_score

    X = two_blobs(n=10, n_atoms=2, seed=31)
    D = features.msd_pairwise_chunked(X, 2, dtype=np.float64)
    labels = np.array([0] * 6 + [1] * 6 + [-1] * 8)   # 8 noise frames
    keep = labels >= 0

    expected = silhouette_score(D[np.ix_(keep, keep)], labels[keep],
                                metric="precomputed")
    got = validation.silhouette_msd(D, labels)
    assert got == pytest.approx(expected)

    # scoring noise as a cluster (the old behaviour) gives a different number
    naive = silhouette_score(D, labels, metric="precomputed")
    assert got != pytest.approx(naive)

    # an asymmetric matrix must be symmetrised before scoring
    A = D.copy()
    A[0, 1] += 1e-2
    As = 0.5 * (A + A.T)
    np.fill_diagonal(As, 0.0)
    expected_sym = silhouette_score(As[np.ix_(keep, keep)], labels[keep],
                                    metric="precomputed")
    assert validation.silhouette_msd(A, labels) == pytest.approx(expected_sym)
    # ... instead of handing the skewed matrix straight to sklearn
    assert not np.isclose(silhouette_score(A, labels, metric="precomputed"),
                          expected_sym)


# --------------------------------------------------------------------------
# 8. Failed-solution counting in run_all
# --------------------------------------------------------------------------

def test_run_all_counts_failed_solutions_in_coverage(tmp_path, monkeypatch):
    import copy

    from mdance_pipeline.config import DEFAULT_CONFIG

    X = two_blobs(n=6, n_atoms=3, seed=41)
    D = features.msd_pairwise_chunked(X, 3, dtype=np.float64)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["clustering"].update({
        "selected_k": 2, "nani_init_types": ["strat_all", "k-means++"],
        "divine_splits": [], "equal_seed_methods": ["greedy"],
        "equal_threshold_quantiles": [0.1, 0.5],
        "mdbirch_threshold_quantiles": [0.2],
        "helm_enabled": False, "baselines_enabled": False,
    })

    def failed(name, family, error):
        return clustering.Solution(name=name, family=family, params={},
                                   labels=np.array([], int), n_clusters=0,
                                   time_s=0.0, mem_mb=0.0, native=True,
                                   error=error)

    def fail_nani(*args, **kwargs):
        return failed("nani/fail/k2", "nani/strat_all", "nani exploded")

    equal_calls = []

    def fail_equal(X_, N_atoms, threshold, **kwargs):
        equal_calls.append(threshold)
        return failed(f"equal/fail/t{threshold}", "equal/greedy",
                      "eQual exploded")

    monkeypatch.setattr(clustering, "run_nani", fail_nani)
    monkeypatch.setattr(clustering, "run_equal", fail_equal)

    cov: dict = {}
    sols = clustering.run_all(X, D, 3, cfg, _logger(tmp_path), coverage=cov)

    # only mdBirch (not patched) survives; both patched families fail outright
    assert sols and all(s.family.startswith("mdbirch") for s in sols)
    assert cov["mdbirch"]["failed_solutions"] == 0
    assert cov["nani"]["failed_solutions"] == 2      # two init types, K=2
    assert cov["nani"]["status"] == "not_run"
    assert "nani exploded" in cov["nani"]["reason"]
    assert cov["equal"]["failed_solutions"] == len(equal_calls) > 0
    assert cov["equal"]["solutions"] == 0


def test_evaluate_solution_reports_silhouette_with_residual_diagonal():
    X = two_blobs(n=10, n_atoms=2, seed=6)
    D = features.msd_pairwise_chunked(X, 2, chunk_size=8, dtype=np.float64)
    D[np.diag_indices_from(D)] = 1e-12
    labels = np.array([0] * 10 + [1] * 10)
    sol = clustering.Solution(name="probe", family="probe", params={},
                              labels=labels, n_clusters=2, time_s=0.0,
                              mem_mb=0.0, native=False)

    m = validation.evaluate_solution(sol, D, X, 2)

    assert m.silhouette is not None
    assert m.silhouette > 0.5

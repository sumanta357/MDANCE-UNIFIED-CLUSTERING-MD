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

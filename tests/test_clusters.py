"""Unit, regression, and parity tests for MLX clustering utilities.

Covers ``fp_to_mlx``, ``get_tanimoto``, ``butina``, ``KMeans``, and ``HDBSCAN``
in ``mlx_cluster.cluster``.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina as RDKitButina
from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
from sklearn.metrics import adjusted_rand_score

from mlx_cluster import HDBSCAN, KMeans, butina, fp_to_mlx, get_tanimoto


# ---------------------------------------------------------------------------
# Shared Synthetic Data & Reference Helpers
# ---------------------------------------------------------------------------


def _make_realistic_fps(n: int = 80, nbits: int = 256, seed: int = 42) -> mx.array:
    """Create a synthetic binary fingerprint dataset with clustered families, exact duplicates, and ties."""
    rng = np.random.default_rng(seed)
    bases = (rng.random((8, nbits)) < 0.25).astype(np.float32)
    rows = []
    for i in range(n):
        b = bases[i % len(bases)].copy()
        if i % 7 != 0:
            # Flip a small random number of bits to produce a rich spectrum of Tanimoto distances
            n_flip = int(rng.integers(0, 20))
            flip_idx = rng.choice(nbits, size=n_flip, replace=False)
            b[flip_idx] = 1.0 - b[flip_idx]
        rows.append(b)
    return mx.array(np.stack(rows, axis=0), dtype=mx.float32)


def _rdkit_butina_reference(fps: mx.array, cutoff: float, reordering: bool) -> list[tuple[int, ...]]:
    dist_mat = get_tanimoto(fps, chunk_size=5000, output="matrix")
    clusters = RDKitButina.ClusterData(
        dist_mat,
        int(fps.shape[0]),
        cutoff,
        isDistData=True,
        reordering=reordering,
    )
    return sorted(clusters, key=len, reverse=True)


def _make_gaussian_blobs(
    centers: np.ndarray,
    points_per_cluster: int | list[int],
    std: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic Gaussian blobs without external dataset helpers."""
    rng = np.random.default_rng(seed)
    counts = (
        [points_per_cluster] * len(centers)
        if isinstance(points_per_cluster, int)
        else points_per_cluster
    )
    chunks = []
    labels = []
    for idx, (center, count) in enumerate(zip(centers, counts)):
        chunks.append(rng.normal(loc=center, scale=std, size=(count, centers.shape[1])))
        labels.append(np.full(count, idx, dtype=np.int64))
    return np.vstack(chunks).astype(np.float32), np.concatenate(labels)


def _make_separated_binary_families(
    n_families: int = 3,
    per_family: int = 18,
    n_outliers: int = 4,
    nbits: int = 192,
    seed: int = 123,
) -> tuple[mx.array, np.ndarray]:
    """Create disjoint high-similarity binary fingerprint families plus distant outliers."""
    rng = np.random.default_rng(seed)
    block = nbits // (n_families + n_outliers)
    rows = []
    labels = []

    for fam in range(n_families):
        base = np.zeros(nbits, dtype=np.float32)
        base[fam * block : (fam + 1) * block] = 1.0
        for _ in range(per_family):
            fp = base.copy()
            # Small intra-family perturbation (Tanimoto dist ~ 0.05-0.12)
            flip = rng.choice(nbits, size=2, replace=False)
            fp[flip] = 1.0 - fp[flip]
            rows.append(fp)
            labels.append(fam)

    for out_idx in range(n_outliers):
        fp = np.zeros(nbits, dtype=np.float32)
        start = (n_families + out_idx) * block
        fp[start : start + block] = 1.0
        rows.append(fp)
        labels.append(-1)

    return mx.array(np.stack(rows, axis=0), dtype=mx.float32), np.array(labels, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. fp_to_mlx & get_tanimoto Parity, Chunk Invariance, and Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nbits", [13, 64, 1024])
def test_fp_to_mlx_rdkit_explicit_bitvect(nbits: int):
    """ExplicitBitVect fast path matches exact bit values, including non-multiple-of-8 bit lengths."""
    rng = np.random.default_rng(100 + nbits)
    expected = (rng.random((6, nbits)) < 0.35).astype(np.float32)
    bvs = []
    for row in expected:
        bv = DataStructs.ExplicitBitVect(nbits)
        for bit_idx in np.flatnonzero(row > 0.5):
            bv.SetBit(int(bit_idx))
        bvs.append(bv)

    arr = fp_to_mlx(bvs)
    assert isinstance(arr, mx.array)
    assert arr.dtype == mx.float32
    assert arr.shape == (6, nbits)
    np.testing.assert_array_equal(np.asarray(arr), expected)


def test_fp_to_mlx_numpy_and_list_inputs():
    """fp_to_mlx converts NumPy arrays and Python lists to float32 mx.array."""
    np_in = np.array([[1, 0, 1, 0], [0, 1, 1, 1]], dtype=np.uint8)
    list_in = [[1, 0, 1, 0], [0, 1, 1, 1]]

    arr_np = fp_to_mlx(np_in)
    arr_list = fp_to_mlx(list_in)

    assert isinstance(arr_np, mx.array) and arr_np.dtype == mx.float32
    assert isinstance(arr_list, mx.array) and arr_list.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(arr_np), np_in.astype(np.float32))
    np.testing.assert_array_equal(np.asarray(arr_list), np_in.astype(np.float32))


def test_get_tanimoto_rdkit_parity():
    """Exact numerical parity against RDKit BulkTanimotoSimilarity for all output modes."""
    smiles = [
        "c1ccccc1",
        "c1ccccc1C",
        "c1ccccc1CC",
        "c1ccccc1O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # exact duplicate
        "CCCCCCCC",
        "c1ccncc1",
    ]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rd_fps = list(gen.GetFingerprints(mols))
    mlx_fps = fp_to_mlx(rd_fps)

    n = len(rd_fps)
    ref_mat = np.zeros((n, n), dtype=np.float32)
    ref_flat = []
    ref_sims = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(rd_fps[i], rd_fps[:i])
        for j, sim in enumerate(sims):
            dist = np.float32(1.0 - sim)
            ref_mat[i, j] = dist
            ref_mat[j, i] = dist
            ref_flat.append(dist)
            ref_sims.append(sim)
    ref_flat_arr = np.array(ref_flat, dtype=np.float32)
    ref_avg_sim = float(np.mean(ref_sims))

    out_array = get_tanimoto(mlx_fps, output="array")
    out_matrix = get_tanimoto(mlx_fps, output="matrix")
    out_avg = get_tanimoto(mlx_fps, output="avg")
    out_average = get_tanimoto(mlx_fps, output="average")

    assert out_array.shape == (n * (n - 1) // 2,)
    assert out_matrix.shape == (n, n)
    np.testing.assert_allclose(out_array, ref_flat_arr, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(out_matrix, ref_mat, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(np.diag(out_matrix), np.zeros(n, dtype=np.float32))
    np.testing.assert_array_equal(out_matrix, out_matrix.T)
    assert out_avg == pytest.approx(ref_avg_sim, abs=1e-6)
    assert out_average == pytest.approx(out_avg, abs=1e-12)


def test_get_tanimoto_chunk_size_invariance():
    """Chunking produces identical Tanimoto outputs across tile boundaries."""
    fps = _make_realistic_fps(n=25, nbits=128, seed=17)

    np.testing.assert_array_equal(
        get_tanimoto(fps, chunk_size=3, output="array"),
        get_tanimoto(fps, chunk_size=5000, output="array"),
    )
    np.testing.assert_array_equal(
        get_tanimoto(fps, chunk_size=3, output="matrix"),
        get_tanimoto(fps, chunk_size=5000, output="matrix"),
    )
    assert get_tanimoto(fps, chunk_size=3, output="avg") == pytest.approx(
        get_tanimoto(fps, chunk_size=5000, output="avg"), abs=1e-7
    )
    assert get_tanimoto(fps, chunk_size=3, output="average") == pytest.approx(
        get_tanimoto(fps, chunk_size=5000, output="average"), abs=1e-7
    )


def test_get_tanimoto_input_validation():
    """get_tanimoto rejects too few fingerprints and unknown output modes."""
    with pytest.raises(ValueError):
        get_tanimoto(mx.zeros((0, 16), dtype=mx.float32))
    with pytest.raises(ValueError):
        get_tanimoto(mx.ones((1, 16), dtype=mx.float32))
    with pytest.raises(ValueError):
        get_tanimoto(mx.ones((4, 16), dtype=mx.float32), output="unknown")


# ---------------------------------------------------------------------------
# 2. Taylor-Butina: Exact Parity vs RDKit, Precision Regressions & Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cutoff", [0.0, 0.2, 0.4, 0.6, 1.0])
@pytest.mark.parametrize("reordering", [False, True])
def test_exact_parity_vs_rdkit_butina(cutoff: float, reordering: bool):
    fps = _make_realistic_fps(n=90, nbits=256, seed=42)
    expected = _rdkit_butina_reference(fps, cutoff=cutoff, reordering=reordering)
    actual = butina(fps, cutoff=cutoff, chunk_size=5000, reordering=reordering)
    assert actual == expected


@pytest.mark.parametrize("reordering", [False, True])
def test_exact_parity_on_real_rdkit_fingerprints(reordering: bool):
    smiles = [
        "c1ccccc1",
        "c1ccccc1C",
        "c1ccccc1CC",
        "c1ccccc1CCC",
        "c1ccccc1O",
        "c1ccccc1OC",
        "c1ccccc1OCC",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # exact duplicate
        "CCCCCCCC",
        "CCCCCCCCC",
        "CCCCCCCCCC",
        "c1ccncc1",
        "c1ccncc1C",
    ]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = fp_to_mlx(gen.GetFingerprints(mols))

    for cutoff in (0.0, 0.2, 0.4, 0.6, 1.0):
        expected = _rdkit_butina_reference(fps, cutoff=cutoff, reordering=reordering)
        actual = butina(fps, cutoff=cutoff, chunk_size=5, reordering=reordering)
        assert actual == expected


def test_one_bit_exact_duplicate_cutoff_zero_regression():
    """Verify eliminating union + 1e-7 fixes 1-bit identical fingerprints at cutoff=0.0."""
    arr = np.zeros((4, 64), dtype=np.float32)
    arr[0, 3] = 1.0
    arr[1, 3] = 1.0  # identical 1-bit fingerprint to row 0
    arr[2, 17] = 1.0
    arr[3, 17] = 1.0  # identical 1-bit fingerprint to row 2
    fps = mx.array(arr)

    mat = get_tanimoto(fps, output="matrix")
    flat = get_tanimoto(fps, output="array")
    assert mat[0, 1] == 0.0
    assert mat[2, 3] == 0.0
    assert flat[0] == 0.0  # pair (1, 0)
    assert np.all(np.diag(mat) == 0.0)

    for reordering in (False, True):
        clusters = butina(fps, cutoff=0.0, reordering=reordering)
        assert clusters == [(3, 2), (1, 0)]
        assert clusters == _rdkit_butina_reference(fps, cutoff=0.0, reordering=reordering)


def test_all_zero_fingerprints_diagonal_and_singleton_clustering():
    """All-zero fingerprints must have matrix diagonal 0.0 and stay singletons for cutoff < 1.0."""
    arr = np.zeros((4, 32), dtype=np.float32)
    arr[2, 0] = 1.0
    arr[3, 0] = 1.0
    fps = mx.array(arr)

    mat = get_tanimoto(fps, output="matrix")
    assert np.all(np.isfinite(mat))
    assert np.all(np.diag(mat) == 0.0)
    assert mat[0, 1] == 1.0  # two distinct all-zero fps have sim=0, dist=1

    for reordering in (False, True):
        # At cutoff=0.5, rows 2 & 3 merge, while all-zero rows 0 & 1 remain singletons
        clusters = butina(fps, cutoff=0.5, reordering=reordering)
        assert clusters == [(3, 2), (1,), (0,)]
        assert clusters == _rdkit_butina_reference(fps, cutoff=0.5, reordering=reordering)

        # At cutoff=1.0, every pair has dist <= 1.0 so all 4 merge into one cluster
        clusters_all = butina(fps, cutoff=1.0, reordering=reordering)
        assert clusters_all == [(3, 0, 1, 2)]
        assert clusters_all == _rdkit_butina_reference(fps, cutoff=1.0, reordering=reordering)


@pytest.mark.parametrize("reordering", [False, True])
def test_small_n_edge_cases(reordering: bool):
    # n = 0
    assert butina(mx.zeros((0, 16), dtype=mx.float32), cutoff=0.2, reordering=reordering) == []

    # n = 1
    assert butina(mx.ones((1, 16), dtype=mx.float32), cutoff=0.2, reordering=reordering) == [(0,)]

    # n = 2 identical
    fp_same = mx.array([[1, 0, 1, 0], [1, 0, 1, 0]], dtype=mx.float32)
    assert butina(fp_same, cutoff=0.0, reordering=reordering) == [(1, 0)]

    # n = 2 disjoint
    fp_disj = mx.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=mx.float32)
    assert butina(fp_disj, cutoff=0.5, reordering=reordering) == [(1,), (0,)]
    assert butina(fp_disj, cutoff=1.0, reordering=reordering) == [(1, 0)]


@pytest.mark.parametrize("reordering", [False, True])
def test_all_identical_and_all_disjoint(reordering: bool):
    # All identical: single cluster with highest index as centroid
    fp_id = mx.broadcast_to(mx.array([[1, 0, 1, 1, 0, 0, 1, 0]], dtype=mx.float32), (15, 8))
    clusters_id = butina(fp_id, cutoff=0.0, chunk_size=4, reordering=reordering)
    assert clusters_id == [(14, *range(14))]
    assert clusters_id == _rdkit_butina_reference(fp_id, cutoff=0.0, reordering=reordering)

    # All disjoint (identity matrix): every row is a singleton for cutoff < 1.0
    fp_disj = mx.eye(12, dtype=mx.float32)
    clusters_disj = butina(fp_disj, cutoff=0.99, chunk_size=5, reordering=reordering)
    assert clusters_disj == [(i,) for i in range(11, -1, -1)]
    assert clusters_disj == _rdkit_butina_reference(fp_disj, cutoff=0.99, reordering=reordering)


@pytest.mark.parametrize("reordering", [False, True])
@pytest.mark.parametrize("cutoff", [0.2, 0.5])
def test_chunk_size_tile_boundary_invariance(reordering: bool, cutoff: float):
    fps = _make_realistic_fps(n=53, nbits=128, seed=99)
    ref = butina(fps, cutoff=cutoff, chunk_size=5000, reordering=reordering)
    for cs in (1, 3, 7, 16, 53):
        assert butina(fps, cutoff=cutoff, chunk_size=cs, reordering=reordering) == ref


def test_butina_input_validation():
    valid = mx.ones((4, 8), dtype=mx.float32)

    with pytest.raises(TypeError):
        butina(np.ones((4, 8), dtype=np.float32))
    with pytest.raises(TypeError):
        butina([[1, 0], [0, 1]])

    with pytest.raises(ValueError):
        butina(mx.ones((8,), dtype=mx.float32))
    with pytest.raises(ValueError):
        butina(mx.ones((2, 4, 8), dtype=mx.float32))

    with pytest.raises(ValueError):
        butina(valid, cutoff=-0.01)
    with pytest.raises(ValueError):
        butina(valid, cutoff=1.01)
    with pytest.raises(ValueError):
        butina(valid, cutoff=float("nan"))
    with pytest.raises(ValueError):
        butina(valid, cutoff=True)

    with pytest.raises(ValueError):
        butina(valid, chunk_size=0)
    with pytest.raises(ValueError):
        butina(valid, chunk_size=-10)
    with pytest.raises(ValueError):
        butina(valid, chunk_size=True)
    with pytest.raises(ValueError):
        butina(valid, chunk_size=3.5)


# ---------------------------------------------------------------------------
# 3. KMeans Clustering Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_kmeans_recovers_well_separated_clusters(init: str):
    """KMeans recovers clean synthetic clusters and computes exact centroids & inertia."""
    true_centers = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 10.0],
        ],
        dtype=np.float32,
    )
    X_np, y_true = _make_gaussian_blobs(true_centers, points_per_cluster=25, std=0.3, seed=42)
    X_mx = mx.array(X_np)

    km = KMeans(n_clusters=4, init=init, n_init=5, random_state=42)
    ret = km.fit(X_mx)
    assert ret is km
    assert isinstance(km.cluster_centers_, mx.array)
    assert isinstance(km.labels_, mx.array)
    assert km.cluster_centers_.shape == (4, 4)
    assert km.labels_.shape == (len(X_np),)
    assert isinstance(km.inertia_, float)

    labels_np = np.asarray(km.labels_)
    centers_np = np.asarray(km.cluster_centers_)
    assert adjusted_rand_score(y_true, labels_np) == pytest.approx(1.0)

    # Verify each recovered centroid equals the sample mean of its assigned cluster
    for k in range(4):
        expected_mean = X_np[labels_np == k].mean(axis=0)
        np.testing.assert_allclose(centers_np[k], expected_mean, atol=1e-4)

    # Verify inertia equals exact sum of squared Euclidean distances to assigned centroids
    expected_inertia = float(np.sum((X_np - centers_np[labels_np]) ** 2))
    assert km.inertia_ == pytest.approx(expected_inertia, rel=1e-4, abs=1e-3)


def test_kmeans_n_init_selects_lowest_inertia():
    """Multi-start n_init > 1 keeps the lowest-inertia run across subkey initializations."""
    centers = np.array(
        [
            [0.0, 0.0],
            [8.0, 0.0],
            [16.0, 0.0],
            [0.0, 8.0],
            [8.0, 8.0],
            [16.0, 8.0],
        ],
        dtype=np.float32,
    )
    X_np, y_true = _make_gaussian_blobs(centers, points_per_cluster=20, std=0.25, seed=7)
    X_mx = mx.array(X_np)

    # Compare n_init=10 against single runs across multiple seeds
    single_inertias = [
        KMeans(n_clusters=6, init="random", n_init=1, random_state=s).fit(X_mx).inertia_
        for s in range(10)
    ]
    multi = KMeans(n_clusters=6, init="random", n_init=10, random_state=0).fit(X_mx)

    assert adjusted_rand_score(y_true, np.asarray(multi.labels_)) == pytest.approx(1.0)
    assert multi.inertia_ <= min(single_inertias) + 1e-3
    # At least one single random start on 6 clusters gets trapped in a worse local minimum
    assert multi.inertia_ < max(single_inertias)


def test_kmeans_predict_and_pairwise_distances_argmin_min():
    """predict() classifies new points and pairwise_distances_argmin_min() matches NumPy."""
    # Unfitted model must raise ValueError
    unfitted = KMeans(n_clusters=3)
    with pytest.raises(ValueError, match="not fitted"):
        unfitted.pairwise_distances_argmin_min(mx.zeros((5, 3), dtype=mx.float32))

    true_centers = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    X_np, y_true = _make_gaussian_blobs(true_centers, points_per_cluster=20, std=0.2, seed=11)
    # Also verify fit() accepts plain NumPy arrays
    km = KMeans(n_clusters=3, init="k-means++", n_init=3, random_state=11).fit(X_np)

    train_labels = np.asarray(km.labels_)
    # Map each true blob index -> fitted cluster label
    blob_to_label = {b: int(train_labels[b * 20]) for b in range(3)}

    # Predict on new points offset slightly from each true center
    X_new_np = true_centers + np.array([[0.05, -0.05, 0.02], [-0.04, 0.03, 0.0], [0.01, 0.04, -0.02]], dtype=np.float32)
    preds = np.asarray(km.predict(mx.array(X_new_np)))
    assert preds.tolist() == [blob_to_label[0], blob_to_label[1], blob_to_label[2]]

    # Exact parity for pairwise_distances_argmin_min (closest sample per centroid)
    X_mx = mx.array(X_np)
    closest_idx, min_dists = km.pairwise_distances_argmin_min(X_mx)
    centers_np = np.asarray(km.cluster_centers_)
    ref_dists = np.linalg.norm(centers_np[:, None, :] - X_np[None, :, :], axis=-1)
    ref_idx = np.argmin(ref_dists, axis=1)
    ref_min = np.min(ref_dists, axis=1)

    assert closest_idx.shape == (3,)
    assert min_dists.shape == (3,)
    np.testing.assert_array_equal(np.asarray(closest_idx), ref_idx)
    np.testing.assert_allclose(np.asarray(min_dists), ref_min, atol=1e-4, rtol=1e-4)


def test_kmeans_random_state_determinism_and_none():
    """Fixed random_state is deterministic without mutating global RNG; None advances global RNG."""
    rng = np.random.default_rng(2025)
    X = mx.array(rng.normal(size=(60, 8)).astype(np.float32))

    for init in ("k-means++", "random"):
        km1 = KMeans(n_clusters=5, init=init, n_init=2, random_state=42).fit(X)
        km2 = KMeans(n_clusters=5, init=init, n_init=2, random_state=42).fit(X)
        np.testing.assert_array_equal(np.asarray(km1.cluster_centers_), np.asarray(km2.cluster_centers_))
        np.testing.assert_array_equal(np.asarray(km1.labels_), np.asarray(km2.labels_))
        assert km1.inertia_ == km2.inertia_

    # Fixed random_state must NOT perturb MLX's global RNG stream
    mx.random.seed(999)
    expected_draw = np.asarray(mx.random.uniform(shape=(8,)))
    mx.random.seed(999)
    KMeans(n_clusters=5, init="k-means++", random_state=42).fit(X)
    actual_draw = np.asarray(mx.random.uniform(shape=(8,)))
    np.testing.assert_array_equal(actual_draw, expected_draw)

    # random_state=None draws from MLX's global stream so repeated fits vary
    runs = [
        np.asarray(KMeans(n_clusters=6, init="random", max_iter=1, random_state=None).fit(X).cluster_centers_)
        for _ in range(4)
    ]
    assert any(not np.array_equal(runs[0], r) for r in runs[1:])


def test_kmeans_input_validation():
    """KMeans validates init, n_init, and n_clusters <= N."""
    with pytest.raises(ValueError, match="init"):
        KMeans(n_clusters=3, init="invalid")
    with pytest.raises(ValueError, match="n_init"):
        KMeans(n_clusters=3, n_init=0)
    with pytest.raises(ValueError, match="n_init"):
        KMeans(n_clusters=3, n_init=-3)

    km = KMeans(n_clusters=10, random_state=0)
    with pytest.raises(ValueError, match="cannot exceed"):
        km.fit(mx.zeros((5, 4), dtype=mx.float32))


# ---------------------------------------------------------------------------
# 4. HDBSCAN Clustering Tests
# ---------------------------------------------------------------------------


def test_hdbscan_euclidean_blobs_and_outliers():
    """HDBSCAN(metric='euclidean') recovers dense blobs and labels isolated outliers as -1."""
    centers = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    X_blobs, y_blobs = _make_gaussian_blobs(centers, points_per_cluster=20, std=0.25, seed=42)
    outliers = np.array(
        [[50.0, 50.0, 50.0], [-40.0, 30.0, 0.0], [30.0, -45.0, 10.0], [0.0, 0.0, 60.0]],
        dtype=np.float32,
    )
    X_all = np.vstack([X_blobs, outliers])

    model = HDBSCAN(min_cluster_size=6, min_samples=5, metric="euclidean")
    ret = model.fit(X_all)  # verifies NumPy input conversion too
    assert ret is model
    assert isinstance(model.labels_, np.ndarray)
    assert model.labels_.shape == (len(X_all),)

    fp_labels = HDBSCAN(min_cluster_size=6, min_samples=5, metric="euclidean").fit_predict(mx.array(X_all))
    np.testing.assert_array_equal(model.labels_, fp_labels)

    inlier_labels = model.labels_[: len(X_blobs)]
    outlier_labels = model.labels_[len(X_blobs) :]

    assert set(inlier_labels.tolist()) == {0, 1, 2}
    assert adjusted_rand_score(y_blobs, inlier_labels) == pytest.approx(1.0)
    assert np.all(outlier_labels == -1)


def test_hdbscan_tanimoto_fingerprints_and_outliers():
    """HDBSCAN(metric='tanimoto') clusters binary fingerprint families and flags isolated outliers."""
    fps, y_true = _make_separated_binary_families(n_families=3, per_family=18, n_outliers=4, nbits=192, seed=123)

    model = HDBSCAN(min_cluster_size=5, min_samples=4, metric="tanimoto")
    labels = model.fit_predict(fps)
    assert isinstance(labels, np.ndarray)
    assert labels.shape == (int(fps.shape[0]),)
    np.testing.assert_array_equal(labels, model.labels_)

    inlier_mask = y_true >= 0
    outlier_mask = y_true == -1
    assert len(set(labels[inlier_mask].tolist()) - {-1}) == 3
    assert adjusted_rand_score(y_true[inlier_mask], labels[inlier_mask]) == pytest.approx(1.0)
    assert np.all(labels[outlier_mask] == -1)


def test_hdbscan_parity_vs_sklearn_euclidean():
    """HDBSCAN agrees closely (ARI >= 0.95) with sklearn.cluster.HDBSCAN on clean Euclidean blobs."""
    centers = np.array(
        [[0.0, 0.0], [8.0, 0.0], [4.0, 7.0], [-6.0, 6.0]],
        dtype=np.float32,
    )
    X_blobs, _ = _make_gaussian_blobs(centers, points_per_cluster=22, std=0.4, seed=99)
    outliers = np.array([[25.0, 25.0], [-25.0, -20.0], [20.0, -25.0]], dtype=np.float32)
    X = np.vstack([X_blobs, outliers])

    mlx_labels = HDBSCAN(min_cluster_size=8, min_samples=5, metric="euclidean").fit_predict(mx.array(X))
    sk_labels = SklearnHDBSCAN(min_cluster_size=8, min_samples=5, metric="euclidean", copy=True).fit_predict(X)

    assert adjusted_rand_score(sk_labels, mlx_labels) >= 0.95
    np.testing.assert_array_equal(mlx_labels == -1, sk_labels == -1)


def test_hdbscan_parameters_and_chunk_size_invariance():
    """min_cluster_size filters small groups to noise, min_samples runs cleanly, and chunk_size is invariant."""
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
    X_np, _ = _make_gaussian_blobs(centers, points_per_cluster=[20, 20, 5], std=0.2, seed=5)
    X_mx = mx.array(X_np)

    labels_small_mcs = HDBSCAN(min_cluster_size=4, min_samples=3, metric="euclidean").fit_predict(X_mx)
    labels_large_mcs = HDBSCAN(min_cluster_size=10, min_samples=3, metric="euclidean").fit_predict(X_mx)

    assert len(set(labels_small_mcs.tolist()) - {-1}) == 3
    assert len(set(labels_large_mcs.tolist()) - {-1}) == 2
    assert np.all(labels_large_mcs[40:] == -1)

    # chunk_size invariance on Tanimoto distance computation
    fps, _ = _make_separated_binary_families(n_families=3, per_family=15, n_outliers=3, nbits=128, seed=77)
    ref = HDBSCAN(min_cluster_size=5, min_samples=4, metric="tanimoto", chunk_size=5000).fit_predict(fps)
    chunked = HDBSCAN(min_cluster_size=5, min_samples=4, metric="tanimoto", chunk_size=7).fit_predict(fps)
    np.testing.assert_array_equal(chunked, ref)


def test_hdbscan_input_validation():
    """HDBSCAN validates metric, min_cluster_size, min_samples, and minimum sample count."""
    with pytest.raises(ValueError, match="Metric"):
        HDBSCAN(metric="cosine")
    with pytest.raises(ValueError, match="min_cluster_size"):
        HDBSCAN(min_cluster_size=1)
    with pytest.raises(ValueError, match="min_cluster_size"):
        HDBSCAN(min_cluster_size=0)
    with pytest.raises(ValueError, match="min_samples"):
        HDBSCAN(min_samples=0)
    with pytest.raises(ValueError, match="min_samples"):
        HDBSCAN(min_samples=-2)

    with pytest.raises(ValueError, match="Need at least"):
        HDBSCAN(min_cluster_size=5, metric="euclidean").fit(mx.zeros((4, 3), dtype=mx.float32))
    with pytest.raises(ValueError, match="Need at least"):
        HDBSCAN(min_cluster_size=3, min_samples=6, metric="euclidean").fit(mx.zeros((5, 3), dtype=mx.float32))

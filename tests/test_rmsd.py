import numpy as np
import pytest
import mlx.core as mx
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.ML.Cluster import Butina
from sklearn.cluster import HDBSCAN as SklearnHDBSCAN

from mlx_cluster.conformer.rmsd import cluster_conformers, get_rmsd_matrix


def _embed_confs(smiles: str, num_confs: int = 24, seed: int = 42):
    """Generate RDKit ETKDGv3 conformers and return (mol_with_h, mol_heavy, coords_h, coords_heavy, heavy_idx)."""
    mol = Chem.MolFromSmiles(smiles)
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
    assert len(cids) == num_confs

    heavy_idx = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    coords_h = np.array(
        [mol_h.GetConformer(c).GetPositions() for c in cids], dtype=np.float32
    )
    mol_heavy = Chem.RemoveHs(mol_h)
    coords_heavy = np.array(
        [mol_heavy.GetConformer(c).GetPositions() for c in cids], dtype=np.float32
    )
    return mol_h, mol_heavy, coords_h, coords_heavy, heavy_idx


def _rdkit_alignmol_matrix(mol: Chem.Mol) -> np.ndarray:
    """Exact pairwise atom-order Kabsch RMSD matrix via rdMolAlign.AlignMol."""
    cids = [c.GetId() for c in mol.GetConformers()]
    k = len(cids)
    mat = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            probe = Chem.Mol(mol)
            val = rdMolAlign.AlignMol(probe, mol, prbCid=cids[i], refCid=cids[j])
            mat[i, j] = mat[j, i] = val
    return mat


def _kabsch_f64(a: np.ndarray, b: np.ndarray) -> float:
    """Reference float64 Kabsch RMSD between two (N, 3) coordinate arrays."""
    ac = a.astype(np.float64) - a.astype(np.float64).mean(axis=0)
    bc = b.astype(np.float64) - b.astype(np.float64).mean(axis=0)
    u, _, vt = np.linalg.svd(ac.T @ bc)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    diff = ac @ rot - bc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


@pytest.mark.parametrize(
    "name,smiles,num_confs",
    [
        ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", 24),
        (
            "chiral_natural_product",
            "CC(=O)O[C@H]1[C@@H]2OC(=O)[C@@H]3c4ccoc4C[C@@H]3[C@]2(C)CC[C@H]1C",
            24,
        ),
        ("benzene_planar", "c1ccccc1", 12),
        ("acetylene_linear", "C#C", 8),
        ("co2_linear", "O=C=O", 8),
    ],
)
def test_qcp_parity_vs_rdkit_alignmol(name, smiles, num_confs):
    _, mol_heavy, _, coords_heavy, _ = _embed_confs(smiles, num_confs=num_confs)
    gt_mat = _rdkit_alignmol_matrix(mol_heavy)
    gt_tril = gt_mat[np.tril_indices(num_confs, k=-1)]
    gt_avg = float(gt_tril.mean())

    coords_mx = mx.array(coords_heavy)
    mat = get_rmsd_matrix(coords_mx, output="matrix")
    arr = get_rmsd_matrix(coords_mx, output="array")
    avg = get_rmsd_matrix(coords_mx, output="avg")
    avg_alias = get_rmsd_matrix(coords_mx, output="average")

    assert mat.shape == (num_confs, num_confs)
    assert mat.dtype == np.float32
    assert np.allclose(mat, mat.T, atol=0.0)
    assert np.all(np.diag(mat) == 0.0)
    assert np.all(mat >= 0.0)

    assert arr.shape == (num_confs * (num_confs - 1) // 2,)
    assert arr.dtype == np.float32
    assert np.array_equal(arr, mat[np.tril_indices(num_confs, k=-1)])

    assert isinstance(avg, float)
    assert avg == pytest.approx(avg_alias, abs=1e-12)
    assert avg == pytest.approx(float(arr.mean(dtype=np.float64)), abs=1e-6)

    max_err_mat = float(np.max(np.abs(mat - gt_mat)))
    max_err_arr = float(np.max(np.abs(arr - gt_tril)))
    assert max_err_mat < 1e-4, f"{name}: max_err_mat={max_err_mat:.2e}"
    assert max_err_arr < 1e-4, f"{name}: max_err_arr={max_err_arr:.2e}"
    assert abs(avg - gt_avg) < 1e-4


def test_qcp_vs_rdkit_get_conformer_rms_matrix():
    """
    RDKit's AllChem.GetConformerRMSMatrix aligns every conformer to conf 0 once and
    computes Euclidean RMS for (i, j) with j > 0 without re-aligning (i, j).
    Therefore:
      - All (i, 0) entries must match exact Kabsch QCP within < 1e-4 A.
      - For all pairs (i, j), exact Kabsch QCP RMSD <= RDKit prealigned upper bound (+1e-4 A).
    """
    _, mol_heavy, _, coords_heavy, _ = _embed_confs(
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1", num_confs=20, seed=7
    )
    mol_copy = Chem.Mol(mol_heavy)
    rdkit_rmat = np.asarray(
        AllChem.GetConformerRMSMatrix(mol_copy, prealigned=False), dtype=np.float64
    )
    qcp_arr = get_rmsd_matrix(mx.array(coords_heavy), output="array")

    assert qcp_arr.shape == rdkit_rmat.shape
    # Indices of (i, 0) for i = 1..K-1 in lower-triangle condensed layout are i*(i-1)//2
    k = coords_heavy.shape[0]
    col0_idx = np.array([i * (i - 1) // 2 for i in range(1, k)])
    assert float(np.max(np.abs(qcp_arr[col0_idx] - rdkit_rmat[col0_idx]))) < 1e-4
    # Optimal pairwise Kabsch RMSD cannot exceed the conf-0-prealigned RMSD
    assert np.all(qcp_arr <= rdkit_rmat + 1e-4)


def test_qcp_degenerate_and_near_identical_pairs():
    """Verify < 1e-4 A accuracy for rotations, tiny perturbations, reflections, and triple roots."""
    _, mol_heavy, _, coords_heavy, _ = _embed_confs(
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1", num_confs=2, seed=11
    )
    base = coords_heavy[0].astype(np.float64)
    rng = np.random.default_rng(123)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0

    confs = [base, base @ q + np.array([12.5, -4.2, 7.8])]
    for eps in (1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 1.0):
        confs.append((base + rng.normal(scale=eps, size=base.shape)) @ q)
    confs.append(base * np.array([-1.0, 1.0, 1.0]))  # exact reflection

    coords_arr = np.asarray(confs, dtype=np.float32)
    pred = get_rmsd_matrix(mx.array(coords_arr), output="matrix")
    for i in range(len(confs)):
        for j in range(len(confs)):
            gt = 0.0 if i == j else _kabsch_f64(coords_arr[i], coords_arr[j])
            assert abs(float(pred[i, j]) - gt) < 1e-4

    # Regular tetrahedron vs exact inversion (triple root of Davenport quartic!)
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float32)
    tet_batch = np.stack([tet, -tet, tet * 1.15])
    pred_tet = get_rmsd_matrix(mx.array(tet_batch), output="matrix")
    for i in range(3):
        for j in range(3):
            gt = 0.0 if i == j else _kabsch_f64(tet_batch[i], tet_batch[j])
            assert abs(float(pred_tet[i, j]) - gt) < 1e-4


def test_atom_indices_subsetting_and_numpy_input():
    _, _, coords_h, coords_heavy, heavy_idx = _embed_confs(
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1", num_confs=16, seed=99
    )
    ref_mat = get_rmsd_matrix(mx.array(coords_heavy), output="matrix")

    for idx_container in (heavy_idx, np.array(heavy_idx), mx.array(heavy_idx)):
        sub_mat = get_rmsd_matrix(
            mx.array(coords_h), atom_indices=idx_container, output="matrix"
        )
        assert np.allclose(sub_mat, ref_mat, atol=1e-6)

    # Raw NumPy array input works identically
    np_mat = get_rmsd_matrix(coords_heavy, output="matrix")
    assert np.allclose(np_mat, ref_mat, atol=0.0)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 15, 64, 1024])
def test_chunking_invariance(chunk_size):
    _, _, _, coords_heavy, _ = _embed_confs(
        "CC(=O)O[C@H]1[C@@H]2OC(=O)[C@@H]3c4ccoc4C[C@@H]3[C@]2(C)CC[C@H]1C",
        num_confs=23,
        seed=5,
    )
    coords_mx = mx.array(coords_heavy)

    ref_arr = get_rmsd_matrix(coords_mx, chunk_size=1024, output="array")
    ref_mat = get_rmsd_matrix(coords_mx, chunk_size=1024, output="matrix")
    ref_avg = get_rmsd_matrix(coords_mx, chunk_size=1024, output="avg")

    arr = get_rmsd_matrix(coords_mx, chunk_size=chunk_size, output="array")
    mat = get_rmsd_matrix(coords_mx, chunk_size=chunk_size, output="matrix")
    avg = get_rmsd_matrix(coords_mx, chunk_size=chunk_size, output="avg")

    assert np.allclose(arr, ref_arr, atol=1e-6)
    assert np.allclose(mat, ref_mat, atol=1e-6)
    assert avg == pytest.approx(ref_avg, abs=1e-6)


def test_cluster_conformers_butina_parity_and_edges():
    _, mol_heavy, coords_h, coords_heavy, heavy_idx = _embed_confs(
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1", num_confs=32, seed=42
    )
    gt_mat = _rdkit_alignmol_matrix(mol_heavy)
    cutoff = 1.0
    gt_clusters = sorted(
        Butina.ClusterData(gt_mat, len(coords_heavy), cutoff, isDistData=True),
        key=len,
        reverse=True,
    )

    clusters = cluster_conformers(
        mx.array(coords_h), cutoff=cutoff, method="butina", atom_indices=heavy_idx
    )
    assert clusters == gt_clusters
    # Complete partition of 0..K-1, sorted largest first
    flat = [idx for c in clusters for idx in c]
    assert sorted(flat) == list(range(len(coords_heavy)))
    assert [len(c) for c in clusters] == sorted([len(c) for c in clusters], reverse=True)

    # Reordering flag supported
    clusters_reord = cluster_conformers(
        mx.array(coords_heavy), cutoff=cutoff, method="butina", reordering=True
    )
    assert sorted(idx for c in clusters_reord for idx in c) == list(range(len(coords_heavy)))

    # Single conformer edge case
    assert cluster_conformers(mx.array(coords_heavy[:1]), cutoff=0.5, method="butina") == [(0,)]


def test_cluster_conformers_hdbscan_parity():
    """Verify HDBSCAN 3D clustering matches sklearn.cluster.HDBSCAN(metric='precomputed')."""
    _, _, _, base_confs, _ = _embed_confs(
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1", num_confs=3, seed=17
    )
    # Construct 3 well-separated tight conformer families (10 confs each) + 3 distant outliers
    rng = np.random.default_rng(42)
    ensemble = []
    for fam in range(3):
        proto = base_confs[fam]
        for _ in range(10):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q) < 0:
                q[:, 0] *= -1.0
            noise = rng.normal(scale=0.03, size=proto.shape).astype(np.float32)
            ensemble.append(((proto + noise) @ q.astype(np.float32)).astype(np.float32))
    # Add 3 noisy outlier conformations
    for _ in range(3):
        ensemble.append(
            (base_confs[0] + rng.normal(scale=2.5, size=base_confs[0].shape)).astype(
                np.float32
            )
        )
    coords = mx.array(np.stack(ensemble, axis=0))

    labels = cluster_conformers(
        coords, method="hdbscan", min_cluster_size=5, min_samples=5
    )
    assert isinstance(labels, np.ndarray)
    assert labels.shape == (len(ensemble),)

    # Compare directly against sklearn HDBSCAN on the same QCP distance matrix
    dist_mat = get_rmsd_matrix(coords, output="matrix").astype(np.float64)
    sk_labels = SklearnHDBSCAN(
        min_cluster_size=5, min_samples=5, metric="precomputed", copy=True
    ).fit_predict(dist_mat)

    assert np.array_equal(labels, sk_labels)
    # All 3 tight families discovered as 3 distinct clusters
    unique_clusters = {int(lbl) for lbl in labels if lbl >= 0}
    assert len(unique_clusters) == 3


def test_validation_errors():
    dummy = mx.zeros((4, 5, 3), dtype=mx.float32)

    with pytest.raises(ValueError, match="Unknown output type"):
        get_rmsd_matrix(dummy, output="invalid")
    with pytest.raises(ValueError, match="chunk_size"):
        get_rmsd_matrix(dummy, chunk_size=0)
    with pytest.raises(ValueError, match="at least 2"):
        get_rmsd_matrix(mx.zeros((1, 5, 3), dtype=mx.float32))
    with pytest.raises(ValueError, match="shape"):
        get_rmsd_matrix(mx.zeros((4, 5), dtype=mx.float32))
    with pytest.raises(ValueError, match="atom_indices"):
        get_rmsd_matrix(dummy, atom_indices=[])
    with pytest.raises(ValueError, match="out of bounds"):
        get_rmsd_matrix(dummy, atom_indices=[0, 5])

    with pytest.raises(ValueError, match="Unknown clustering method"):
        cluster_conformers(dummy, method="kmeans")
    with pytest.raises(ValueError, match="non-negative"):
        cluster_conformers(dummy, cutoff=-0.1, method="butina")
    with pytest.raises(TypeError, match="Unexpected keyword"):
        cluster_conformers(dummy, method="butina", bogus=1)
    with pytest.raises(TypeError, match="Unexpected keyword"):
        cluster_conformers(dummy, method="hdbscan", bogus=1)
    with pytest.raises(ValueError, match="at least"):
        cluster_conformers(dummy, method="hdbscan", min_cluster_size=5)

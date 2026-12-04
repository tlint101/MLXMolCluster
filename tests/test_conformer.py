"""Unit and chemical-parity tests for MLX-accelerated 3D molecular conformer generation."""

from __future__ import annotations

import gzip

import mlx.core as mx
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom

import mlx_cluster
import mlx_cluster.conformer as conformer_pkg
from mlx_cluster import (
    ConfGenerator,
    cluster_conformers,
    get_rmsd_matrix,
    to_sdf,
)
from mlx_cluster.conformer import (
    collate_bucket,
    embed_dg_gpu,
    mmff94_energy,
    mmff94_energy_and_grad,
    mmff94_energy_terms,
    prepare_molecule,
    uff_energy,
    uff_energy_and_grad,
)
from mlx_cluster.conformer.dg import (
    _chiral_energy,
    _dg_dist_energy_and_grad,
    _etk_bonded_energy,
    _etk_lower_bound_energy_and_grad,
    check_chiral_gpu,
    dg_4d_energy_and_grad,
    etk_3d_energy_and_grad,
    init_coords_4d,
)

IBUPROFEN_SMI = "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"
NP52_CHIRAL_SMI = "C=CCc1ccc(O[C@H](C)[C@@H](O)c2ccc(OC)c(OC)c2)c(OC)c1"
NP54_4CHIRAL_SMI = "Cc1c2c(c(O)c3c(O)cccc13)C(=O)O[C@H]2[C@@H]1[C@H](O)C(=O)C(C(N)=O)=C(O)[C@H]1N(C)C"
LINEAR_AMIDE_SMI = "CC(=O)N[C@@H](Cc1ccccc1)C(=O)OC#CC#N"
EZ_CHIRAL_E_SMI = "C/C=C/C(=O)N[C@@H](Cc1ccccc1)C(=O)O"
EZ_Z_SMI = r"C/C=C\C(=O)O"
BORON_CHIRAL_SMI = "OB(O)c1ccccc1[C@H](C)O"
SELENIUM_CHIRAL_SMI = "C[Se]c1ccccc1[C@@H](C)O"


def _embed_rdkit_coords(mol: Chem.Mol, num_confs: int = 1, seed: int = 42) -> tuple[Chem.Mol, np.ndarray]:
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    AllChem.EmbedMultipleConfs(m, numConfs=num_confs, params=params)
    n = m.GetNumAtoms()
    coords = np.empty((num_confs, n, 3), dtype=np.float32)
    for c in range(num_confs):
        conf = m.GetConformer(c)
        for i in range(n):
            p = conf.GetAtomPosition(i)
            coords[c, i, 0] = p.x
            coords[c, i, 1] = p.y
            coords[c, i, 2] = p.z
    return m, coords


# ---------------------------------------------------------------------------
# 1. Exact MMFF94 & UFF Single-Point Energy & Gradient Parity vs RDKit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("smi", [LINEAR_AMIDE_SMI, IBUPROFEN_SMI, NP52_CHIRAL_SMI])
def test_mmff94_single_point_all_7_terms_and_grad_parity(smi: str):
    sys = prepare_molecule(smi, force_field="mmff94")
    assert sys.force_field_type == "mmff94"
    mol, coords_np = _embed_rdkit_coords(sys.mol, num_confs=1, seed=42)
    coords = mx.array(coords_np)

    terms = mmff94_energy_terms(coords, sys)
    mx.eval(terms)

    term_map = [
        ("bond", "Bond"),
        ("angle", "Angle"),
        ("sb", "StretchBend"),
        ("oop", "Oop"),
        ("tors", "Torsion"),
        ("vdw", "VdW"),
        ("ele", "Ele"),
    ]
    for key, rd_name in term_map:
        props = AllChem.MMFFGetMoleculeProperties(mol)
        for _, tn in term_map:
            getattr(props, f"SetMMFF{tn}Term")(tn == rd_name)
        e_rd = AllChem.MMFFGetMoleculeForceField(mol, props).CalcEnergy()
        e_mx = float(terms[key][0])
        assert abs(e_mx - e_rd) < 1e-3, f"MMFF94 term '{key}' mismatch: rd={e_rd}, mx={e_mx}"

    ff_rd = AllChem.MMFFGetMoleculeForceField(mol, AllChem.MMFFGetMoleculeProperties(mol))
    e_rd_tot = ff_rd.CalcEnergy()
    g_rd = np.asarray(ff_rd.CalcGrad(), dtype=np.float64).reshape(-1, 3)

    e_mx, g_mx = mmff94_energy_and_grad(coords, sys)
    g_ad = mx.grad(lambda x: mx.sum(mmff94_energy(x, sys)))(coords)
    mx.eval(e_mx, g_mx, g_ad)

    assert abs(float(e_mx[0]) - e_rd_tot) < 1e-3
    assert np.max(np.abs(np.asarray(g_mx[0]) - g_rd)) < 2e-2
    assert float(mx.max(mx.abs(g_mx - g_ad))) < 2e-2
    assert not bool(mx.any(mx.isnan(g_mx)))


@pytest.mark.parametrize(
    "smi,req_ff",
    [
        (BORON_CHIRAL_SMI, "mmff94"),     # Auto-fallback MMFF94 -> UFF
        (SELENIUM_CHIRAL_SMI, "mmff94"),  # Auto-fallback MMFF94 -> UFF
        ("C[Si](C)(C)OC(=O)c1ccccc1", "uff"),
        ("CP(C)C", "uff"),
        ("CC(=O)N[C@@H](Cc1ccccc1)C(=O)O", "uff"),
    ],
)
def test_uff_single_point_parity_and_auto_fallback(smi: str, req_ff: str):
    sys = prepare_molecule(smi, force_field=req_ff)
    assert sys.force_field_type == "uff"
    mol, coords_np = _embed_rdkit_coords(sys.mol, num_confs=1, seed=7)
    coords = mx.array(coords_np)

    e_rd = AllChem.UFFGetMoleculeForceField(mol, vdwThresh=100.0).CalcEnergy()
    e_mx, g_mx = uff_energy_and_grad(coords, sys)
    g_ad = mx.grad(lambda x: mx.sum(uff_energy(x, sys)))(coords)
    mx.eval(e_mx, g_mx, g_ad)

    assert abs(float(e_mx[0]) - e_rd) < 1e-3, f"UFF mismatch on {smi}: rd={e_rd}, mx={float(e_mx[0])}"
    rel_g_err = float(mx.max(mx.abs(g_mx - g_ad))) / max(1.0, float(mx.max(mx.abs(g_ad))))
    assert rel_g_err < 1e-4
    assert not bool(mx.any(mx.isnan(g_mx)))


# ---------------------------------------------------------------------------
# 2. Bucketed Multi-Molecule Padding Invariance (MMFF94 & UFF)
# ---------------------------------------------------------------------------


def test_bucket_padding_invariance_mmff94_and_uff():
    mmff_systems = [prepare_molecule(s, force_field="mmff94") for s in (LINEAR_AMIDE_SMI, IBUPROFEN_SMI, NP52_CHIRAL_SMI)]
    pos_list = [_embed_rdkit_coords(s.mol, num_confs=2, seed=11)[1] for s in mmff_systems]
    bucket = collate_bucket(mmff_systems, bucket_size=64)
    coords_pad = np.zeros((3, 2, 64, 3), dtype=np.float32)
    for m_i, p in enumerate(pos_list):
        coords_pad[m_i, :, : p.shape[1], :] = p

    e_pad, g_pad = mmff94_energy_and_grad(mx.array(coords_pad), bucket.ff_batch)
    mx.eval(e_pad, g_pad)

    for m_i, (s, p) in enumerate(zip(mmff_systems, pos_list)):
        e_single, g_single = mmff94_energy_and_grad(mx.array(p), s)
        mx.eval(e_single, g_single)
        assert np.allclose(np.asarray(e_pad[m_i]), np.asarray(e_single), atol=1e-4, rtol=1e-5)
        assert np.allclose(np.asarray(g_pad[m_i, :, : s.num_atoms, :]), np.asarray(g_single), atol=1e-4, rtol=1e-4)
        assert float(mx.max(mx.abs(g_pad[m_i, :, s.num_atoms :, :]))) == 0.0

    uff_systems = [prepare_molecule(s, force_field="uff") for s in (BORON_CHIRAL_SMI, SELENIUM_CHIRAL_SMI)]
    pos_u = [_embed_rdkit_coords(s.mol, num_confs=2, seed=13)[1] for s in uff_systems]
    bucket_u = collate_bucket(uff_systems, bucket_size=32)
    coords_u = np.zeros((2, 2, 32, 3), dtype=np.float32)
    for m_i, p in enumerate(pos_u):
        coords_u[m_i, :, : p.shape[1], :] = p

    eu_pad, gu_pad = uff_energy_and_grad(mx.array(coords_u), bucket_u.ff_batch)
    mx.eval(eu_pad, gu_pad)
    for m_i, (s, p) in enumerate(zip(uff_systems, pos_u)):
        eu_s, gu_s = uff_energy_and_grad(mx.array(p), s)
        mx.eval(eu_s, gu_s)
        assert np.allclose(np.asarray(eu_pad[m_i]), np.asarray(eu_s), atol=1e-4, rtol=1e-5)
        assert np.allclose(np.asarray(gu_pad[m_i, :, : s.num_atoms, :]), np.asarray(gu_s), atol=1e-4, rtol=1e-4)
        assert float(mx.max(mx.abs(gu_pad[m_i, :, s.num_atoms :, :]))) == 0.0


# ---------------------------------------------------------------------------
# 3. Distance-Geometry Bounds Compliance, Init Methods & Raw Chirality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("init_method", ["metric", "random_coords"])
def test_dg_bounds_compliance_and_raw_chirality(init_method: str):
    sys = prepare_molecule(NP52_CHIRAL_SMI, force_field="none")
    batch = collate_bucket([sys], include_ff=False)

    coords = embed_dg_gpu(
        sys,
        num_confs=32,
        init_method=init_method,
        use_exp_torsions=False,
        dg_max_iter=300,
        key=mx.random.key(42),
    )
    mx.eval(coords)
    assert coords.shape == (32, sys.num_atoms, 3)
    assert not bool(mx.any(mx.isnan(coords)))

    c_np = np.asarray(coords)
    diff = c_np[:, :, None, :] - c_np[:, None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    iu = np.triu_indices(sys.num_atoms, 1)
    d_pairs = dist[:, iu[0], iu[1]]
    viol = np.maximum(0.0, sys.bounds_lower[iu][None, :] - d_pairs) + np.maximum(
        0.0, d_pairs - sys.bounds_upper[iu][None, :]
    )

    assert float(viol.mean()) < 0.02
    assert float((viol < 0.15).mean()) >= 0.99

    raw_ok = check_chiral_gpu(coords[None, :, :, :], batch)
    mx.eval(raw_ok)
    assert float(mx.mean(raw_ok.astype(mx.float32))) >= 0.95


# ---------------------------------------------------------------------------
# 4. 100% Stereochemistry Retention (Chiral @/@@ and E/Z Double Bonds)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "smi",
    [IBUPROFEN_SMI, NP52_CHIRAL_SMI, NP54_4CHIRAL_SMI, EZ_CHIRAL_E_SMI, EZ_Z_SMI, BORON_CHIRAL_SMI],
)
def test_100pct_stereochemistry_retention(smi: str):
    sys = prepare_molecule(smi, force_field="mmff94")
    gen = ConfGenerator(num_confs=16, force_field="mmff94", random_state=42)
    mol_out = gen.generate(smi)

    assert isinstance(mol_out, Chem.Mol)
    assert mol_out.GetNumConformers() == 16
    assert isinstance(gen.coords_, mx.array) and gen.coords_.shape == (16, sys.num_atoms, 3)
    assert isinstance(gen.energies_, np.ndarray) and gen.energies_.shape == (16,)
    assert isinstance(gen.heavy_atom_indices_, np.ndarray)
    assert gen.clusters_ is None
    assert np.all(np.isfinite(gen.energies_))
    assert np.all(np.diff(gen.energies_) >= -1e-6)  # Energy-ordered ascending

    for cid in range(mol_out.GetNumConformers()):
        conf = mol_out.GetConformer(cid)
        assert conf.HasProp("Energy")
        assert np.isclose(conf.GetDoubleProp("Energy"), gen.energies_[cid], atol=1e-6)
        assert not conf.HasProp("Cluster_ID")

        mc = Chem.Mol(mol_out)
        Chem.AssignStereochemistryFrom3D(mc, confId=cid, replaceExistingTags=True)
        Chem.AssignStereochemistry(mc, cleanIt=True, force=True)
        for atom_idx, expected_tag in sys.expected_chiral_tags.items():
            assert mc.GetAtomWithIdx(atom_idx).GetChiralTag() == expected_tag
        for bond_idx, expected_ez in sys.expected_ez_bonds.items():
            assert mc.GetBondWithIdx(bond_idx).GetStereo() == expected_ez


# ---------------------------------------------------------------------------
# 5. Relaxation Energy Quality Delta & Geometry Sanity vs RDKit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("smi", [IBUPROFEN_SMI, NP54_4CHIRAL_SMI])
def test_mmff94_relaxation_energy_delta_and_bond_geometry(smi: str):
    sys = prepare_molecule(smi, force_field="mmff94")
    mol_init, init_pos = _embed_rdkit_coords(sys.mol, num_confs=16, seed=42)

    mol_rd = Chem.Mol(mol_init)
    rd_res = AllChem.MMFFOptimizeMoleculeConfs(mol_rd, numThreads=1, maxIters=200)
    e_rd = np.array([r[1] for r in rd_res], dtype=np.float64)

    gen = ConfGenerator(num_confs=16, force_field="mmff94", ff_max_iter=200, optimizer="lbfgs")
    opt_coords, opt_e = gen.optimize(mol_init, mx.array(init_pos))
    mx.eval(opt_coords, opt_e)

    delta_e = np.asarray(opt_e, dtype=np.float64) - e_rd
    assert float(np.median(delta_e)) <= 0.5, f"Median relaxation delta too high: {np.median(delta_e):.4f}"

    mlx_pos = np.asarray(opt_coords)
    rd_pos = np.array(
        [[[mol_rd.GetConformer(c).GetAtomPosition(i)[d] for d in range(3)] for i in range(sys.num_atoms)] for c in range(16)],
        dtype=np.float32,
    )
    b_idx = sys.mmff.bond_idx
    d_mlx = np.linalg.norm(mlx_pos[:, b_idx[:, 0]] - mlx_pos[:, b_idx[:, 1]], axis=-1)
    d_rd = np.linalg.norm(rd_pos[:, b_idx[:, 0]] - rd_pos[:, b_idx[:, 1]], axis=-1)
    bond_mae = float(np.mean(np.abs(d_mlx - d_rd)))
    assert bond_mae < 0.01, f"Bond MAE vs RDKit too high: {bond_mae:.4f} A"


# ---------------------------------------------------------------------------
# 6. End-to-End Option 1 API, Heterogeneous Batching, RMSD Pruning & Exports
# ---------------------------------------------------------------------------


def test_option1_exports_no_conformer_result():
    assert not hasattr(mlx_cluster, "ConformerResult")
    assert not hasattr(conformer_pkg, "ConformerResult")
    assert not hasattr(mlx_cluster, "ConformerGenerator")
    assert not hasattr(conformer_pkg, "ConformerGenerator")
    assert not hasattr(mlx_cluster, "write_sdf")
    assert not hasattr(conformer_pkg, "write_sdf")
    assert hasattr(mlx_cluster, "ConfGenerator")
    assert hasattr(conformer_pkg, "ConfGenerator")
    assert hasattr(mlx_cluster, "to_sdf")
    assert hasattr(conformer_pkg, "to_sdf")
    assert "ConformerResult" not in conformer_pkg.__all__
    assert "ConformerGenerator" not in conformer_pkg.__all__
    assert "write_sdf" not in conformer_pkg.__all__
    assert "ConfGenerator" in conformer_pkg.__all__
    assert "to_sdf" in conformer_pkg.__all__


def test_heterogeneous_multimol_batch_uff_fallback_and_rmsd_pruning():
    smis = [IBUPROFEN_SMI, NP52_CHIRAL_SMI, BORON_CHIRAL_SMI, SELENIUM_CHIRAL_SMI]
    gen = ConfGenerator(
        num_confs=16,
        force_field="mmff94",
        prune_rms_thresh=0.5,
        random_state=123,
    )
    mols = gen.generate(smis)
    assert isinstance(mols, list) and len(mols) == len(smis)
    assert isinstance(gen.coords_, list) and len(gen.coords_) == len(smis)
    assert isinstance(gen.energies_, list) and len(gen.energies_) == len(smis)
    assert isinstance(gen.heavy_atom_indices_, list) and len(gen.heavy_atom_indices_) == len(smis)
    assert isinstance(gen.clusters_, list) and len(gen.clusters_) == len(smis)

    for mol, coords, energies, heavy_idx, clusters in zip(
        mols, gen.coords_, gen.energies_, gen.heavy_atom_indices_, gen.clusters_
    ):
        assert isinstance(mol, Chem.Mol)
        n_kept = mol.GetNumConformers()
        assert n_kept == len(energies) == coords.shape[0] >= 1
        assert len(clusters) >= n_kept
        assert heavy_idx.ndim == 1 and heavy_idx.size > 0
        assert np.all(np.isfinite(energies))
        for cid in range(n_kept):
            conf = mol.GetConformer(cid)
            assert conf.HasProp("Energy")
            assert np.isclose(conf.GetDoubleProp("Energy"), energies[cid], atol=1e-6)
            assert conf.HasProp("Cluster_ID")
            cl_id = conf.GetIntProp("Cluster_ID")
            assert 0 <= cl_id < len(clusters)

    assert "cpu_prep_s" in gen.last_timings_
    assert "gpu_dg_s" in gen.last_timings_
    assert "gpu_ff_s" in gen.last_timings_
    assert "gpu_rmsd_s" in gen.last_timings_


def test_embed_optimize_fire_none_and_determinism():
    gen1 = ConfGenerator(num_confs=8, force_field="none", optimizer="fire", random_state=77)
    gen2 = ConfGenerator(num_confs=8, force_field="none", optimizer="fire", random_state=77)
    emb1 = gen1.embed([IBUPROFEN_SMI])
    emb2 = gen2.embed([IBUPROFEN_SMI])
    assert len(emb1) == 1 and emb1[0].shape[0] == 8
    assert np.allclose(np.asarray(emb1[0]), np.asarray(emb2[0]), atol=1e-4)

    rmsd_mat = get_rmsd_matrix(emb1[0], output="matrix")
    assert rmsd_mat.shape == (8, 8)
    clusters = cluster_conformers(emb1[0], cutoff=1.0, method="butina")
    assert sum(len(c) for c in clusters) == 8

    # ROMol input returns single Chem.Mol directly
    mol_in = Chem.MolFromSmiles(IBUPROFEN_SMI)
    gen_romol = ConfGenerator(num_confs=4, force_field="mmff94", optimizer="hybrid", random_state=0)
    mol_out = gen_romol.generate(mol_in)
    assert isinstance(mol_out, Chem.Mol)
    assert mol_out.GetNumConformers() == 4
    assert isinstance(gen_romol.coords_, mx.array) and gen_romol.coords_.shape[0] == 4

    # random_state=None draws from MLX's global RNG stream (two instances differ)
    r_a = ConfGenerator(num_confs=4, force_field="none", use_exp_torsions=False, dg_max_iter=0, random_state=None).embed([IBUPROFEN_SMI])[0]
    r_b = ConfGenerator(num_confs=4, force_field="none", use_exp_torsions=False, dg_max_iter=0, random_state=None).embed([IBUPROFEN_SMI])[0]
    assert not np.allclose(np.asarray(r_a), np.asarray(r_b))

    # dg_max_iter=0 runs strictly 0 DG iterations (returns exact 3D projection of init_coords_4d)
    sys_ibu = prepare_molecule(IBUPROFEN_SMI, force_field="none")
    b_ibu = collate_bucket([sys_ibu], include_ff=False)
    init4 = init_coords_4d(b_ibu, num_confs=4, init_method="metric", key=mx.random.key(99))
    emb0 = embed_dg_gpu(sys_ibu, num_confs=4, init_method="metric", use_exp_torsions=False, dg_max_iter=0, key=mx.random.key(99))
    mx.eval(init4, emb0)
    assert np.allclose(np.asarray(emb0), np.asarray(init4[0, :, :, :3]), atol=1e-6)


def test_dg_4d_and_etk_3d_metal_vs_pure_mlx_parity():
    sys = prepare_molecule(EZ_CHIRAL_E_SMI, force_field="none")
    batch = collate_bucket([sys], include_ff=False)

    x4 = mx.random.normal((1, 4, sys.num_atoms, 4), key=mx.random.key(17))
    e_dg_m, g_dg_m = dg_4d_energy_and_grad(x4, batch, w_chiral=1.0, w_4d=0.2)
    ed_r, gd_r = _dg_dist_energy_and_grad(x4, batch.bounds_lower, batch.bounds_upper, batch.dg_mask, batch.dg_mask, batch.atom_mask)
    e4_r = 0.5 * 0.2 * mx.sum((x4[..., 3] ** 2) * batch.atom_mask[:, None, :], axis=-1)
    ech_r = _chiral_energy(x4[..., :3], batch, include_subvol=True)
    gch_r = mx.grad(lambda z: mx.sum(_chiral_energy(z, batch, include_subvol=True)))(x4[..., :3])
    g_dg_r = mx.concatenate([gd_r[..., :3] + gch_r, gd_r[..., 3:4] + 0.2 * x4[..., 3:4]], axis=-1)
    mx.eval(e_dg_m, g_dg_m, ed_r, e4_r, ech_r, g_dg_r)
    assert float(mx.max(mx.abs(e_dg_m - (ed_r + e4_r + ech_r)))) < 1e-2
    assert float(mx.max(mx.abs(g_dg_m - g_dg_r))) / max(1.0, float(mx.max(mx.abs(g_dg_r)))) < 1e-4

    _, pos_np = _embed_rdkit_coords(sys.mol, num_confs=2, seed=21)
    x3 = mx.array(pos_np)[None, :, :, :]
    e_etk_m, g_etk_m = etk_3d_energy_and_grad(x3, batch, w_chiral=0.5)
    eb_r = _etk_bonded_energy(x3, batch, w_chiral=0.5)
    gb_r = mx.grad(lambda z: mx.sum(_etk_bonded_energy(z, batch, w_chiral=0.5)))(x3)
    elo_r, glo_r = _etk_lower_bound_energy_and_grad(x3, batch, weight=5.0)
    mx.eval(e_etk_m, g_etk_m, eb_r, gb_r, elo_r, glo_r)
    assert float(mx.max(mx.abs(e_etk_m - (eb_r + elo_r)))) < 1e-3
    assert float(mx.max(mx.abs(g_etk_m - (gb_r + glo_r)))) / max(1.0, float(mx.max(mx.abs(gb_r + glo_r)))) < 1e-4


# ---------------------------------------------------------------------------
# 7. Standalone to_sdf() Tests (.sdf, .sdf.gz, sorting, top_n, remove_hs)
# ---------------------------------------------------------------------------


def test_to_sdf_single_and_gzip_roundtrip(tmp_path):
    gen = ConfGenerator(num_confs=6, force_field="mmff94", prune_rms_thresh=0.5, random_state=42)
    mol = gen.generate(IBUPROFEN_SMI)
    n_confs = mol.GetNumConformers()
    props_before = dict(mol.GetPropsAsDict())

    # Plain .sdf
    sdf_path = tmp_path / "ibuprofen.sdf"
    written = to_sdf(mol, sdf_path)
    assert written == n_confs
    # Input Mol must NOT be mutated
    assert dict(mol.GetPropsAsDict()) == props_before
    assert not mol.HasProp("Conformer_ID")
    assert not mol.HasProp("Energy_kcal_mol")

    loaded = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]
    assert len(loaded) == n_confs
    for idx, rec in enumerate(loaded):
        assert int(rec.GetProp("Conformer_ID")) == idx
        assert np.isclose(float(rec.GetProp("Energy_kcal_mol")), gen.energies_[idx], atol=1e-4)
        assert int(rec.GetProp("Cluster_ID")) == mol.GetConformer(idx).GetIntProp("Cluster_ID")
        orig_pts = np.array([list(mol.GetConformer(idx).GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
        read_pts = np.array([list(rec.GetConformer(0).GetAtomPosition(i)) for i in range(rec.GetNumAtoms())])
        assert np.allclose(orig_pts, read_pts, atol=1e-3)

    # Gzipped .sdf.gz
    gz_path = tmp_path / "ibuprofen.sdf.gz"
    written_gz = to_sdf(mol, gz_path)
    assert written_gz == n_confs
    with gzip.open(gz_path, "rb") as fh:
        loaded_gz = [m for m in Chem.ForwardSDMolSupplier(fh, removeHs=False) if m is not None]
    assert len(loaded_gz) == n_confs
    assert np.isclose(float(loaded_gz[0].GetProp("Energy_kcal_mol")), gen.energies_[0], atol=1e-4)


def test_to_sdf_batch_sort_top_n_remove_hs_and_plain_rdkit_mol(tmp_path):
    # Batch of generated molecules with top_n & remove_hs
    gen = ConfGenerator(num_confs=5, force_field="mmff94", random_state=7)
    mols = gen.generate([IBUPROFEN_SMI, BORON_CHIRAL_SMI])

    batch_path = tmp_path / "batch_top2_no_h.sdf"
    n_written = to_sdf(mols, batch_path, sort_by_energy=True, top_n=2, remove_hs=True)
    assert n_written == 4
    # Original molecules must still keep their explicit Hs
    assert any(a.GetAtomicNum() == 1 for a in mols[0].GetAtoms())
    assert any(a.GetAtomicNum() == 1 for a in mols[1].GetAtoms())

    loaded = [m for m in Chem.SDMolSupplier(str(batch_path), removeHs=False) if m is not None]
    assert len(loaded) == 4
    assert all(all(a.GetAtomicNum() > 1 for a in rec.GetAtoms()) for rec in loaded)

    # Plain RDKit Mol without MLX props + explicit energies override + sort_by_energy=True
    plain_mol = Chem.AddHs(Chem.MolFromSmiles(IBUPROFEN_SMI))
    plain_mol, _ = _embed_rdkit_coords(plain_mol, num_confs=4, seed=9)
    custom_e = [40.0, 12.5, 25.0, 5.5]
    sorted_path = tmp_path / "plain_sorted.sdf"
    n_plain = to_sdf(plain_mol, sorted_path, energies=custom_e, sort_by_energy=True, top_n=3)
    assert n_plain == 3
    loaded_plain = [m for m in Chem.SDMolSupplier(str(sorted_path), removeHs=False) if m is not None]
    assert [int(r.GetProp("Conformer_ID")) for r in loaded_plain] == [3, 1, 2]
    assert np.allclose([float(r.GetProp("Energy_kcal_mol")) for r in loaded_plain], [5.5, 12.5, 25.0], atol=1e-4)
    assert all(not r.HasProp("Cluster_ID") for r in loaded_plain)

    # Plain RDKit Mol with NO energies and include_props=False
    bare_path = tmp_path / "plain_bare.sdf"
    assert to_sdf(plain_mol, bare_path, include_props=False) == 4
    loaded_bare = [m for m in Chem.SDMolSupplier(str(bare_path), removeHs=False) if m is not None]
    assert len(loaded_bare) == 4
    assert all(not r.HasProp("Conformer_ID") and not r.HasProp("Energy_kcal_mol") for r in loaded_bare)


def test_to_sdf_validation_errors(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles(IBUPROFEN_SMI))
    mol, _ = _embed_rdkit_coords(mol, num_confs=2, seed=1)
    out = tmp_path / "err.sdf"

    with pytest.raises(TypeError):
        to_sdf("CCO", out)
    with pytest.raises(TypeError):
        to_sdf([mol, "not_a_mol"], out)
    with pytest.raises(ValueError):
        to_sdf([], out)
    with pytest.raises(ValueError):
        to_sdf(mol, "")
    with pytest.raises(ValueError):
        to_sdf(mol, "   ")
    with pytest.raises(ValueError):
        to_sdf(mol, out, top_n=0)
    with pytest.raises(ValueError):
        to_sdf(mol, out, top_n=-2)
    with pytest.raises(ValueError):
        to_sdf(mol, out, top_n=True)
    with pytest.raises(ValueError):
        to_sdf(mol, out, energies=[1.0])  # wrong length
    with pytest.raises(ValueError):
        to_sdf([mol, mol], out, energies=[[1.0, 2.0]])  # wrong outer length


def test_invalid_arguments_raise_value_error():
    with pytest.raises(ValueError):
        ConfGenerator(num_confs=0)
    with pytest.raises(ValueError):
        ConfGenerator(force_field="amber")
    with pytest.raises(ValueError):
        ConfGenerator(init_method="invalid")
    with pytest.raises(ValueError):
        ConfGenerator(optimizer="adam")
    with pytest.raises(ValueError):
        ConfGenerator(oversample_factor=0.5)
    with pytest.raises(ValueError):
        ConfGenerator(prune_rms_thresh=-0.1)
    with pytest.raises(ValueError):
        ConfGenerator(chunk_size=0)
    with pytest.raises(ValueError):
        ConfGenerator(n_cpu=0)
    with pytest.raises(ValueError):
        ConfGenerator().generate([])
    with pytest.raises(ValueError):
        prepare_molecule("not_a_valid_smiles!!!")
    with pytest.raises(ValueError):
        prepare_molecule("C", add_hs=False)
    with pytest.raises(ValueError):
        ConfGenerator().optimize(IBUPROFEN_SMI, mx.zeros((4, 10, 3), dtype=mx.float32))

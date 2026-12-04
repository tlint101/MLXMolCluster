"""CPU RDKit preprocessing, force-field typing, and atom-count bucketing for MLX 3D conformer generation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from typing import Optional, Sequence, Union

import mlx.core as mx
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom, rdForceFieldHelpers

BUCKET_SIZES: tuple[int, ...] = (32, 64, 96, 128, 192, 256, 384, 512)

_GROUP6_ATOMIC_NUMS = frozenset({8, 16, 34, 52, 84})
_UFF_INVERSION_ATOMIC_NUMS = frozenset({6, 7, 8, 15, 33, 51, 83})
_UFF_GROUP15_W0 = {
    15: math.radians(84.4339),
    33: math.radians(86.9735),
    51: math.radians(87.7047),
    83: math.radians(90.0),
}
_MMFF_ELEC_CONST = 332.0716


@dataclass
class MMFFParams:
    """Extracted MMFF94 parameters for a single molecule."""

    bond_idx: np.ndarray        # (B, 2) int32
    bond_kb: np.ndarray         # (B,) float32
    bond_r0: np.ndarray         # (B,) float32

    angle_idx: np.ndarray       # (A, 3) int32
    angle_ka: np.ndarray        # (A,) float32
    angle_theta0: np.ndarray    # (A,) float32 (degrees)
    angle_is_linear: np.ndarray # (A,) float32 (0.0 or 1.0)
    angle_kba_ijk: np.ndarray   # (A,) float32 fused stretch-bend kba_ijk (0 if none)
    angle_kba_kji: np.ndarray   # (A,) float32 fused stretch-bend kba_kji (0 if none)
    angle_r0_ij: np.ndarray     # (A,) float32 equilibrium r0(i,j)
    angle_r0_kj: np.ndarray     # (A,) float32 equilibrium r0(k,j)

    sb_idx: np.ndarray          # (SB, 3) int32
    sb_kba_ijk: np.ndarray      # (SB,) float32
    sb_kba_kji: np.ndarray      # (SB,) float32
    sb_r0_ij: np.ndarray        # (SB,) float32
    sb_r0_kj: np.ndarray        # (SB,) float32
    sb_theta0: np.ndarray       # (SB,) float32 (degrees)

    oop_idx: np.ndarray         # (O, 4) int32 (i, j, k, l) with j central
    oop_koop: np.ndarray        # (O,) float32

    tors_idx: np.ndarray        # (T, 4) int32
    tors_v1: np.ndarray         # (T,) float32
    tors_v2: np.ndarray         # (T,) float32
    tors_v3: np.ndarray         # (T,) float32

    bond_mask_mat: np.ndarray   # (N, N) float32 symmetric 1-2 pair mask
    bond_kb_mat: np.ndarray     # (N, N) float32 symmetric 1-2 force constant
    bond_r0_mat: np.ndarray     # (N, N) float32 symmetric 1-2 eq length (1.0 where masked)
    nb_mask: np.ndarray         # (N, N) float32 symmetric off-diag (d_top >= 3)
    vdw_rstar: np.ndarray       # (N, N) float32 (1.0 where masked)
    vdw_eps: np.ndarray         # (N, N) float32 (0.0 where masked)
    ele_qq_scaled: np.ndarray   # (N, N) float32 (s_ij * 332.0716 * q_i * q_j / D)
    diel_model: int = 1         # 1 = constant dielectric, 2 = distance-dependent


@dataclass
class UFFParams:
    """Extracted UFF parameters for a single molecule."""

    bond_idx: np.ndarray        # (B, 2) int32
    bond_kb: np.ndarray         # (B,) float32
    bond_r0: np.ndarray         # (B,) float32

    angle_idx: np.ndarray       # (A, 3) int32
    angle_ka: np.ndarray        # (A,) float32
    angle_order: np.ndarray     # (A,) int32 (0, 1, 3, 4)
    angle_c0: np.ndarray        # (A,) float32
    angle_c1: np.ndarray        # (A,) float32
    angle_c2: np.ndarray        # (A,) float32

    tors_idx: np.ndarray        # (T, 4) int32
    tors_v: np.ndarray          # (T,) float32 (already divided by num_torsions_on_bond)
    tors_order: np.ndarray      # (T,) int32 (2, 3, 6)
    tors_cos_np0: np.ndarray    # (T,) float32 (+1.0 or -1.0)

    inv_idx: np.ndarray         # (I, 4) int32 (i, j, k, l) with j central
    inv_k: np.ndarray           # (I,) float32
    inv_c0: np.ndarray          # (I,) float32
    inv_c1: np.ndarray          # (I,) float32
    inv_c2: np.ndarray          # (I,) float32

    bond_mask_mat: np.ndarray   # (N, N) float32 symmetric 1-2 pair mask
    bond_kb_mat: np.ndarray     # (N, N) float32 symmetric 1-2 force constant
    bond_r0_mat: np.ndarray     # (N, N) float32 symmetric 1-2 eq length (1.0 where masked)
    nb_mask: np.ndarray         # (N, N) float32 symmetric off-diag (d_top >= 3)
    vdw_x: np.ndarray           # (N, N) float32 (1.0 where masked)
    vdw_D: np.ndarray           # (N, N) float32 (0.0 where masked)


@dataclass
class MolSystem:
    """Complete CPU-extracted representation of one molecule for GPU conformer generation."""

    mol: Chem.Mol
    num_atoms: int
    heavy_atom_indices: np.ndarray  # (N_h,) int32
    force_field_type: str           # "mmff94" | "uff" | "none"

    # Distance-geometry bounds (symmetric, 0 on diagonal)
    bounds_lower: np.ndarray        # (N, N) float32
    bounds_upper: np.ndarray        # (N, N) float32
    dg_mask: np.ndarray             # (N, N) float32 (1.0 for i != j, 0.0 on diag)
    dg_upper_basin_mask: np.ndarray # (N, N) float32 (1.0 if i != j and u - l < 5.0)
    box_radius: float               # max(U) / 2.0

    # Chiral tetrahedral constraints
    chiral_idx: np.ndarray          # (C, 4) int32 (n0, n1, n2, n3) or (n0, n1, n2, c)
    chiral_center: np.ndarray       # (C,) int32 central atom index
    chiral_is_4coord: np.ndarray    # (C,) float32 (1.0 if 4-coord, 0.0 if 3-coord)
    chiral_vol_lo: np.ndarray       # (C,) float32
    chiral_vol_hi: np.ndarray       # (C,) float32
    chiral_sign: np.ndarray         # (C,) float32 (+1.0 CCW, -1.0 CW)
    chiral_subvol_min: np.ndarray   # (C,) float32 minimum sub-tetrahedron signed volume

    # E/Z double-bond stereochemistry constraints
    ez_idx: np.ndarray              # (EZ, 4) int32 (i, j, k, l)
    ez_target_cos: np.ndarray       # (EZ,) float32 (+1.0 for Z/cis, -1.0 for E/trans)

    # ETKDGv3 Stage 3 terms
    etk_tors_idx: np.ndarray        # (TE, 4) int32
    etk_tors_V: np.ndarray          # (TE, 6) float32
    etk_tors_signs: np.ndarray      # (TE, 6) float32

    etk_imp_idx: np.ndarray         # (IE, 4) int32 (i, j, k, l) with j planar center
    etk_imp_k: np.ndarray           # (IE,) float32

    etk_dist_idx: np.ndarray        # (DE, 2) int32 rigid 1-2, 1-3, 1-4 flat-bottom pairs
    etk_dist_lo: np.ndarray         # (DE,) float32
    etk_dist_hi: np.ndarray         # (DE,) float32
    etk_dist_k: np.ndarray          # (DE,) float32

    # Reference stereochemistry for CPU verification
    expected_chiral_tags: dict[int, Chem.ChiralType]
    expected_ez_bonds: dict[int, Chem.BondStereo]
    has_macrocycle: bool = False

    mmff: Optional[MMFFParams] = None
    uff: Optional[UFFParams] = None


@dataclass
class GPUFFBatch:
    """GPU MLX tensors for batched MMFF94 or UFF evaluation.

    All dense arrays have shape ``(M, N_pad, N_pad)`` and sparse interaction arrays
    have shape ``(M, T_pad, ...)`` where ``M`` is the number of distinct molecules
    in the bucket (``M = 1`` for zero-padded single-molecule mode).
    """

    ff_type: str  # "mmff94" | "uff" | "none"
    num_mols: int
    n_pad: int
    atom_mask: mx.array  # (M, N_pad)

    # Common dense pairwise (1-2 bonds + nonbonded)
    bond_mask_mat: Optional[mx.array] = None
    bond_kb_mat: Optional[mx.array] = None
    bond_r0_mat: Optional[mx.array] = None
    nb_mask: Optional[mx.array] = None

    # MMFF94 tensors
    bond_idx: Optional[mx.array] = None
    bond_kb: Optional[mx.array] = None
    bond_r0: Optional[mx.array] = None
    bond_mask: Optional[mx.array] = None

    angle_idx: Optional[mx.array] = None
    angle_ka: Optional[mx.array] = None
    angle_theta0: Optional[mx.array] = None
    angle_is_linear: Optional[mx.array] = None
    angle_kba_ijk: Optional[mx.array] = None
    angle_kba_kji: Optional[mx.array] = None
    angle_r0_ij: Optional[mx.array] = None
    angle_r0_kj: Optional[mx.array] = None
    angle_mask: Optional[mx.array] = None

    sb_idx: Optional[mx.array] = None
    sb_kba_ijk: Optional[mx.array] = None
    sb_kba_kji: Optional[mx.array] = None
    sb_r0_ij: Optional[mx.array] = None
    sb_r0_kj: Optional[mx.array] = None
    sb_theta0: Optional[mx.array] = None
    sb_mask: Optional[mx.array] = None

    oop_idx: Optional[mx.array] = None
    oop_koop: Optional[mx.array] = None
    oop_mask: Optional[mx.array] = None

    tors_idx: Optional[mx.array] = None
    tors_v1: Optional[mx.array] = None
    tors_v2: Optional[mx.array] = None
    tors_v3: Optional[mx.array] = None
    tors_mask: Optional[mx.array] = None

    vdw_rstar: Optional[mx.array] = None
    vdw_eps: Optional[mx.array] = None
    ele_qq_scaled: Optional[mx.array] = None
    diel_model: int = 1

    # UFF-specific tensors
    uff_angle_order: Optional[mx.array] = None
    uff_angle_c0: Optional[mx.array] = None
    uff_angle_c1: Optional[mx.array] = None
    uff_angle_c2: Optional[mx.array] = None

    uff_tors_v: Optional[mx.array] = None
    uff_tors_order: Optional[mx.array] = None
    uff_tors_cos_np0: Optional[mx.array] = None

    uff_inv_idx: Optional[mx.array] = None
    uff_inv_k: Optional[mx.array] = None
    uff_inv_c0: Optional[mx.array] = None
    uff_inv_c1: Optional[mx.array] = None
    uff_inv_c2: Optional[mx.array] = None
    uff_inv_mask: Optional[mx.array] = None

    uff_vdw_x: Optional[mx.array] = None
    uff_vdw_D: Optional[mx.array] = None


@dataclass
class BucketBatch:
    """Collated GPU batch of ``M`` molecules padded to ``N_pad`` atoms."""

    systems: list[MolSystem]
    num_mols: int
    n_pad: int
    num_atoms: mx.array            # (M,) float32 valid atom counts
    atom_mask: mx.array            # (M, N_pad) float32 (1.0 valid, 0.0 padded)

    # DG bounds
    bounds_lower: mx.array         # (M, N_pad, N_pad) float32
    bounds_upper: mx.array         # (M, N_pad, N_pad) float32
    dg_mask: mx.array              # (M, N_pad, N_pad) float32
    dg_upper_basin_mask: mx.array  # (M, N_pad, N_pad) float32
    box_radius: mx.array           # (M,) float32

    # Chiral sets
    chiral_idx: mx.array           # (M, C_pad, 4) int32
    chiral_center: mx.array        # (M, C_pad) int32
    chiral_is_4coord: mx.array     # (M, C_pad) float32
    chiral_vol_lo: mx.array        # (M, C_pad) float32
    chiral_vol_hi: mx.array        # (M, C_pad) float32
    chiral_sign: mx.array          # (M, C_pad) float32
    chiral_subvol_min: mx.array    # (M, C_pad) float32
    chiral_mask: mx.array          # (M, C_pad) float32
    has_chiral: bool

    # E/Z double-bond constraints
    ez_idx: mx.array               # (M, EZ_pad, 4) int32
    ez_target_cos: mx.array        # (M, EZ_pad) float32
    ez_mask: mx.array              # (M, EZ_pad) float32
    has_ez: bool

    # ETKDG Stage 3
    etk_tors_idx: mx.array         # (M, TE_pad, 4) int32
    etk_tors_V: mx.array           # (M, TE_pad, 6) float32
    etk_tors_signs: mx.array       # (M, TE_pad, 6) float32
    etk_tors_mask: mx.array        # (M, TE_pad) float32
    has_etk_tors: bool

    etk_imp_idx: mx.array          # (M, IE_pad, 4) int32
    etk_imp_k: mx.array            # (M, IE_pad) float32
    etk_imp_mask: mx.array         # (M, IE_pad) float32
    has_etk_imp: bool

    etk_dist_idx: mx.array         # (M, DE_pad, 2) int32
    etk_dist_lo: mx.array          # (M, DE_pad) float32
    etk_dist_hi: mx.array          # (M, DE_pad) float32
    etk_dist_k: mx.array           # (M, DE_pad) float32
    etk_dist_mask: mx.array        # (M, DE_pad) float32
    has_etk_dist: bool

    ff_batch: Optional[GPUFFBatch] = None


def select_bucket_size(num_atoms: int) -> int:
    """Return the smallest bucket size ``>= num_atoms`` from ``BUCKET_SIZES``."""
    for b in BUCKET_SIZES:
        if num_atoms <= b:
            return b
    # Dynamic multiple of 128 for extremely large systems (> 512 atoms)
    return int(((num_atoms + 127) // 128) * 128)


def _cayley_menger_parallelepiped_vol(dmat: np.ndarray, pts: Sequence[int]) -> float:
    """Compute nominal parallelepiped volume |V| = 6 * V_tet from pairwise distances of 4 atoms."""
    i0, i1, i2, i3 = pts
    d01 = float(dmat[i0, i1]) ** 2
    d02 = float(dmat[i0, i2]) ** 2
    d03 = float(dmat[i0, i3]) ** 2
    d12 = float(dmat[i1, i2]) ** 2
    d13 = float(dmat[i1, i3]) ** 2
    d23 = float(dmat[i2, i3]) ** 2
    cm = np.array(
        [
            [0.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, d01, d02, d03],
            [1.0, d01, 0.0, d12, d13],
            [1.0, d02, d12, 0.0, d23],
            [1.0, d03, d13, d23, 0.0],
        ],
        dtype=np.float64,
    )
    det_cm = float(np.linalg.det(cm))
    if det_cm <= 0.0:
        return 0.0
    return math.sqrt(det_cm / 8.0)


def _extract_chiral_sets(
    mol: Chem.Mol,
    bounds_lower: np.ndarray,
    bounds_upper: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[int, Chem.ChiralType],
]:
    """Extract tetrahedral chiral volume sets matching RDKit's AssignStereochemistryFrom3D convention."""
    mid = 0.5 * (bounds_lower + bounds_upper)
    chiral_idx = []
    chiral_center = []
    chiral_is_4coord = []
    chiral_vol_lo = []
    chiral_vol_hi = []
    chiral_sign = []
    chiral_subvol_min = []
    expected_tags: dict[int, Chem.ChiralType] = {}

    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        if tag not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            continue
        c_idx = atom.GetIdx()
        # Bond-order neighbors strictly match RDKit's internal CW/CCW definition
        nbrs = [b.GetOtherAtomIdx(c_idx) for b in atom.GetBonds()]
        if len(nbrs) == 4:
            pts = (nbrs[0], nbrs[1], nbrs[2], nbrs[3])
            is_4 = 1.0
        elif len(nbrs) == 3:
            pts = (nbrs[0], nbrs[1], nbrs[2], c_idx)
            is_4 = 0.0
        else:
            continue

        expected_tags[c_idx] = tag
        v_nom = _cayley_menger_parallelepiped_vol(mid, pts)
        if v_nom < 0.5:
            v_nom = 5.0 if is_4 > 0.5 else 1.5
        lo_mag = max(0.5, 0.70 * v_nom)
        hi_mag = max(lo_mag + 10.0, 2.0 * v_nom + 20.0)
        sub_min = max(0.08, 0.08 * v_nom) if is_4 > 0.5 else 0.0

        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            v_lo, v_hi, sign = lo_mag, hi_mag, 1.0
        else:
            v_lo, v_hi, sign = -hi_mag, -lo_mag, -1.0

        chiral_idx.append(pts)
        chiral_center.append(c_idx)
        chiral_is_4coord.append(is_4)
        chiral_vol_lo.append(v_lo)
        chiral_vol_hi.append(v_hi)
        chiral_sign.append(sign)
        chiral_subvol_min.append(sub_min)

    if not chiral_idx:
        return (
            np.zeros((0, 4), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            expected_tags,
        )

    return (
        np.asarray(chiral_idx, dtype=np.int32),
        np.asarray(chiral_center, dtype=np.int32),
        np.asarray(chiral_is_4coord, dtype=np.float32),
        np.asarray(chiral_vol_lo, dtype=np.float32),
        np.asarray(chiral_vol_hi, dtype=np.float32),
        np.asarray(chiral_sign, dtype=np.float32),
        np.asarray(chiral_subvol_min, dtype=np.float32),
        expected_tags,
    )


def _extract_ez_stereo(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, dict[int, Chem.BondStereo]]:
    """Extract E/Z (cis/trans) double-bond dihedral targets and expected RDKit stereo tags."""
    ez_idx = []
    ez_target = []
    expected_ez: dict[int, Chem.BondStereo] = {}

    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        stereo = bond.GetStereo()
        if stereo not in (
            Chem.BondStereo.STEREOZ,
            Chem.BondStereo.STEREOE,
            Chem.BondStereo.STEREOCIS,
            Chem.BondStereo.STEREOTRANS,
        ):
            continue
        s_atoms = list(bond.GetStereoAtoms())
        if len(s_atoms) != 2:
            continue
        j = bond.GetBeginAtomIdx()
        k = bond.GetEndAtomIdx()
        a0, a1 = s_atoms[0], s_atoms[1]
        # Ensure a0 is bonded to j and a1 is bonded to k
        if mol.GetBondBetweenAtoms(a0, j) is None:
            a0, a1 = a1, a0
        if mol.GetBondBetweenAtoms(a0, j) is None or mol.GetBondBetweenAtoms(a1, k) is None:
            continue
        expected_ez[bond.GetIdx()] = stereo
        target_cos = 1.0 if stereo in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS) else -1.0
        ez_idx.append((a0, j, k, a1))
        ez_target.append(target_cos)

    if not ez_idx:
        return (
            np.zeros((0, 4), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            expected_ez,
        )
    return (
        np.asarray(ez_idx, dtype=np.int32),
        np.asarray(ez_target, dtype=np.float32),
        expected_ez,
    )


def _extract_etkdg_terms(
    mol: Chem.Mol,
    bounds_lower: np.ndarray,
    bounds_upper: np.ndarray,
    dmat: np.ndarray,
    use_exp_torsions: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Extract ETKDGv3 experimental torsions, sp2 improper planarity centers, and flat-bottom distances."""
    # 1. Experimental CSD torsions (M6)
    tors_idx_list = []
    tors_v_list = []
    tors_s_list = []
    if use_exp_torsions:
        etkdg_params = rdDistGeom.ETKDGv3()
        exp_tors = rdDistGeom.GetExperimentalTorsions(mol, etkdg_params)
        for t in exp_tors:
            a_idx = list(t["atomIndices"])
            if len(a_idx) != 4:
                continue
            v_vals = list(t["V"])
            s_vals = list(t["signs"])
            if len(v_vals) < 6:
                v_vals = v_vals + [0.0] * (6 - len(v_vals))
            if len(s_vals) < 6:
                s_vals = s_vals + [1] * (6 - len(s_vals))
            if any(abs(v) > 1e-8 for v in v_vals[:6]):
                tors_idx_list.append(a_idx)
                tors_v_list.append(v_vals[:6])
                tors_s_list.append(s_vals[:6])

    if tors_idx_list:
        etk_tors_idx = np.asarray(tors_idx_list, dtype=np.int32)
        etk_tors_V = np.asarray(tors_v_list, dtype=np.float32)
        etk_tors_signs = np.asarray(tors_s_list, dtype=np.float32)
    else:
        etk_tors_idx = np.zeros((0, 4), dtype=np.int32)
        etk_tors_V = np.zeros((0, 6), dtype=np.float32)
        etk_tors_signs = np.zeros((0, 6), dtype=np.float32)

    # 2. Trigonal sp2 improper planarity centers
    imp_idx_list = []
    imp_k_list = []
    for atom in mol.GetAtoms():
        if atom.GetHybridization() != Chem.HybridizationType.SP2:
            continue
        nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
        if len(nbrs) != 3:
            continue
        j = atom.GetIdx()
        atnum = atom.GetAtomicNum()
        if atnum in (6, 7, 8, 5):
            # Stronger planarity restraint for carbonyl/aromatic/amide centers
            k_inv = 20.0 if (atnum == 6 and any(mol.GetAtomWithIdx(n).GetAtomicNum() == 8 for n in nbrs)) else 10.0
            i, k, l = nbrs
            imp_idx_list.append((i, j, k, l))
            imp_k_list.append(k_inv)

    if imp_idx_list:
        etk_imp_idx = np.asarray(imp_idx_list, dtype=np.int32)
        etk_imp_k = np.asarray(imp_k_list, dtype=np.float32)
    else:
        etk_imp_idx = np.zeros((0, 4), dtype=np.int32)
        etk_imp_k = np.zeros((0,), dtype=np.float32)

    # 3. Rigid flat-bottom distance constraints (1-2, 1-3, and tight 1-4 pairs)
    n = mol.GetNumAtoms()
    dist_idx_list = []
    dist_lo_list = []
    dist_hi_list = []
    dist_k_list = []
    for i in range(n):
        for j in range(i + 1, n):
            td = int(dmat[i, j])
            if td == 1:
                dist_idx_list.append((i, j))
                dist_lo_list.append(bounds_lower[i, j])
                dist_hi_list.append(bounds_upper[i, j])
                dist_k_list.append(100.0)
            elif td == 2:
                dist_idx_list.append((i, j))
                dist_lo_list.append(bounds_lower[i, j])
                dist_hi_list.append(bounds_upper[i, j])
                dist_k_list.append(100.0)
            elif td == 3 and (bounds_upper[i, j] - bounds_lower[i, j]) < 0.35:
                # Rigid 1-4 (aromatic rings, double bonds, amides)
                dist_idx_list.append((i, j))
                dist_lo_list.append(bounds_lower[i, j])
                dist_hi_list.append(bounds_upper[i, j])
                dist_k_list.append(50.0)

    if dist_idx_list:
        etk_dist_idx = np.asarray(dist_idx_list, dtype=np.int32)
        etk_dist_lo = np.asarray(dist_lo_list, dtype=np.float32)
        etk_dist_hi = np.asarray(dist_hi_list, dtype=np.float32)
        etk_dist_k = np.asarray(dist_k_list, dtype=np.float32)
    else:
        etk_dist_idx = np.zeros((0, 2), dtype=np.int32)
        etk_dist_lo = np.zeros((0,), dtype=np.float32)
        etk_dist_hi = np.zeros((0,), dtype=np.float32)
        etk_dist_k = np.zeros((0,), dtype=np.float32)

    return (
        etk_tors_idx,
        etk_tors_V,
        etk_tors_signs,
        etk_imp_idx,
        etk_imp_k,
        etk_dist_idx,
        etk_dist_lo,
        etk_dist_hi,
        etk_dist_k,
    )


def _extract_mmff94_params(mol: Chem.Mol, dmat: np.ndarray) -> Optional[MMFFParams]:
    """Extract all 7 exact MMFF94 parameter tables via RDKit's MMFFGetMoleculeProperties."""
    props = AllChem.MMFFGetMoleculeProperties(mol)
    if props is None:
        return None

    n = mol.GetNumAtoms()
    # 1. Bonds (both COO list and dense symmetric 1-2 matrix for fused pairwise GEMM)
    bond_idx = []
    bond_kb = []
    bond_r0 = []
    bond_mask_mat = np.zeros((n, n), dtype=np.float32)
    bond_kb_mat = np.zeros((n, n), dtype=np.float32)
    bond_r0_mat = np.ones((n, n), dtype=np.float32)
    r0_lookup: dict[tuple[int, int], float] = {}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        res = props.GetMMFFBondStretchParams(mol, i, j)
        if res is None:
            continue
        _, kb, r0 = res
        bond_idx.append((i, j))
        bond_kb.append(kb)
        bond_r0.append(r0)
        bond_mask_mat[i, j] = 1.0
        bond_mask_mat[j, i] = 1.0
        bond_kb_mat[i, j] = kb
        bond_kb_mat[j, i] = kb
        bond_r0_mat[i, j] = r0
        bond_r0_mat[j, i] = r0
        r0_lookup[(i, j)] = r0
        r0_lookup[(j, i)] = r0

    # 2. Angles & 3. Stretch-Bend (fused into angle arrays to avoid duplicate gather/atan2!)
    angle_idx = []
    angle_ka = []
    angle_theta0 = []
    angle_is_linear = []
    angle_kba_ijk = []
    angle_kba_kji = []
    angle_r0_ij = []
    angle_r0_kj = []

    sb_idx = []
    sb_kba_ijk = []
    sb_kba_kji = []
    sb_r0_ij = []
    sb_r0_kj = []
    sb_theta0 = []

    # 4. OOP bend (all 3 cyclic permutations per trigonal atom)
    oop_idx = []
    oop_koop = []

    for j in range(n):
        atom_j = mol.GetAtomWithIdx(j)
        nbrs = [a.GetIdx() for a in atom_j.GetNeighbors()]
        is_sp = atom_j.GetHybridization() == Chem.HybridizationType.SP
        deg = len(nbrs)
        for a in range(deg):
            for b in range(a + 1, deg):
                i, k = nbrs[a], nbrs[b]
                ang = props.GetMMFFAngleBendParams(mol, i, j, k)
                if ang is None:
                    continue
                _, ka, theta0 = ang
                is_lin = is_sp or abs(theta0 - 180.0) < 1e-3
                angle_idx.append((i, j, k))
                angle_ka.append(ka)
                angle_theta0.append(theta0)
                angle_is_linear.append(1.0 if is_lin else 0.0)

                k_ijk = 0.0
                k_kji = 0.0
                r0_ij_val = r0_lookup.get((i, j), 1.0)
                r0_kj_val = r0_lookup.get((k, j), 1.0)
                if not is_lin:
                    sb = props.GetMMFFStretchBendParams(mol, i, j, k)
                    if sb is not None:
                        _, kba_ijk, kba_kji = sb
                        if abs(kba_ijk) > 1e-12 or abs(kba_kji) > 1e-12:
                            if (i, j) in r0_lookup and (k, j) in r0_lookup:
                                k_ijk = kba_ijk
                                k_kji = kba_kji
                                sb_idx.append((i, j, k))
                                sb_kba_ijk.append(kba_ijk)
                                sb_kba_kji.append(kba_kji)
                                sb_r0_ij.append(r0_ij_val)
                                sb_r0_kj.append(r0_kj_val)
                                sb_theta0.append(theta0)
                angle_kba_ijk.append(k_ijk)
                angle_kba_kji.append(k_kji)
                angle_r0_ij.append(r0_ij_val)
                angle_r0_kj.append(r0_kj_val)

        if deg == 3:
            i, k, l = nbrs
            for a, b, c in ((i, k, l), (k, l, i), (l, i, k)):
                koop = props.GetMMFFOopBendParams(mol, a, j, b, c)
                if koop is not None and abs(koop) > 1e-12:
                    oop_idx.append((a, j, b, c))
                    oop_koop.append(koop)

    # 5. Torsions
    tors_idx = []
    tors_v1 = []
    tors_v2 = []
    tors_v3 = []
    for bond in mol.GetBonds():
        j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        nbrs_j = [a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors() if a.GetIdx() != k]
        nbrs_k = [a.GetIdx() for a in mol.GetAtomWithIdx(k).GetNeighbors() if a.GetIdx() != j]
        for i in nbrs_j:
            for l in nbrs_k:
                if i == l:
                    continue
                res = props.GetMMFFTorsionParams(mol, i, j, k, l)
                if res is None:
                    continue
                _, v1, v2, v3 = res
                if abs(v1) > 1e-12 or abs(v2) > 1e-12 or abs(v3) > 1e-12:
                    tors_idx.append((i, j, k, l))
                    tors_v1.append(v1)
                    tors_v2.append(v2)
                    tors_v3.append(v3)

    # 6 & 7. Non-bonded vdW & Electrostatic (symmetric matrices with d_top >= 3)
    nb_mask = np.zeros((n, n), dtype=np.float32)
    vdw_rstar = np.ones((n, n), dtype=np.float32)
    vdw_eps = np.zeros((n, n), dtype=np.float32)
    ele_qq_scaled = np.zeros((n, n), dtype=np.float32)

    charges = np.array([props.GetMMFFPartialCharge(i) for i in range(n)], dtype=np.float64)
    diel_const = float(props.GetMMFFDielectricConstant())
    diel_model = int(props.GetMMFFDielectricModel())
    ele_prefactor = _MMFF_ELEC_CONST / diel_const

    for i in range(n):
        qi = charges[i]
        for j in range(i + 1, n):
            td = dmat[i, j]
            if td < 3:
                continue
            nb_mask[i, j] = 1.0
            nb_mask[j, i] = 1.0
            vdw = props.GetMMFFVdWParams(i, j)
            if vdw is not None:
                _, _, rstar, eps = vdw
                if rstar > 0.0 and eps > 0.0:
                    vdw_rstar[i, j] = rstar
                    vdw_rstar[j, i] = rstar
                    vdw_eps[i, j] = eps
                    vdw_eps[j, i] = eps
            qj = charges[j]
            if qi != 0.0 and qj != 0.0:
                scale = 0.75 if td == 3 else 1.0
                qq = scale * ele_prefactor * qi * qj
                ele_qq_scaled[i, j] = qq
                ele_qq_scaled[j, i] = qq

    def _arr_i(lst, cols):
        return np.asarray(lst, dtype=np.int32) if lst else np.zeros((0, cols), dtype=np.int32)

    def _arr_f(lst):
        return np.asarray(lst, dtype=np.float32) if lst else np.zeros((0,), dtype=np.float32)

    return MMFFParams(
        bond_idx=_arr_i(bond_idx, 2),
        bond_kb=_arr_f(bond_kb),
        bond_r0=_arr_f(bond_r0),
        angle_idx=_arr_i(angle_idx, 3),
        angle_ka=_arr_f(angle_ka),
        angle_theta0=_arr_f(angle_theta0),
        angle_is_linear=_arr_f(angle_is_linear),
        angle_kba_ijk=_arr_f(angle_kba_ijk),
        angle_kba_kji=_arr_f(angle_kba_kji),
        angle_r0_ij=_arr_f(angle_r0_ij),
        angle_r0_kj=_arr_f(angle_r0_kj),
        sb_idx=_arr_i(sb_idx, 3),
        sb_kba_ijk=_arr_f(sb_kba_ijk),
        sb_kba_kji=_arr_f(sb_kba_kji),
        sb_r0_ij=_arr_f(sb_r0_ij),
        sb_r0_kj=_arr_f(sb_r0_kj),
        sb_theta0=_arr_f(sb_theta0),
        oop_idx=_arr_i(oop_idx, 4),
        oop_koop=_arr_f(oop_koop),
        tors_idx=_arr_i(tors_idx, 4),
        tors_v1=_arr_f(tors_v1),
        tors_v2=_arr_f(tors_v2),
        tors_v3=_arr_f(tors_v3),
        bond_mask_mat=bond_mask_mat,
        bond_kb_mat=bond_kb_mat,
        bond_r0_mat=bond_r0_mat,
        nb_mask=nb_mask,
        vdw_rstar=vdw_rstar,
        vdw_eps=vdw_eps,
        ele_qq_scaled=ele_qq_scaled,
        diel_model=diel_model,
    )


def _extract_uff_params(mol: Chem.Mol, dmat: np.ndarray) -> Optional[UFFParams]:
    """Extract all 5 exact UFF parameter tables matching RDKit's UFF Builder."""
    if not AllChem.UFFHasAllMoleculeParams(mol):
        return None

    n = mol.GetNumAtoms()
    # 1. Bonds (COO + dense symmetric 1-2 matrix)
    bond_idx = []
    bond_kb = []
    bond_r0 = []
    bond_mask_mat = np.zeros((n, n), dtype=np.float32)
    bond_kb_mat = np.zeros((n, n), dtype=np.float32)
    bond_r0_mat = np.ones((n, n), dtype=np.float32)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        res = rdForceFieldHelpers.GetUFFBondStretchParams(mol, i, j)
        if res is None:
            continue
        kb, r0 = res
        bond_idx.append((i, j))
        bond_kb.append(kb)
        bond_r0.append(r0)
        bond_mask_mat[i, j] = 1.0
        bond_mask_mat[j, i] = 1.0
        bond_kb_mat[i, j] = kb
        bond_kb_mat[j, i] = kb
        bond_r0_mat[i, j] = r0
        bond_r0_mat[j, i] = r0

    # 2. Angles
    angle_idx = []
    angle_ka = []
    angle_order = []
    angle_c0 = []
    angle_c1 = []
    angle_c2 = []

    # 4. Inversions
    inv_idx = []
    inv_k = []
    inv_c0 = []
    inv_c1 = []
    inv_c2 = []

    for j in range(n):
        atom_j = mol.GetAtomWithIdx(j)
        hyb = atom_j.GetHybridization()
        nbrs = [a.GetIdx() for a in atom_j.GetNeighbors()]
        deg = len(nbrs)
        for a in range(deg):
            for b in range(a + 1, deg):
                i, k = nbrs[a], nbrs[b]
                res = rdForceFieldHelpers.GetUFFAngleBendParams(mol, i, j, k)
                if res is None:
                    continue
                ka, theta0_deg = res
                t0 = math.radians(theta0_deg)
                if hyb == Chem.HybridizationType.SP:
                    order = 1
                    c0 = c1 = c2 = 0.0
                elif hyb == Chem.HybridizationType.SP2:
                    order = 3
                    c0 = c1 = c2 = 0.0
                elif hyb == Chem.HybridizationType.SP3D2:
                    order = 4
                    c0 = c1 = c2 = 0.0
                else:
                    order = 0
                    sin_t0 = math.sin(t0)
                    cos_t0 = math.cos(t0)
                    if abs(sin_t0) < 1e-6:
                        order = 1
                        c0 = c1 = c2 = 0.0
                    else:
                        c2 = 1.0 / (4.0 * sin_t0 * sin_t0)
                        c1 = -4.0 * c2 * cos_t0
                        c0 = c2 * (2.0 * cos_t0 * cos_t0 + 1.0)
                angle_idx.append((i, j, k))
                angle_ka.append(ka)
                angle_order.append(order)
                angle_c0.append(c0)
                angle_c1.append(c1)
                angle_c2.append(c2)

        atnum = atom_j.GetAtomicNum()
        if deg == 3 and atnum in _UFF_INVERSION_ATOMIC_NUMS:
            if atnum in (6, 7, 8) and hyb != Chem.HybridizationType.SP2:
                continue
            i, k, l = nbrs
            if atnum in _UFF_GROUP15_W0:
                w0 = _UFF_GROUP15_W0[atnum]
                ic2 = 1.0
                ic1 = -4.0 * math.cos(w0)
                ic0 = -(ic1 * math.cos(w0) + ic2 * math.cos(2.0 * w0))
            else:
                ic0, ic1, ic2 = 1.0, -1.0, 0.0
            for a, b, c in ((i, k, l), (k, l, i), (l, i, k)):
                k_inv = rdForceFieldHelpers.GetUFFInversionParams(mol, a, j, b, c)
                if k_inv is not None and abs(k_inv) > 1e-12:
                    inv_idx.append((a, j, b, c))
                    inv_k.append(k_inv)
                    inv_c0.append(ic0)
                    inv_c1.append(ic1)
                    inv_c2.append(ic2)

    # 3. Torsions (exact RDKit UFF Builder rules)
    tors_idx = []
    tors_v = []
    tors_order = []
    tors_cos_np0 = []
    for bond in mol.GetBonds():
        j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        aj, ak = mol.GetAtomWithIdx(j), mol.GetAtomWithIdx(k)
        hj, hk = aj.GetHybridization(), ak.GetHybridization()
        if hj not in (Chem.HybridizationType.SP2, Chem.HybridizationType.SP3):
            continue
        if hk not in (Chem.HybridizationType.SP2, Chem.HybridizationType.SP3):
            continue
        nj = [a.GetIdx() for a in aj.GetNeighbors() if a.GetIdx() != k]
        nk = [a.GetIdx() for a in ak.GetNeighbors() if a.GetIdx() != j]
        if not nj or not nk:
            continue
        n_tors = float(len(nj) * len(nk))
        for i in nj:
            for l in nk:
                if i == l:
                    continue
                v_val = rdForceFieldHelpers.GetUFFTorsionParams(mol, i, j, k, l)
                if v_val is None or abs(v_val) < 1e-12:
                    continue
                if hj == Chem.HybridizationType.SP3 and hk == Chem.HybridizationType.SP3:
                    if aj.GetAtomicNum() in _GROUP6_ATOMIC_NUMS and ak.GetAtomicNum() in _GROUP6_ATOMIC_NUMS:
                        n_ord, cos_np0 = 2, -1.0
                    else:
                        n_ord, cos_np0 = 3, -1.0
                elif hj == Chem.HybridizationType.SP2 and hk == Chem.HybridizationType.SP2:
                    n_ord, cos_np0 = 2, 1.0
                else:
                    sp3_a, sp2_a = (aj, ak) if hj == Chem.HybridizationType.SP3 else (ak, aj)
                    if (
                        sp3_a.GetAtomicNum() in _GROUP6_ATOMIC_NUMS
                        and sp2_a.GetAtomicNum() not in _GROUP6_ATOMIC_NUMS
                    ):
                        n_ord, cos_np0 = 2, -1.0
                    elif (
                        mol.GetAtomWithIdx(i).GetHybridization() == Chem.HybridizationType.SP2
                        or mol.GetAtomWithIdx(l).GetHybridization() == Chem.HybridizationType.SP2
                    ):
                        n_ord, cos_np0 = 3, -1.0
                    else:
                        n_ord, cos_np0 = 6, 1.0

                tors_idx.append((i, j, k, l))
                tors_v.append(v_val / n_tors)
                tors_order.append(n_ord)
                tors_cos_np0.append(cos_np0)

    # 5. Non-bonded LJ 12-6 (d_top >= 3)
    nb_mask = np.zeros((n, n), dtype=np.float32)
    vdw_x = np.ones((n, n), dtype=np.float32)
    vdw_D = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            if dmat[i, j] < 3:
                continue
            nb_mask[i, j] = 1.0
            nb_mask[j, i] = 1.0
            res = rdForceFieldHelpers.GetUFFVdWParams(mol, i, j)
            if res is not None:
                xij, Dij = res
                if xij > 0.0 and Dij > 0.0:
                    vdw_x[i, j] = xij
                    vdw_x[j, i] = xij
                    vdw_D[i, j] = Dij
                    vdw_D[j, i] = Dij

    def _arr_i(lst, cols):
        return np.asarray(lst, dtype=np.int32) if lst else np.zeros((0, cols), dtype=np.int32)

    def _arr_i1(lst):
        return np.asarray(lst, dtype=np.int32) if lst else np.zeros((0,), dtype=np.int32)

    def _arr_f(lst):
        return np.asarray(lst, dtype=np.float32) if lst else np.zeros((0,), dtype=np.float32)

    return UFFParams(
        bond_idx=_arr_i(bond_idx, 2),
        bond_kb=_arr_f(bond_kb),
        bond_r0=_arr_f(bond_r0),
        angle_idx=_arr_i(angle_idx, 3),
        angle_ka=_arr_f(angle_ka),
        angle_order=_arr_i1(angle_order),
        angle_c0=_arr_f(angle_c0),
        angle_c1=_arr_f(angle_c1),
        angle_c2=_arr_f(angle_c2),
        tors_idx=_arr_i(tors_idx, 4),
        tors_v=_arr_f(tors_v),
        tors_order=_arr_i1(tors_order),
        tors_cos_np0=_arr_f(tors_cos_np0),
        inv_idx=_arr_i(inv_idx, 4),
        inv_k=_arr_f(inv_k),
        inv_c0=_arr_f(inv_c0),
        inv_c1=_arr_f(inv_c1),
        inv_c2=_arr_f(inv_c2),
        bond_mask_mat=bond_mask_mat,
        bond_kb_mat=bond_kb_mat,
        bond_r0_mat=bond_r0_mat,
        nb_mask=nb_mask,
        vdw_x=vdw_x,
        vdw_D=vdw_D,
    )


def prepare_molecule(
    mol_or_smi: Union[str, Chem.Mol],
    force_field: str = "mmff94",
    use_exp_torsions: bool = True,
    enforce_chirality: bool = True,
    add_hs: bool = True,
) -> MolSystem:
    """
    Prepare a single molecule on CPU via RDKit: add hydrogens, compute smoothed
    distance-geometry bounds, extract stereochemistry/ETKDGv3 terms, and extract
    MMFF94 (with automatic UFF fallback) or UFF parameters.

    :param mol_or_smi: Union[str, Chem.Mol]
        SMILES string or RDKit Mol object.
    :param force_field: str
        Force field to parameterize: ``"mmff94"``, ``"uff"``, or ``"none"``.
        If ``"mmff94"`` is requested for a molecule missing MMFF94 parameters
        (e.g. B, Si, Se, As), automatically falls back to UFF.
    :param use_exp_torsions: bool
        Whether to extract ETKDGv3 CSD experimental torsions.
    :param enforce_chirality: bool
        Whether to extract tetrahedral chiral volume constraints.
    :param add_hs: bool
        Whether to add explicit hydrogens if not already present.
    :return: MolSystem
        Prepared CPU data container ready for GPU collation.
    """
    ff_req = force_field.lower()
    if ff_req not in ("mmff94", "uff", "none"):
        raise ValueError(f"Unsupported force_field '{force_field}'. Choose 'mmff94', 'uff', or 'none'.")

    if isinstance(mol_or_smi, str):
        mol = Chem.MolFromSmiles(mol_or_smi)
        if mol is None:
            raise ValueError(f"Could not parse SMILES: {mol_or_smi!r}")
    elif isinstance(mol_or_smi, Chem.Mol):
        mol = Chem.Mol(mol_or_smi)
    else:
        raise ValueError(f"Expected SMILES string or RDKit Mol, got {type(mol_or_smi).__name__}.")

    if add_hs:
        has_implicit_h = any(a.GetTotalNumHs() > 0 for a in mol.GetAtoms())
        if has_implicit_h:
            mol = Chem.AddHs(mol)

    # Ensure clean stereochemistry assignment before extracting tags
    Chem.AssignStereochemistry(mol, cleanIt=False, force=False)

    n = mol.GetNumAtoms()
    if n < 2:
        raise ValueError("Molecule must have at least 2 atoms for 3D conformer generation.")

    heavy_idx = np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1], dtype=np.int32)
    if heavy_idx.size == 0:
        heavy_idx = np.arange(n, dtype=np.int32)

    # Bounds matrix + triangle smoothing
    bm = rdDistGeom.GetMoleculeBoundsMatrix(
        mol,
        set15bounds=True,
        scaleVDW=True,
        doTriangleSmoothing=True,
    )
    bm = np.asarray(bm, dtype=np.float64)
    # Upper triangle of RDKit bm holds upper bounds; lower triangle holds lower bounds
    upper = np.triu(bm, 1)
    upper = upper + upper.T
    lower = np.tril(bm, -1)
    lower = lower + lower.T
    # Safeguard numerical consistency
    lower = np.maximum(lower, 0.0)
    upper = np.maximum(upper, lower)
    np.fill_diagonal(lower, 0.0)
    np.fill_diagonal(upper, 0.0)

    bounds_lower = lower.astype(np.float32)
    bounds_upper = upper.astype(np.float32)
    dg_mask = (1.0 - np.eye(n, dtype=np.float32))
    dg_upper_basin_mask = dg_mask * ((bounds_upper - bounds_lower) < 5.0).astype(np.float32)
    box_radius = float(max(1.0, float(bounds_upper.max()) * 0.5))

    dmat = Chem.GetDistanceMatrix(mol)
    # Handle disconnected fragments safely (RDKit sets 1e8 for disconnected pairs)
    dmat_int = np.where(dmat > 1e6, 999, np.rint(dmat)).astype(np.int32)

    ring_info = mol.GetRingInfo()
    has_macrocycle = any(len(r) >= 12 for r in ring_info.AtomRings())

    if enforce_chirality:
        (
            chiral_idx,
            chiral_center,
            chiral_is_4coord,
            chiral_vol_lo,
            chiral_vol_hi,
            chiral_sign,
            chiral_subvol_min,
            expected_chiral_tags,
        ) = _extract_chiral_sets(mol, bounds_lower, bounds_upper)
    else:
        chiral_idx = np.zeros((0, 4), dtype=np.int32)
        chiral_center = np.zeros((0,), dtype=np.int32)
        chiral_is_4coord = np.zeros((0,), dtype=np.float32)
        chiral_vol_lo = np.zeros((0,), dtype=np.float32)
        chiral_vol_hi = np.zeros((0,), dtype=np.float32)
        chiral_sign = np.zeros((0,), dtype=np.float32)
        chiral_subvol_min = np.zeros((0,), dtype=np.float32)
        expected_chiral_tags = {}

    ez_idx, ez_target_cos, expected_ez_bonds = _extract_ez_stereo(mol)

    (
        etk_tors_idx,
        etk_tors_V,
        etk_tors_signs,
        etk_imp_idx,
        etk_imp_k,
        etk_dist_idx,
        etk_dist_lo,
        etk_dist_hi,
        etk_dist_k,
    ) = _extract_etkdg_terms(mol, bounds_lower, bounds_upper, dmat_int, use_exp_torsions)

    mmff_params: Optional[MMFFParams] = None
    uff_params: Optional[UFFParams] = None
    resolved_ff = ff_req

    if ff_req == "mmff94":
        if AllChem.MMFFHasAllMoleculeParams(mol):
            mmff_params = _extract_mmff94_params(mol, dmat_int)
        if mmff_params is None:
            # Automatic fallback to UFF for non-MMFF elements (B, Si, Se, As, etc.)
            uff_params = _extract_uff_params(mol, dmat_int)
            resolved_ff = "uff" if uff_params is not None else "none"
    elif ff_req == "uff":
        uff_params = _extract_uff_params(mol, dmat_int)
        resolved_ff = "uff" if uff_params is not None else "none"

    return MolSystem(
        mol=mol,
        num_atoms=n,
        heavy_atom_indices=heavy_idx,
        force_field_type=resolved_ff,
        bounds_lower=bounds_lower,
        bounds_upper=bounds_upper,
        dg_mask=dg_mask,
        dg_upper_basin_mask=dg_upper_basin_mask,
        box_radius=box_radius,
        chiral_idx=chiral_idx,
        chiral_center=chiral_center,
        chiral_is_4coord=chiral_is_4coord,
        chiral_vol_lo=chiral_vol_lo,
        chiral_vol_hi=chiral_vol_hi,
        chiral_sign=chiral_sign,
        chiral_subvol_min=chiral_subvol_min,
        ez_idx=ez_idx,
        ez_target_cos=ez_target_cos,
        etk_tors_idx=etk_tors_idx,
        etk_tors_V=etk_tors_V,
        etk_tors_signs=etk_tors_signs,
        etk_imp_idx=etk_imp_idx,
        etk_imp_k=etk_imp_k,
        etk_dist_idx=etk_dist_idx,
        etk_dist_lo=etk_dist_lo,
        etk_dist_hi=etk_dist_hi,
        etk_dist_k=etk_dist_k,
        expected_chiral_tags=expected_chiral_tags,
        expected_ez_bonds=expected_ez_bonds,
        has_macrocycle=has_macrocycle,
        mmff=mmff_params,
        uff=uff_params,
    )


def prepare_molecules(
    mols: Sequence[Union[str, Chem.Mol]],
    force_field: str = "mmff94",
    use_exp_torsions: bool = True,
    enforce_chirality: bool = True,
    n_cpu: int = 4,
    add_hs: bool = True,
) -> list[MolSystem]:
    """Prepare a sequence of molecules, optionally parallelizing RDKit CPU prep with threads."""
    mols_list = list(mols)
    if len(mols_list) <= 3 or n_cpu <= 1:
        return [
            prepare_molecule(
                m,
                force_field=force_field,
                use_exp_torsions=use_exp_torsions,
                enforce_chirality=enforce_chirality,
                add_hs=add_hs,
            )
            for m in mols_list
        ]
    with ThreadPoolExecutor(max_workers=min(n_cpu, len(mols_list))) as ex:
        futures = [
            ex.submit(
                prepare_molecule,
                m,
                force_field,
                use_exp_torsions,
                enforce_chirality,
                add_hs,
            )
            for m in mols_list
        ]
        return [f.result() for f in futures]


def _pad_2d_square(arrays: list[np.ndarray], n_pad: int, fill: float = 0.0) -> mx.array:
    """Pad a list of (n_m, n_m) float32 arrays to (M, n_pad, n_pad)."""
    m = len(arrays)
    out = np.full((m, n_pad, n_pad), fill, dtype=np.float32)
    for idx, arr in enumerate(arrays):
        n = arr.shape[0]
        out[idx, :n, :n] = arr
    return mx.array(out)


def _pad_list_1d(arrays: list[np.ndarray], fill: float = 0.0, dtype=np.float32, min_len: int = 1) -> tuple[mx.array, mx.array, bool]:
    """Pad a list of (T_m,) arrays to (M, max_T) and return (padded, mask, has_any)."""
    max_t = max((a.shape[0] for a in arrays), default=0)
    has_any = max_t > 0
    t_pad = max(min_len, max_t)
    m = len(arrays)
    out = np.full((m, t_pad), fill, dtype=dtype)
    mask = np.zeros((m, t_pad), dtype=np.float32)
    for idx, arr in enumerate(arrays):
        t = arr.shape[0]
        if t > 0:
            out[idx, :t] = arr
            mask[idx, :t] = 1.0
    return mx.array(out), mx.array(mask), has_any


def _pad_list_2d(arrays: list[np.ndarray], cols: int, fill: float = 0.0, dtype=np.float32, min_len: int = 1) -> tuple[mx.array, mx.array, bool]:
    """Pad a list of (T_m, cols) arrays to (M, max_T, cols) and return (padded, mask, has_any)."""
    max_t = max((a.shape[0] for a in arrays), default=0)
    has_any = max_t > 0
    t_pad = max(min_len, max_t)
    m = len(arrays)
    out = np.full((m, t_pad, cols), fill, dtype=dtype)
    mask = np.zeros((m, t_pad), dtype=np.float32)
    for idx, arr in enumerate(arrays):
        t = arr.shape[0]
        if t > 0:
            out[idx, :t, :] = arr
            mask[idx, :t] = 1.0
    return mx.array(out), mx.array(mask), has_any


def _collate_ff_batch(systems: list[MolSystem], n_pad: int, atom_mask: mx.array) -> Optional[GPUFFBatch]:
    """Collate force-field parameters for a homogeneous-FF bucket of molecules."""
    ff_types = {s.force_field_type for s in systems}
    if len(ff_types) != 1:
        raise ValueError(f"All systems in a force-field bucket must share the same force_field_type, got {ff_types}")
    ff_type = next(iter(ff_types))
    m = len(systems)

    if ff_type == "none":
        return GPUFFBatch(ff_type="none", num_mols=m, n_pad=n_pad, atom_mask=atom_mask)

    if ff_type == "mmff94":
        mmffs = [s.mmff for s in systems]
        assert all(p is not None for p in mmffs)
        bond_idx, bond_mask, _ = _pad_list_2d([p.bond_idx for p in mmffs], 2, fill=0, dtype=np.int32)
        bond_kb, _, _ = _pad_list_1d([p.bond_kb for p in mmffs], fill=0.0)
        bond_r0, _, _ = _pad_list_1d([p.bond_r0 for p in mmffs], fill=1.0)

        angle_idx, angle_mask, _ = _pad_list_2d([p.angle_idx for p in mmffs], 3, fill=0, dtype=np.int32)
        angle_ka, _, _ = _pad_list_1d([p.angle_ka for p in mmffs], fill=0.0)
        angle_theta0, _, _ = _pad_list_1d([p.angle_theta0 for p in mmffs], fill=120.0)
        angle_is_linear, _, _ = _pad_list_1d([p.angle_is_linear for p in mmffs], fill=0.0)
        angle_kba_ijk, _, _ = _pad_list_1d([p.angle_kba_ijk for p in mmffs], fill=0.0)
        angle_kba_kji, _, _ = _pad_list_1d([p.angle_kba_kji for p in mmffs], fill=0.0)
        angle_r0_ij, _, _ = _pad_list_1d([p.angle_r0_ij for p in mmffs], fill=1.0)
        angle_r0_kj, _, _ = _pad_list_1d([p.angle_r0_kj for p in mmffs], fill=1.0)

        sb_idx, sb_mask, _ = _pad_list_2d([p.sb_idx for p in mmffs], 3, fill=0, dtype=np.int32)
        sb_kba_ijk, _, _ = _pad_list_1d([p.sb_kba_ijk for p in mmffs], fill=0.0)
        sb_kba_kji, _, _ = _pad_list_1d([p.sb_kba_kji for p in mmffs], fill=0.0)
        sb_r0_ij, _, _ = _pad_list_1d([p.sb_r0_ij for p in mmffs], fill=1.0)
        sb_r0_kj, _, _ = _pad_list_1d([p.sb_r0_kj for p in mmffs], fill=1.0)
        sb_theta0, _, _ = _pad_list_1d([p.sb_theta0 for p in mmffs], fill=120.0)

        oop_idx, oop_mask, _ = _pad_list_2d([p.oop_idx for p in mmffs], 4, fill=0, dtype=np.int32)
        oop_koop, _, _ = _pad_list_1d([p.oop_koop for p in mmffs], fill=0.0)

        tors_idx, tors_mask, _ = _pad_list_2d([p.tors_idx for p in mmffs], 4, fill=0, dtype=np.int32)
        tors_v1, _, _ = _pad_list_1d([p.tors_v1 for p in mmffs], fill=0.0)
        tors_v2, _, _ = _pad_list_1d([p.tors_v2 for p in mmffs], fill=0.0)
        tors_v3, _, _ = _pad_list_1d([p.tors_v3 for p in mmffs], fill=0.0)

        bond_mask_mat = _pad_2d_square([p.bond_mask_mat for p in mmffs], n_pad, fill=0.0)
        bond_kb_mat = _pad_2d_square([p.bond_kb_mat for p in mmffs], n_pad, fill=0.0)
        bond_r0_mat = _pad_2d_square([p.bond_r0_mat for p in mmffs], n_pad, fill=1.0)
        nb_mask = _pad_2d_square([p.nb_mask for p in mmffs], n_pad, fill=0.0)
        vdw_rstar = _pad_2d_square([p.vdw_rstar for p in mmffs], n_pad, fill=1.0)
        vdw_eps = _pad_2d_square([p.vdw_eps for p in mmffs], n_pad, fill=0.0)
        ele_qq_scaled = _pad_2d_square([p.ele_qq_scaled for p in mmffs], n_pad, fill=0.0)
        diel_model = mmffs[0].diel_model

        return GPUFFBatch(
            ff_type="mmff94",
            num_mols=m,
            n_pad=n_pad,
            atom_mask=atom_mask,
            bond_mask_mat=bond_mask_mat,
            bond_kb_mat=bond_kb_mat,
            bond_r0_mat=bond_r0_mat,
            nb_mask=nb_mask,
            bond_idx=bond_idx,
            bond_kb=bond_kb,
            bond_r0=bond_r0,
            bond_mask=bond_mask,
            angle_idx=angle_idx,
            angle_ka=angle_ka,
            angle_theta0=angle_theta0,
            angle_is_linear=angle_is_linear,
            angle_kba_ijk=angle_kba_ijk,
            angle_kba_kji=angle_kba_kji,
            angle_r0_ij=angle_r0_ij,
            angle_r0_kj=angle_r0_kj,
            angle_mask=angle_mask,
            sb_idx=sb_idx,
            sb_kba_ijk=sb_kba_ijk,
            sb_kba_kji=sb_kba_kji,
            sb_r0_ij=sb_r0_ij,
            sb_r0_kj=sb_r0_kj,
            sb_theta0=sb_theta0,
            sb_mask=sb_mask,
            oop_idx=oop_idx,
            oop_koop=oop_koop,
            oop_mask=oop_mask,
            tors_idx=tors_idx,
            tors_v1=tors_v1,
            tors_v2=tors_v2,
            tors_v3=tors_v3,
            tors_mask=tors_mask,
            vdw_rstar=vdw_rstar,
            vdw_eps=vdw_eps,
            ele_qq_scaled=ele_qq_scaled,
            diel_model=diel_model,
        )

    if ff_type == "uff":
        uffs = [s.uff for s in systems]
        assert all(p is not None for p in uffs)
        bond_idx, bond_mask, _ = _pad_list_2d([p.bond_idx for p in uffs], 2, fill=0, dtype=np.int32)
        bond_kb, _, _ = _pad_list_1d([p.bond_kb for p in uffs], fill=0.0)
        bond_r0, _, _ = _pad_list_1d([p.bond_r0 for p in uffs], fill=1.0)

        angle_idx, angle_mask, _ = _pad_list_2d([p.angle_idx for p in uffs], 3, fill=0, dtype=np.int32)
        angle_ka, _, _ = _pad_list_1d([p.angle_ka for p in uffs], fill=0.0)
        uff_angle_order, _, _ = _pad_list_1d([p.angle_order for p in uffs], fill=0, dtype=np.int32)
        uff_angle_c0, _, _ = _pad_list_1d([p.angle_c0 for p in uffs], fill=0.0)
        uff_angle_c1, _, _ = _pad_list_1d([p.angle_c1 for p in uffs], fill=0.0)
        uff_angle_c2, _, _ = _pad_list_1d([p.angle_c2 for p in uffs], fill=0.0)

        tors_idx, tors_mask, _ = _pad_list_2d([p.tors_idx for p in uffs], 4, fill=0, dtype=np.int32)
        uff_tors_v, _, _ = _pad_list_1d([p.tors_v for p in uffs], fill=0.0)
        uff_tors_order, _, _ = _pad_list_1d([p.tors_order for p in uffs], fill=2, dtype=np.int32)
        uff_tors_cos_np0, _, _ = _pad_list_1d([p.tors_cos_np0 for p in uffs], fill=1.0)

        uff_inv_idx, uff_inv_mask, _ = _pad_list_2d([p.inv_idx for p in uffs], 4, fill=0, dtype=np.int32)
        uff_inv_k, _, _ = _pad_list_1d([p.inv_k for p in uffs], fill=0.0)
        uff_inv_c0, _, _ = _pad_list_1d([p.inv_c0 for p in uffs], fill=0.0)
        uff_inv_c1, _, _ = _pad_list_1d([p.inv_c1 for p in uffs], fill=0.0)
        uff_inv_c2, _, _ = _pad_list_1d([p.inv_c2 for p in uffs], fill=0.0)

        bond_mask_mat = _pad_2d_square([p.bond_mask_mat for p in uffs], n_pad, fill=0.0)
        bond_kb_mat = _pad_2d_square([p.bond_kb_mat for p in uffs], n_pad, fill=0.0)
        bond_r0_mat = _pad_2d_square([p.bond_r0_mat for p in uffs], n_pad, fill=1.0)
        nb_mask = _pad_2d_square([p.nb_mask for p in uffs], n_pad, fill=0.0)
        uff_vdw_x = _pad_2d_square([p.vdw_x for p in uffs], n_pad, fill=1.0)
        uff_vdw_D = _pad_2d_square([p.vdw_D for p in uffs], n_pad, fill=0.0)

        return GPUFFBatch(
            ff_type="uff",
            num_mols=m,
            n_pad=n_pad,
            atom_mask=atom_mask,
            bond_mask_mat=bond_mask_mat,
            bond_kb_mat=bond_kb_mat,
            bond_r0_mat=bond_r0_mat,
            nb_mask=nb_mask,
            bond_idx=bond_idx,
            bond_kb=bond_kb,
            bond_r0=bond_r0,
            bond_mask=bond_mask,
            angle_idx=angle_idx,
            angle_ka=angle_ka,
            angle_mask=angle_mask,
            tors_idx=tors_idx,
            tors_mask=tors_mask,
            uff_angle_order=uff_angle_order,
            uff_angle_c0=uff_angle_c0,
            uff_angle_c1=uff_angle_c1,
            uff_angle_c2=uff_angle_c2,
            uff_tors_v=uff_tors_v,
            uff_tors_order=uff_tors_order,
            uff_tors_cos_np0=uff_tors_cos_np0,
            uff_inv_idx=uff_inv_idx,
            uff_inv_k=uff_inv_k,
            uff_inv_c0=uff_inv_c0,
            uff_inv_c1=uff_inv_c1,
            uff_inv_c2=uff_inv_c2,
            uff_inv_mask=uff_inv_mask,
            uff_vdw_x=uff_vdw_x,
            uff_vdw_D=uff_vdw_D,
        )

    raise ValueError(f"Unknown force field type: {ff_type}")


def collate_bucket(
    systems: Sequence[MolSystem],
    bucket_size: Optional[int] = None,
    include_ff: bool = True,
) -> BucketBatch:
    """
    Collate one or more ``MolSystem`` objects into padded MLX GPU tensors.

    When ``len(systems) == 1`` and ``bucket_size is None``, uses a zero-padding
    fast path (``n_pad = systems[0].num_atoms``).

    :param systems: Sequence[MolSystem]
        Molecules to pack together. If ``include_ff=True``, all systems must
        share the same resolved ``force_field_type``.
    :param bucket_size: Optional[int]
        Explicit padded atom count. Defaults to zero padding for 1 molecule or
        the smallest entry in ``BUCKET_SIZES`` covering all molecules.
    :param include_ff: bool
        Whether to also collate force-field tensors.
    :return: BucketBatch
        GPU-ready tensor bundle.
    """
    sys_list = list(systems)
    if not sys_list:
        raise ValueError("collate_bucket requires at least one MolSystem.")

    m = len(sys_list)
    max_n = max(s.num_atoms for s in sys_list)
    if bucket_size is None:
        n_pad = max_n if m == 1 else select_bucket_size(max_n)
    else:
        if bucket_size < max_n:
            raise ValueError(f"bucket_size ({bucket_size}) < max atom count ({max_n}).")
        n_pad = int(bucket_size)

    atom_mask_np = np.zeros((m, n_pad), dtype=np.float32)
    num_atoms_np = np.zeros((m,), dtype=np.float32)
    box_radius_np = np.zeros((m,), dtype=np.float32)
    for idx, s in enumerate(sys_list):
        atom_mask_np[idx, : s.num_atoms] = 1.0
        num_atoms_np[idx] = float(s.num_atoms)
        box_radius_np[idx] = s.box_radius

    atom_mask = mx.array(atom_mask_np)
    num_atoms = mx.array(num_atoms_np)
    box_radius = mx.array(box_radius_np)

    bounds_lower = _pad_2d_square([s.bounds_lower for s in sys_list], n_pad, fill=0.0)
    bounds_upper = _pad_2d_square([s.bounds_upper for s in sys_list], n_pad, fill=1.0)
    dg_mask = _pad_2d_square([s.dg_mask for s in sys_list], n_pad, fill=0.0)
    dg_upper_basin_mask = _pad_2d_square([s.dg_upper_basin_mask for s in sys_list], n_pad, fill=0.0)

    chiral_idx, chiral_mask, has_chiral = _pad_list_2d([s.chiral_idx for s in sys_list], 4, fill=0, dtype=np.int32)
    chiral_center, _, _ = _pad_list_1d([s.chiral_center for s in sys_list], fill=0, dtype=np.int32)
    chiral_is_4coord, _, _ = _pad_list_1d([s.chiral_is_4coord for s in sys_list], fill=0.0)
    chiral_vol_lo, _, _ = _pad_list_1d([s.chiral_vol_lo for s in sys_list], fill=0.0)
    chiral_vol_hi, _, _ = _pad_list_1d([s.chiral_vol_hi for s in sys_list], fill=0.0)
    chiral_sign, _, _ = _pad_list_1d([s.chiral_sign for s in sys_list], fill=1.0)
    chiral_subvol_min, _, _ = _pad_list_1d([s.chiral_subvol_min for s in sys_list], fill=0.0)

    ez_idx, ez_mask, has_ez = _pad_list_2d([s.ez_idx for s in sys_list], 4, fill=0, dtype=np.int32)
    ez_target_cos, _, _ = _pad_list_1d([s.ez_target_cos for s in sys_list], fill=1.0)

    etk_tors_idx, etk_tors_mask, has_etk_tors = _pad_list_2d([s.etk_tors_idx for s in sys_list], 4, fill=0, dtype=np.int32)
    etk_tors_V, _, _ = _pad_list_2d([s.etk_tors_V for s in sys_list], 6, fill=0.0)
    etk_tors_signs, _, _ = _pad_list_2d([s.etk_tors_signs for s in sys_list], 6, fill=1.0)

    etk_imp_idx, etk_imp_mask, has_etk_imp = _pad_list_2d([s.etk_imp_idx for s in sys_list], 4, fill=0, dtype=np.int32)
    etk_imp_k, _, _ = _pad_list_1d([s.etk_imp_k for s in sys_list], fill=0.0)

    etk_dist_idx, etk_dist_mask, has_etk_dist = _pad_list_2d([s.etk_dist_idx for s in sys_list], 2, fill=0, dtype=np.int32)
    etk_dist_lo, _, _ = _pad_list_1d([s.etk_dist_lo for s in sys_list], fill=0.0)
    etk_dist_hi, _, _ = _pad_list_1d([s.etk_dist_hi for s in sys_list], fill=10.0)
    etk_dist_k, _, _ = _pad_list_1d([s.etk_dist_k for s in sys_list], fill=0.0)

    ff_batch = _collate_ff_batch(sys_list, n_pad, atom_mask) if include_ff else None

    return BucketBatch(
        systems=sys_list,
        num_mols=m,
        n_pad=n_pad,
        num_atoms=num_atoms,
        atom_mask=atom_mask,
        bounds_lower=bounds_lower,
        bounds_upper=bounds_upper,
        dg_mask=dg_mask,
        dg_upper_basin_mask=dg_upper_basin_mask,
        box_radius=box_radius,
        chiral_idx=chiral_idx,
        chiral_center=chiral_center,
        chiral_is_4coord=chiral_is_4coord,
        chiral_vol_lo=chiral_vol_lo,
        chiral_vol_hi=chiral_vol_hi,
        chiral_sign=chiral_sign,
        chiral_subvol_min=chiral_subvol_min,
        chiral_mask=chiral_mask,
        has_chiral=has_chiral,
        ez_idx=ez_idx,
        ez_target_cos=ez_target_cos,
        ez_mask=ez_mask,
        has_ez=has_ez,
        etk_tors_idx=etk_tors_idx,
        etk_tors_V=etk_tors_V,
        etk_tors_signs=etk_tors_signs,
        etk_tors_mask=etk_tors_mask,
        has_etk_tors=has_etk_tors,
        etk_imp_idx=etk_imp_idx,
        etk_imp_k=etk_imp_k,
        etk_imp_mask=etk_imp_mask,
        has_etk_imp=has_etk_imp,
        etk_dist_idx=etk_dist_idx,
        etk_dist_lo=etk_dist_lo,
        etk_dist_hi=etk_dist_hi,
        etk_dist_k=etk_dist_k,
        etk_dist_mask=etk_dist_mask,
        has_etk_dist=has_etk_dist,
        ff_batch=ff_batch,
    )


def group_into_buckets(
    systems: Sequence[MolSystem],
    by_force_field: bool = True,
) -> list[tuple[list[int], BucketBatch]]:
    """
    Partition heterogeneous molecules into ``(bucket_size, force_field_type)`` groups
    and collate each group into a ``BucketBatch``.

    When ``len(systems) == 1``, returns a single zero-padded batch directly.

    :param systems: Sequence[MolSystem]
        Prepared molecules.
    :param by_force_field: bool
        Whether to split buckets by resolved force-field type (``mmff94`` vs ``uff`` vs ``none``).
    :return: list[tuple[list[int], BucketBatch]]
        List of ``(original_indices, batch)`` pairs.
    """
    sys_list = list(systems)
    if not sys_list:
        return []
    if len(sys_list) == 1:
        return [([0], collate_bucket(sys_list, bucket_size=None, include_ff=by_force_field))]

    groups: dict[tuple[int, str], list[int]] = {}
    for idx, s in enumerate(sys_list):
        bsize = select_bucket_size(s.num_atoms)
        key = (bsize, s.force_field_type if by_force_field else "all")
        groups.setdefault(key, []).append(idx)

    result: list[tuple[list[int], BucketBatch]] = []
    for (bsize, _), indices in sorted(groups.items(), key=lambda kv: kv[0]):
        sub = [sys_list[i] for i in indices]
        # Zero-pad singleton bucket if it's the only molecule in this group?
        # Keep bucket_size for multi-mol cache reuse across repeated calls, or exact if M==1.
        b_pad = sub[0].num_atoms if len(sub) == 1 else bsize
        result.append((indices, collate_bucket(sub, bucket_size=b_pad, include_ff=by_force_field)))
    return result

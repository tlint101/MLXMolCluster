"""
GPU-native pairwise Kabsch RMSD matrix and 3D conformer clustering using
Theobald's Quaternion Characteristic Polynomial (QCP) on Apple Silicon via MLX.

Avoids ``mx.linalg.svd`` and ``mx.linalg.eigh`` (both unsupported on Metal GPU
in MLX 0.32.x) by combining a single batched Metal GEMM cross-covariance
contraction with ``mx.compile(..., shapeless=True)``-fused depressed quartic
Halley/Newton kernels in ``float32``.
"""

from typing import Optional, Union

import mlx.core as mx
import numpy as np
from rdkit.ML.Cluster import Butina

from mlx_cluster.cluster import HDBSCAN

_VALID_OUTPUTS = ("array", "matrix", "avg", "average")
_VALID_METHODS = ("butina", "hdbscan")

# Refinement thresholds for off-diagonal pairs:
# - Below _SMALL_RMSD_THRESH, sqrt(1 - lambda_max) suffers float32 cancellation,
#   so we extract the optimal rotation R on GPU from QCP adjugate cofactors and
#   compute ||A R - B||_F / sqrt(N) directly (zero SVD, < 1e-6 A error).
# - Below _DEGEN_DF_RATIO * max(lam^3, 1e-6), the quartic has a double/triple
#   root (e.g., collinear molecules or exact reflections of regular polyhedra)
#   where float32 quartic coefficients hit precision floor; only those rare
#   pairs use float64 Kabsch.
_SMALL_RMSD_THRESH = 0.15
_DEGEN_DF_RATIO = 0.03


def _qcp_coeffs(sxx, sxy, sxz, syx, syy, syz, szx, szy, szz):
    """Closed-form depressed quartic coefficients c2, c1, c0 = det(K) (Theobald 2005 Eq. 10)."""
    sxx2 = sxx * sxx
    syy2 = syy * syy
    szz2 = szz * szz
    sxy2 = sxy * sxy
    syz2 = syz * syz
    sxz2 = sxz * sxz
    syx2 = syx * syx
    szy2 = szy * szy
    szx2 = szx * szx

    syz_szym_syy_szz2 = 2.0 * (syz * szy - syy * szz)
    sxx2_syy2_szz2_syz2_szy2 = syy2 + szz2 - sxx2 + syz2 + szy2

    c2 = -2.0 * (sxx2 + syy2 + szz2 + sxy2 + syz2 + sxz2 + syx2 + szy2 + szx2)
    c1 = -8.0 * (
        sxx * (syy * szz - syz * szy)
        - sxy * (syx * szz - syz * szx)
        + sxz * (syx * szy - syy * szx)
    )

    sxzp_szx = sxz + szx
    syzp_szy = syz + szy
    sxyp_syx = sxy + syx
    syzm_szy = syz - szy
    sxzm_szx = sxz - szx
    sxym_syx = sxy - syx
    sxxp_syy = sxx + syy
    sxxm_syy = sxx - syy
    sxy2_sxz2_syx2_szx2 = sxy2 + sxz2 - syx2 - szx2

    c0 = (
        sxy2_sxz2_syx2_szx2 * sxy2_sxz2_syx2_szx2
        + (sxx2_syy2_szz2_syz2_szy2 + syz_szym_syy_szz2)
        * (sxx2_syy2_szz2_syz2_szy2 - syz_szym_syy_szz2)
        + (-sxzp_szx * syzm_szy + sxym_syx * (sxxm_syy - szz))
        * (-sxzm_szx * syzp_szy + sxym_syx * (sxxm_syy + szz))
        + (-sxzp_szx * syzp_szy - sxyp_syx * (sxxp_syy - szz))
        * (-sxzm_szx * syzm_szy - sxyp_syx * (sxxp_syy + szz))
        + (sxyp_syx * syzp_szy + sxzp_szx * (sxxm_syy + szz))
        * (-sxym_syx * syzm_szy + sxzp_szx * (sxxp_syy + szz))
        + (sxyp_syx * syzm_szy + sxzm_szx * (sxxm_syy - szz))
        * (-sxym_syx * syzp_szy + sxzm_szx * (sxxp_syy - szz))
    )
    return c2, c1, c0


def _qcp_halley_2step(lam, c2, c1, c0):
    """
    Two vectorized Halley/Newton iterations on ``P(lam) = lam^4 + c2*lam^2 + c1*lam + c0``.

    For a hyperbolic polynomial with all real roots, ``2*(f')^2 - f*f'' > 0`` for all
    ``lam > lam_max``, giving cubic convergence on simple roots and monotonic descent
    from above without branching.
    """
    for _ in range(2):
        lam2 = lam * lam
        f = ((lam2 + c2) * lam + c1) * lam + c0
        df = (4.0 * lam2 + 2.0 * c2) * lam + c1
        ddf = 12.0 * lam2 + 2.0 * c2
        denom = 2.0 * df * df - f * ddf
        valid = (f > 0.0) & (df > 0.0) & (denom > 1e-20)
        safe_denom = mx.where(valid, denom, 1.0)
        step = mx.where(valid, (2.0 * f * df) / safe_denom, 0.0)
        lam = lam - mx.clip(step, 0.0, lam)
    return lam


def _qcp_finalize(lam, c2, c1, sA, sB, inv_n):
    """Convert converged largest eigenvalue ``lam`` into RMSD and degeneracy mask."""
    lam = mx.minimum(lam, 1.0)
    final_df = (4.0 * lam * lam + 2.0 * c2) * lam + c1
    lam3 = mx.maximum(lam * lam * lam, 1e-6)
    is_degen = final_df < (_DEGEN_DF_RATIO * lam3)

    # G_A + G_B - 2 * sA * sB * lam = (sA - sB)^2 + 2 * sA * sB * (1 - lam)
    diff_s = sA - sB
    msd = (diff_s * diff_s + 2.0 * sA * sB * mx.maximum(1.0 - lam, 0.0)) * inv_n
    rmsd = mx.sqrt(mx.maximum(msd, 0.0))
    return rmsd, lam, is_degen


_qcp_coeffs_compiled = mx.compile(_qcp_coeffs, shapeless=True)
_qcp_halley_compiled = mx.compile(_qcp_halley_2step, shapeless=True)
_qcp_finalize_compiled = mx.compile(_qcp_finalize, shapeless=True)


def _qcp_quartic_block(
    An: mx.array,
    Bn: mx.array,
    sA: mx.array,
    sB: mx.array,
    inv_n_mx: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """
    Evaluate pairwise Theobald QCP RMSD over a ``(C1, N, 3) x (C2, N, 3)`` tile
    of centered, unit-Frobenius-norm coordinate clouds.

    :param An: mx.array
        Unit-norm centered coordinates for row chunk, shape ``(C1, N, 3)``, float32.
    :param Bn: mx.array
        Unit-norm centered coordinates for column chunk, shape ``(C2, N, 3)``, float32.
    :param sA: mx.array
        Frobenius norms ``sqrt(G_A)`` for row chunk, shape ``(C1,)``, float32.
    :param sB: mx.array
        Frobenius norms ``sqrt(G_B)`` for column chunk, shape ``(C2,)``, float32.
    :param inv_n_mx: mx.array
        Scalar float32 array holding ``1.0 / N``.
    :return:
        Tuple ``(rmsd, M, lam, is_degen)`` with leading shape ``(C1, C2)``.
    """
    n_rows, n_atoms, _ = An.shape
    n_cols = Bn.shape[0]

    # Compute all n_rows x n_cols cross-covariance 3x3 matrices M[p, q] = An[p]^T @ Bn[q]
    # in a single Metal GEMM call.
    an_t = mx.transpose(An, (0, 2, 1)).reshape(n_rows * 3, n_atoms)
    bn_f = mx.transpose(Bn, (1, 0, 2)).reshape(n_atoms, n_cols * 3)
    m = mx.matmul(an_t, bn_f).reshape(n_rows, 3, n_cols, 3)
    m = mx.transpose(m, (0, 2, 1, 3))

    c2, c1, c0 = _qcp_coeffs_compiled(
        m[:, :, 0, 0],
        m[:, :, 0, 1],
        m[:, :, 0, 2],
        m[:, :, 1, 0],
        m[:, :, 1, 1],
        m[:, :, 1, 2],
        m[:, :, 2, 0],
        m[:, :, 2, 1],
        m[:, :, 2, 2],
    )

    # 8 Halley/Newton iterations starting strictly above upper bound lambda_max <= 1.0
    lam = mx.ones_like(c2) * 1.00001
    for _ in range(4):
        lam = _qcp_halley_compiled(lam, c2, c1, c0)

    rmsd, lam, is_degen = _qcp_finalize_compiled(
        lam, c2, c1, sA[:, None], sB[None, :], inv_n_mx
    )
    return rmsd, m, lam, is_degen


def _det3(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    """Closed-form batched 3x3 determinant."""
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _refine_small_rmsd_gpu(
    A: mx.array,
    B: mx.array,
    M_pairs: mx.array,
    lam_pairs: mx.array,
) -> tuple[mx.array, mx.array]:
    """
    GPU-native QCP quaternion cofactor extraction for near-identical conformer pairs.

    Extracts the optimal unit quaternion from the largest-norm column of
    ``adj(K - lambda_max * I)``, constructs the proper 3x3 rotation matrix ``R``,
    and computes ``||A R - B||_F / sqrt(N)`` directly in ``float32`` without
    catastrophic cancellation in ``1 - lambda_max`` and without ``svd``.

    Runs eagerly (rather than ``mx.compile``) because the count ``P`` of near-identical
    pairs varies dynamically per tile and eager execution takes <0.3 ms with zero
    recompilation overhead.
    """
    sxx, sxy, sxz = M_pairs[:, 0, 0], M_pairs[:, 0, 1], M_pairs[:, 0, 2]
    syx, syy, syz = M_pairs[:, 1, 0], M_pairs[:, 1, 1], M_pairs[:, 1, 2]
    szx, szy, szz = M_pairs[:, 2, 0], M_pairs[:, 2, 1], M_pairs[:, 2, 2]

    # Symmetric 4x4 matrix (K - lam * I)
    k00 = sxx + syy + szz - lam_pairs
    k01 = syz - szy
    k02 = szx - sxz
    k03 = sxy - syx
    k11 = sxx - syy - szz - lam_pairs
    k12 = sxy + syx
    k13 = szx + sxz
    k22 = -sxx + syy - szz - lam_pairs
    k23 = syz + szy
    k33 = -sxx - syy + szz - lam_pairs

    # Symmetric adjugate cofactors of (K - lam * I)
    c00 = _det3(k11, k12, k13, k12, k22, k23, k13, k23, k33)
    c01 = -_det3(k01, k12, k13, k02, k22, k23, k03, k23, k33)
    c02 = _det3(k01, k11, k13, k02, k12, k23, k03, k13, k33)
    c03 = -_det3(k01, k11, k12, k02, k12, k22, k03, k13, k23)

    c11 = _det3(k00, k02, k03, k02, k22, k23, k03, k23, k33)
    c12 = -_det3(k00, k01, k03, k02, k12, k23, k03, k13, k33)
    c13 = _det3(k00, k01, k02, k02, k12, k22, k03, k13, k23)

    c22 = _det3(k00, k01, k03, k01, k11, k13, k03, k13, k33)
    c23 = -_det3(k00, k01, k02, k01, k11, k12, k03, k13, k23)

    c33 = _det3(k00, k01, k02, k01, k11, k12, k02, k12, k22)

    cols = mx.stack(
        [
            mx.stack([c00, c01, c02, c03], axis=-1),
            mx.stack([c01, c11, c12, c13], axis=-1),
            mx.stack([c02, c12, c22, c23], axis=-1),
            mx.stack([c03, c13, c23, c33], axis=-1),
        ],
        axis=1,
    )  # (P, 4, 4)

    norms2 = mx.sum(cols * cols, axis=-1)
    best_col = mx.argmax(norms2, axis=-1)
    q = mx.take_along_axis(cols, best_col[:, None, None], axis=1)[:, 0, :]
    max_norm2 = mx.max(norms2, axis=-1)
    q = q / mx.sqrt(mx.maximum(max_norm2, 1e-30))[:, None]

    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rot = mx.stack(
        [
            mx.stack(
                [w * w + x * x - y * y - z * z, 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)],
                axis=-1,
            ),
            mx.stack(
                [2.0 * (x * y - w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z + w * x)],
                axis=-1,
            ),
            mx.stack(
                [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), w * w - x * x - y * y + z * z],
                axis=-1,
            ),
        ],
        axis=1,
    )  # (P, 3, 3)

    diff = mx.matmul(A, rot) - B
    rmsd_direct = mx.sqrt(mx.mean(mx.sum(diff * diff, axis=-1), axis=-1))
    valid_q = max_norm2 > 1e-10
    return rmsd_direct, valid_q


def _kabsch_fallback_f64(A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    """
    Vectorized CPU ``float64`` Kabsch fallback used only for degenerate
    double/triple-root pairs (e.g., collinear molecules or exact reflections of
    regular polyhedra).
    """
    a64 = A_np.astype(np.float64, copy=False)
    b64 = B_np.astype(np.float64, copy=False)
    h = np.einsum("pni,pnj->pij", a64, b64)
    u, _, vt = np.linalg.svd(h)
    rot = np.matmul(u, vt)
    neg = np.linalg.det(rot) < 0.0
    if np.any(neg):
        u[neg, :, -1] *= -1.0
        rot[neg] = np.matmul(u[neg], vt[neg])
    diff = np.matmul(a64, rot) - b64
    return np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1)).astype(np.float32)


def _prepare_coords(
    coords: Union[mx.array, np.ndarray],
    atom_indices: Optional[Union[list[int], np.ndarray, mx.array]] = None,
) -> mx.array:
    """Validate and optionally subset coordinate tensor to shape ``(K, N_sel, 3)`` float32."""
    if not isinstance(coords, mx.array):
        coords = mx.array(coords)
    coords = coords.astype(mx.float32)

    if coords.ndim != 3 or coords.shape[2] != 3:
        raise ValueError(
            f"coords must have shape (K, N_atoms, 3); got shape {tuple(coords.shape)}!"
        )
    if coords.shape[1] < 1:
        raise ValueError("coords must contain at least 1 atom!")

    if atom_indices is not None:
        idx_np = np.asarray(atom_indices, dtype=np.int64)
        if idx_np.ndim != 1 or idx_np.size == 0:
            raise ValueError("atom_indices must be a non-empty 1D sequence of atom indices!")
        n_atoms = coords.shape[1]
        if int(idx_np.min()) < 0 or int(idx_np.max()) >= n_atoms:
            raise ValueError(
                f"atom_indices out of bounds for {n_atoms} atoms "
                f"(min={int(idx_np.min())}, max={int(idx_np.max())})!"
            )
        coords = coords[:, mx.array(idx_np.astype(np.int32)), :]

    return coords


def get_rmsd_matrix(
    coords: Union[mx.array, np.ndarray],
    atom_indices: Optional[Union[list[int], np.ndarray, mx.array]] = None,
    chunk_size: int = 1024,
    output: str = "array",
) -> Union[np.ndarray, float]:
    """
    Compute pairwise Kabsch-aligned RMSD between ``K`` conformers on Apple Silicon GPU
    using Theobald's Quaternion Characteristic Polynomial (QCP).

    Matches the output contract and chunked zero-copy memoryview pattern of
    :func:`mlx_cluster.get_tanimoto`.

    :param coords: mx.array or np.ndarray
        3D atomic coordinates of shape ``(K, N_atoms, 3)`` in Angstroms.
    :param atom_indices: Optional[Union[list[int], np.ndarray, mx.array]]
        Optional 1D atom index subset (e.g., heavy-atom indices) used for alignment
        and RMSD computation. Defaults to all atoms.
    :param chunk_size: int
        Tile dimension ``(chunk_size, chunk_size)`` processed per GPU evaluation to
        stay within Metal buffer limits. Must be ``>= 1``.
    :param output: str
        Output format: ``"array"`` returns the condensed lower triangle of shape
        ``(K*(K-1)/2,)`` (compatible with RDKit ``Butina.ClusterData``), ``"matrix"``
        returns the full symmetric ``(K, K)`` distance matrix with zero diagonal, and
        ``"avg"`` or ``"average"`` returns the mean pairwise RMSD as a Python ``float``.
    :return:
        For ``"array"`` or ``"matrix"``, a ``np.float32`` array of pairwise RMSDs in
        Angstroms. For ``"avg"`` or ``"average"``, a ``float`` mean pairwise RMSD.
    """
    if output not in _VALID_OUTPUTS:
        raise ValueError(
            "Unknown output type! Can only be 'array', 'matrix', 'avg', or 'average'!"
        )
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1!")

    coords_mx = _prepare_coords(coords, atom_indices=atom_indices)
    k_confs, n_atoms, _ = coords_mx.shape
    if k_confs < 2:
        raise ValueError("Need at least 2 conformers to calculate RMSD matrix!")

    # Center coordinates and compute Frobenius norms on GPU once
    centered = coords_mx - mx.mean(coords_mx, axis=1, keepdims=True)
    g_norms = mx.sum(centered * centered, axis=(1, 2))
    s_norms = mx.sqrt(mx.maximum(g_norms, 1e-30))
    unit_coords = centered / s_norms[:, None, None]
    mx.eval(centered, s_norms, unit_coords)
    centered_np = np.asarray(memoryview(centered))

    inv_n_mx = mx.array(1.0 / float(n_atoms), dtype=mx.float32)

    results = None
    total_rmsd_sum = 0.0
    if output == "array":
        results = np.empty(k_confs * (k_confs - 1) // 2, dtype=np.float32)
    elif output == "matrix":
        results = np.zeros((k_confs, k_confs), dtype=np.float32)

    # Process strictly lower-triangular tiles (j <= i) to halve GPU compute,
    # guarantee exact symmetry, and cap peak tile memory at O(chunk_size^2).
    for i in range(0, k_confs, chunk_size):
        end_i = min(i + chunk_size, k_confs)
        ci = end_i - i
        an_chunk = unit_coords[i:end_i]
        sa_chunk = s_norms[i:end_i]

        for j in range(0, i + 1, chunk_size):
            end_j = min(j + chunk_size, k_confs)
            cj = end_j - j
            bn_chunk = unit_coords[j:end_j]
            sb_chunk = s_norms[j:end_j]

            rmsd_mx, m_mx, lam_mx, degen_mx = _qcp_quartic_block(
                an_chunk, bn_chunk, sa_chunk, sb_chunk, inv_n_mx
            )
            mx.eval(rmsd_mx, m_mx, lam_mx, degen_mx)

            # Zero-copy NumPy views; keep MLX arrays alive until tile extraction ends
            tile_view = np.asarray(memoryview(rmsd_mx))
            degen_view = np.asarray(memoryview(degen_mx))

            if j == i:
                valid_pair = np.tril(np.ones((ci, cj), dtype=bool), k=-1)
            else:
                valid_pair = np.ones((ci, cj), dtype=bool)

            degen_mask = valid_pair & degen_view
            small_mask = valid_pair & (~degen_mask) & (tile_view < _SMALL_RMSD_THRESH)

            if np.any(small_mask) or np.any(degen_mask):
                tile_rmsd = tile_view.copy()
                si, sj = np.where(small_mask)
                if si.size > 0:
                    idx_i_global = mx.array((i + si).astype(np.int32))
                    idx_j_global = mx.array((j + sj).astype(np.int32))
                    idx_i_local = mx.array(si.astype(np.int32))
                    idx_j_local = mx.array(sj.astype(np.int32))
                    r_ref_mx, v_ref_mx = _refine_small_rmsd_gpu(
                        centered[idx_i_global],
                        centered[idx_j_global],
                        m_mx[idx_i_local, idx_j_local],
                        lam_mx[idx_i_local, idx_j_local],
                    )
                    mx.eval(r_ref_mx, v_ref_mx)
                    r_ref = np.asarray(memoryview(r_ref_mx))
                    v_ref = np.asarray(memoryview(v_ref_mx))
                    if np.any(v_ref):
                        tile_rmsd[si[v_ref], sj[v_ref]] = r_ref[v_ref]
                    if np.any(~v_ref):
                        degen_mask[si[~v_ref], sj[~v_ref]] = True

                di, dj = np.where(degen_mask)
                if di.size > 0:
                    tile_rmsd[di, dj] = _kabsch_fallback_f64(
                        centered_np[i + di], centered_np[j + dj]
                    )
            else:
                tile_rmsd = tile_view

            if output == "array":
                if j < i:
                    for local_r in range(ci):
                        r = i + local_r
                        base = r * (r - 1) // 2 + j
                        results[base : base + cj] = tile_rmsd[local_r, :]
                else:
                    for local_r in range(1, ci):
                        r = i + local_r
                        base = r * (r - 1) // 2 + i
                        results[base : base + local_r] = tile_rmsd[local_r, :local_r]
            elif output == "matrix":
                if j < i:
                    results[i:end_i, j:end_j] = tile_rmsd
                    results[j:end_j, i:end_i] = tile_rmsd.T
                else:
                    block = np.tril(tile_rmsd, k=-1)
                    results[i:end_i, i:end_i] = block + block.T
            else:
                if j < i:
                    total_rmsd_sum += float(tile_rmsd.sum(dtype=np.float64))
                else:
                    total_rmsd_sum += float(
                        np.tril(tile_rmsd, k=-1).sum(dtype=np.float64)
                    )

    if output == "array" or output == "matrix":
        return results
    total_pairs = (k_confs * (k_confs - 1)) / 2.0
    return float(total_rmsd_sum / total_pairs)


def cluster_conformers(
    coords: Union[mx.array, np.ndarray],
    cutoff: float = 0.5,
    method: str = "butina",
    atom_indices: Optional[Union[list[int], np.ndarray, mx.array]] = None,
    chunk_size: int = 1024,
    **kwargs,
) -> Union[list, np.ndarray]:
    """
    Cluster 3D conformers by pairwise Kabsch RMSD using GPU QCP distances and
    RDKit Butina (matching :func:`mlx_cluster.butina`) or :class:`mlx_cluster.HDBSCAN`.

    :param coords: mx.array or np.ndarray
        3D atomic coordinates of shape ``(K, N_atoms, 3)`` in Angstroms.
    :param cutoff: float
        RMSD clustering cutoff in Angstroms (used when ``method="butina"``).
    :param method: str
        Clustering algorithm: ``"butina"`` or ``"hdbscan"``.
    :param atom_indices: Optional[Union[list[int], np.ndarray, mx.array]]
        Optional 1D atom index subset (e.g., heavy-atom indices) for RMSD alignment.
    :param chunk_size: int
        Tile dimension passed to :func:`get_rmsd_matrix`.
    :param kwargs:
        Method-specific keyword arguments:
        - For ``method="butina"``: ``reordering: bool = False``.
        - For ``method="hdbscan"``: ``min_cluster_size: int = 5``,
          ``min_samples: Optional[int] = None``.
    :return:
        For ``method="butina"``, a ``list`` of tuples of conformer indices sorted
        largest-first (first index of each tuple is the cluster centroid).
        For ``method="hdbscan"``, a ``(K,)`` ``np.int64`` array of cluster labels
        with ``-1`` marking noise.
    """
    if not isinstance(method, str) or method.lower() not in _VALID_METHODS:
        raise ValueError("Unknown clustering method! Can only be 'butina' or 'hdbscan'!")
    method_norm = method.lower()

    coords_mx = _prepare_coords(coords, atom_indices=atom_indices)
    k_confs = coords_mx.shape[0]
    if k_confs < 1:
        raise ValueError("Need at least 1 conformer to cluster!")

    if method_norm == "butina":
        if cutoff < 0.0:
            raise ValueError("cutoff must be non-negative!")
        reordering = kwargs.pop("reordering", False)
        if kwargs:
            raise TypeError(
                f"Unexpected keyword argument(s) for method='butina': {', '.join(sorted(kwargs))}"
            )
        if k_confs == 1:
            return [(0,)]

        distance_matrix = get_rmsd_matrix(
            coords_mx, atom_indices=None, chunk_size=chunk_size, output="matrix"
        )
        clusters = Butina.ClusterData(
            distance_matrix, k_confs, cutoff, isDistData=True, reordering=reordering
        )
        return sorted(clusters, key=len, reverse=True)

    # method_norm == "hdbscan": reuse mlx_cluster.HDBSCAN's exact GPU core-distance,
    # Prim MST, union-find single-linkage, condensed tree, and EOM extraction stages
    # on the precomputed (K, K) QCP RMSD matrix.
    min_cluster_size = kwargs.pop("min_cluster_size", 5)
    min_samples = kwargs.pop("min_samples", None)
    if kwargs:
        raise TypeError(
            f"Unexpected keyword argument(s) for method='hdbscan': {', '.join(sorted(kwargs))}"
        )

    # Delegate parameter validation to HDBSCAN
    HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    eff_min_samples = min_samples if min_samples is not None else min_cluster_size
    if k_confs < max(min_cluster_size, eff_min_samples):
        raise ValueError(
            f"Need at least {max(min_cluster_size, eff_min_samples)} samples to cluster!"
        )

    distance_matrix = get_rmsd_matrix(
        coords_mx, atom_indices=None, chunk_size=chunk_size, output="matrix"
    )
    core = HDBSCAN._core_distances(distance_matrix, eff_min_samples)
    dist64 = distance_matrix.astype(np.float64)
    linkage = HDBSCAN._single_linkage(
        HDBSCAN._mutual_reachability_mst(dist64, core), k_confs
    )
    tree = HDBSCAN._condense_tree(linkage, k_confs, min_cluster_size)
    return HDBSCAN._extract_clusters(tree, HDBSCAN._cluster_stability(tree), k_confs)

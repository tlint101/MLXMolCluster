"""GPU-native 4D->3D Distance Geometry embedding and ETKDGv3 refinement in MLX.

Combines GPU block-4 orthogonal subspace iteration (zero ``mx.linalg.eigh``) with fused
Apple Silicon Metal kernels for 4D distance bounds violation, chiral tetrahedral volumes,
and 3D ETKDGv3 experimental-torsion / planarity / E-Z stereochemistry potentials.
"""

from __future__ import annotations

from typing import Optional

import mlx.core as mx

from .forcefield import _cross3, _safe_dihedral_cos, _safe_dist, _use_metal_kernels, gather_atoms
from .optimizers import fire_minimize, lbfgs_minimize
from .prep import BucketBatch, MolSystem, collate_bucket


# ---------------------------------------------------------------------------
# Fused Metal Kernels for Stage 1/2 DG (4D) and Stage 3 ETKDGv3 (3D)
# ---------------------------------------------------------------------------

_DG_4D_PAIRWISE_SRC = r"""
uint gid = thread_position_in_grid.x;
uint M = shape_info[0];
uint K = shape_info[1];
uint N = shape_info[2];
if (gid >= M * K * N) return;

uint conf = gid / N;
uint i = gid % N;
uint m = conf / K;
uint gbase = gid * 4;

if (atom_mask[m * N + i] < 0.5f) {
    out_grad[gbase] = 0.0f;
    out_grad[gbase + 1] = 0.0f;
    out_grad[gbase + 2] = 0.0f;
    out_grad[gbase + 3] = 0.0f;
    out_e_atom[gid] = 0.0f;
    return;
}

float w_4d = weights[0];
uint cbase = conf * N * 4;
float4 ri = float4(coords[cbase + i * 4], coords[cbase + i * 4 + 1], coords[cbase + i * 4 + 2], coords[cbase + i * 4 + 3]);
uint row_base = m * N * N + i * N;

float e_acc = 0.5f * w_4d * ri.w * ri.w;
float4 g_acc = float4(0.0f, 0.0f, 0.0f, w_4d * ri.w);

for (uint j = 0; j < N; ++j) {
    if (j == i) continue;
    uint pij = row_base + j;
    if (dg_mask[pij] < 0.5f) continue;

    float4 rj = float4(coords[cbase + j * 4], coords[cbase + j * 4 + 1], coords[cbase + j * 4 + 2], coords[cbase + j * 4 + 3]);
    float4 d = ri - rj;
    float d2 = dot(d, d);

    float bu = bounds_upper[pij];
    float u2 = max(bu * bu, 1e-6f);
    if (upper_mask[pij] > 0.5f && d2 > u2) {
        float val_u = d2 / u2 - 1.0f;
        e_acc += 0.5f * val_u * val_u;
        g_acc += (4.0f * val_u / u2) * d;
    } else {
        float bl = bounds_lower[pij];
        float l2 = bl * bl;
        if (d2 < l2 && l2 > 1e-6f) {
            float denom = max(l2 + d2, 1e-6f);
            float diff_l = l2 - d2;
            float val_l = diff_l / denom;
            e_acc += 0.5f * val_l * val_l;
            g_acc += (-8.0f * l2 * diff_l / (denom * denom * denom)) * d;
        }
    }
}

out_grad[gbase] = g_acc.x;
out_grad[gbase + 1] = g_acc.y;
out_grad[gbase + 2] = g_acc.z;
out_grad[gbase + 3] = g_acc.w;
out_e_atom[gid] = e_acc;
"""

_CHIRAL_4D_SRC = r"""
uint tid = thread_position_in_grid.x;
uint M = shape_info[0];
uint K = shape_info[1];
uint N = shape_info[2];
uint n_ch = shape_info[3];
uint stride_d = shape_info[4];
if (tid >= M * K) return;

uint m = tid / K;
uint cbase = tid * N * stride_d;
for (uint i = 0; i < N * stride_d; ++i) {
    out_grad[cbase + i] = 0.0f;
}

float w_ch = weights[0];
float e_tot = 0.0f;
uint ch_base = m * n_ch;

for (uint t = 0; t < n_ch; ++t) {
    uint p = ch_base + t;
    if (chiral_mask[p] < 0.5f) continue;
    uint a0 = (uint)chiral_idx[p * 4 + 0];
    uint a1 = (uint)chiral_idx[p * 4 + 1];
    uint a2 = (uint)chiral_idx[p * 4 + 2];
    uint a3 = (uint)chiral_idx[p * 4 + 3];
    float3 r0 = float3(coords[cbase + a0 * stride_d], coords[cbase + a0 * stride_d + 1], coords[cbase + a0 * stride_d + 2]);
    float3 r1 = float3(coords[cbase + a1 * stride_d], coords[cbase + a1 * stride_d + 1], coords[cbase + a1 * stride_d + 2]);
    float3 r2 = float3(coords[cbase + a2 * stride_d], coords[cbase + a2 * stride_d + 1], coords[cbase + a2 * stride_d + 2]);
    float3 r3 = float3(coords[cbase + a3 * stride_d], coords[cbase + a3 * stride_d + 1], coords[cbase + a3 * stride_d + 2]);

    float3 d0 = r0 - r3;
    float3 d1 = r1 - r3;
    float3 d2 = r2 - r3;
    float3 c12 = cross(d1, d2);
    float vol = dot(d0, c12);
    float vlo = chiral_vol_lo[p];
    float vhi = chiral_vol_hi[p];
    float dE_dV = 0.0f;
    if (vol < vlo) {
        float diff = vlo - vol;
        e_tot += w_ch * diff * diff;
        dE_dV = -2.0f * w_ch * diff;
    } else if (vol > vhi) {
        float diff = vol - vhi;
        e_tot += w_ch * diff * diff;
        dE_dV = 2.0f * w_ch * diff;
    }
    if (dE_dV != 0.0f) {
        float3 g0 = dE_dV * c12;
        float3 g1 = dE_dV * cross(d2, d0);
        float3 g2 = dE_dV * cross(d0, d1);
        float3 g3 = -(g0 + g1 + g2);
        out_grad[cbase + a0 * stride_d] += g0.x; out_grad[cbase + a0 * stride_d + 1] += g0.y; out_grad[cbase + a0 * stride_d + 2] += g0.z;
        out_grad[cbase + a1 * stride_d] += g1.x; out_grad[cbase + a1 * stride_d + 1] += g1.y; out_grad[cbase + a1 * stride_d + 2] += g1.z;
        out_grad[cbase + a2 * stride_d] += g2.x; out_grad[cbase + a2 * stride_d + 1] += g2.y; out_grad[cbase + a2 * stride_d + 2] += g2.z;
        out_grad[cbase + a3 * stride_d] += g3.x; out_grad[cbase + a3 * stride_d + 1] += g3.y; out_grad[cbase + a3 * stride_d + 2] += g3.z;
    }

    // Center-in-tetrahedron sub-volume barriers for 4-coordinate chiral centers
    if (chiral_is_4coord[p] > 0.5f) {
        uint ac = (uint)chiral_center[p];
        float3 rc = float3(coords[cbase + ac * stride_d], coords[cbase + ac * stride_d + 1], coords[cbase + ac * stride_d + 2]);
        float sign = chiral_sign[p];
        float smin = chiral_subvol_min[p];
        uint idxs[4][4] = {{ac, a1, a2, a3}, {a0, ac, a2, a3}, {a0, a1, ac, a3}, {a0, a1, a2, ac}};
        float3 pts[4][4] = {{rc, r1, r2, r3}, {r0, rc, r2, r3}, {r0, r1, rc, r3}, {r0, r1, r2, rc}};
        for (int s = 0; s < 4; ++s) {
            float3 u0 = pts[s][0] - pts[s][3];
            float3 u1 = pts[s][1] - pts[s][3];
            float3 u2 = pts[s][2] - pts[s][3];
            float3 cr12 = cross(u1, u2);
            float vs = dot(u0, cr12);
            float margin = smin - sign * vs;
            if (margin > 0.0f) {
                e_tot += 0.5f * w_ch * margin * margin;
                float f_s = -w_ch * margin * sign;
                float3 gs0 = f_s * cr12;
                float3 gs1 = f_s * cross(u2, u0);
                float3 gs2 = f_s * cross(u0, u1);
                float3 gs3 = -(gs0 + gs1 + gs2);
                uint q0 = idxs[s][0], q1 = idxs[s][1], q2 = idxs[s][2], q3 = idxs[s][3];
                out_grad[cbase + q0 * stride_d] += gs0.x; out_grad[cbase + q0 * stride_d + 1] += gs0.y; out_grad[cbase + q0 * stride_d + 2] += gs0.z;
                out_grad[cbase + q1 * stride_d] += gs1.x; out_grad[cbase + q1 * stride_d + 1] += gs1.y; out_grad[cbase + q1 * stride_d + 2] += gs1.z;
                out_grad[cbase + q2 * stride_d] += gs2.x; out_grad[cbase + q2 * stride_d + 1] += gs2.y; out_grad[cbase + q2 * stride_d + 2] += gs2.z;
                out_grad[cbase + q3 * stride_d] += gs3.x; out_grad[cbase + q3 * stride_d + 1] += gs3.y; out_grad[cbase + q3 * stride_d + 2] += gs3.z;
            }
        }
    }
}

out_energy[tid] = e_tot;
"""

_ETK_3D_BONDED_SRC = r"""
uint tid = thread_position_in_grid.x;
uint M = shape_info[0];
uint K = shape_info[1];
uint N = shape_info[2];
uint n_tor = shape_info[3];
uint n_imp = shape_info[4];
uint n_dst = shape_info[5];
uint n_ez  = shape_info[6];
if (tid >= M * K) return;

uint m = tid / K;
uint cbase = tid * N * 3;
for (uint i = 0; i < N * 3; ++i) {
    out_grad[cbase + i] = 0.0f;
}

float e_tot = 0.0f;

// 1. CSD M6 experimental torsions (Chebyshev T1..T6)
uint tb = m * n_tor;
for (uint t = 0; t < n_tor; ++t) {
    uint p = tb + t;
    if (etk_tors_mask[p] < 0.5f) continue;
    uint ai = (uint)etk_tors_idx[p * 4 + 0];
    uint aj = (uint)etk_tors_idx[p * 4 + 1];
    uint ak = (uint)etk_tors_idx[p * 4 + 2];
    uint al = (uint)etk_tors_idx[p * 4 + 3];
    float3 ri = float3(coords[cbase + ai * 3], coords[cbase + ai * 3 + 1], coords[cbase + ai * 3 + 2]);
    float3 rj = float3(coords[cbase + aj * 3], coords[cbase + aj * 3 + 1], coords[cbase + aj * 3 + 2]);
    float3 rk = float3(coords[cbase + ak * 3], coords[cbase + ak * 3 + 1], coords[cbase + ak * 3 + 2]);
    float3 rl = float3(coords[cbase + al * 3], coords[cbase + al * 3 + 1], coords[cbase + al * 3 + 2]);
    float3 b1 = ri - rj, b2 = rk - rj, b3 = rj - rk, b4 = rl - rk;
    float3 n1 = cross(b1, b2), n2 = cross(b3, b4);
    float inv_n1 = 1.0f / sqrt(dot(n1, n1) + 1e-12f);
    float inv_n2 = 1.0f / sqrt(dot(n2, n2) + 1e-12f);
    float c = dot(n1, n2) * inv_n1 * inv_n2;
    float c2 = 2.0f * c * c - 1.0f;
    float c3 = 4.0f * c * c * c - 3.0f * c;
    float c4 = 2.0f * c2 * c2 - 1.0f;
    float c5 = 2.0f * c * c4 - c3;
    float c6 = 2.0f * c3 * c3 - 1.0f;
    // Derivatives dT_m/dc
    float d1 = 1.0f;
    float d2 = 4.0f * c;
    float d3 = 12.0f * c * c - 3.0f;
    float d4 = 8.0f * c2 * d2;
    float d5 = 2.0f * c4 + 2.0f * c * d4 - d3;
    float d6 = 4.0f * c3 * d3;

    float T[6] = {c, c2, c3, c4, c5, c6};
    float dT[6] = {d1, d2, d3, d4, d5, d6};
    float dE_dc = 0.0f;
    for (uint k_i = 0; k_i < 6; ++k_i) {
        float vk = etk_tors_V[p * 6 + k_i];
        float sk = etk_tors_signs[p * 6 + k_i];
        e_tot += vk * (1.0f + sk * T[k_i]);
        dE_dc += vk * sk * dT[k_i];
    }
    float3 g_n1 = dE_dc * (n2 * (inv_n1 * inv_n2) - n1 * (c * inv_n1 * inv_n1));
    float3 g_n2 = dE_dc * (n1 * (inv_n1 * inv_n2) - n2 * (c * inv_n2 * inv_n2));
    float3 g_b1 = cross(b2, g_n1);
    float3 g_b2 = cross(g_n1, b1);
    float3 g_b3 = cross(b4, g_n2);
    float3 g_b4 = cross(g_n2, b3);
    float3 gi = g_b1, gj = -g_b1 - g_b2 + g_b3, gk = g_b2 - g_b3 - g_b4, gl = g_b4;
    out_grad[cbase + ai * 3] += gi.x; out_grad[cbase + ai * 3 + 1] += gi.y; out_grad[cbase + ai * 3 + 2] += gi.z;
    out_grad[cbase + aj * 3] += gj.x; out_grad[cbase + aj * 3 + 1] += gj.y; out_grad[cbase + aj * 3 + 2] += gj.z;
    out_grad[cbase + ak * 3] += gk.x; out_grad[cbase + ak * 3 + 1] += gk.y; out_grad[cbase + ak * 3 + 2] += gk.z;
    out_grad[cbase + al * 3] += gl.x; out_grad[cbase + al * 3 + 1] += gl.y; out_grad[cbase + al * 3 + 2] += gl.z;
}

// 2. Algebraic sp2 improper planarity: K * (n . v)^2 / ((|n|^2 + eps)(|v|^2 + eps))
uint ib = m * n_imp;
for (uint t = 0; t < n_imp; ++t) {
    uint p = ib + t;
    if (etk_imp_mask[p] < 0.5f) continue;
    uint ai = (uint)etk_imp_idx[p * 4 + 0];
    uint aj = (uint)etk_imp_idx[p * 4 + 1];
    uint ak = (uint)etk_imp_idx[p * 4 + 2];
    uint al = (uint)etk_imp_idx[p * 4 + 3];
    float3 ri = float3(coords[cbase + ai * 3], coords[cbase + ai * 3 + 1], coords[cbase + ai * 3 + 2]);
    float3 rj = float3(coords[cbase + aj * 3], coords[cbase + aj * 3 + 1], coords[cbase + aj * 3 + 2]);
    float3 rk = float3(coords[cbase + ak * 3], coords[cbase + ak * 3 + 1], coords[cbase + ak * 3 + 2]);
    float3 rl = float3(coords[cbase + al * 3], coords[cbase + al * 3 + 1], coords[cbase + al * 3 + 2]);
    float3 vji = ri - rj, vjk = rk - rj, vjl = rl - rj;
    float3 nv = cross(vji, vjk);
    float n2 = dot(nv, nv) + 1e-8f;
    float v2 = dot(vjl, vjl) + 1e-8f;
    float nv_dot = dot(nv, vjl);
    float ki = etk_imp_k[p];
    float e_i = ki * (nv_dot * nv_dot) / (n2 * v2);
    e_tot += e_i;
    float denom = n2 * v2;
    float3 g_n = (2.0f * ki * nv_dot / denom) * vjl - (2.0f * e_i / n2) * nv;
    float3 gl  = (2.0f * ki * nv_dot / denom) * nv  - (2.0f * e_i / v2) * vjl;
    float3 gi = cross(vjk, g_n);
    float3 gk = cross(g_n, vji);
    float3 gj = -(gi + gk + gl);
    out_grad[cbase + ai * 3] += gi.x; out_grad[cbase + ai * 3 + 1] += gi.y; out_grad[cbase + ai * 3 + 2] += gi.z;
    out_grad[cbase + aj * 3] += gj.x; out_grad[cbase + aj * 3 + 1] += gj.y; out_grad[cbase + aj * 3 + 2] += gj.z;
    out_grad[cbase + ak * 3] += gk.x; out_grad[cbase + ak * 3 + 1] += gk.y; out_grad[cbase + ak * 3 + 2] += gk.z;
    out_grad[cbase + al * 3] += gl.x; out_grad[cbase + al * 3 + 1] += gl.y; out_grad[cbase + al * 3 + 2] += gl.z;
}

// 3. Flat-bottom 1-2, 1-3, 1-4 distance constraints
uint db = m * n_dst;
for (uint t = 0; t < n_dst; ++t) {
    uint p = db + t;
    if (etk_dist_mask[p] < 0.5f) continue;
    uint ai = (uint)etk_dist_idx[p * 2 + 0];
    uint aj = (uint)etk_dist_idx[p * 2 + 1];
    float3 ri = float3(coords[cbase + ai * 3], coords[cbase + ai * 3 + 1], coords[cbase + ai * 3 + 2]);
    float3 rj = float3(coords[cbase + aj * 3], coords[cbase + aj * 3 + 1], coords[cbase + aj * 3 + 2]);
    float3 d = ri - rj;
    float r = sqrt(dot(d, d) + 1e-12f);
    float lo = etk_dist_lo[p], hi = etk_dist_hi[p], kd = etk_dist_k[p];
    float c_f = 0.0f;
    if (r < lo) {
        float v = lo - r;
        e_tot += 0.5f * kd * v * v;
        c_f = -kd * v / r;
    } else if (r > hi) {
        float v = r - hi;
        e_tot += 0.5f * kd * v * v;
        c_f = kd * v / r;
    }
    if (c_f != 0.0f) {
        float3 g = c_f * d;
        out_grad[cbase + ai * 3] += g.x; out_grad[cbase + ai * 3 + 1] += g.y; out_grad[cbase + ai * 3 + 2] += g.z;
        out_grad[cbase + aj * 3] -= g.x; out_grad[cbase + aj * 3 + 1] -= g.y; out_grad[cbase + aj * 3 + 2] -= g.z;
    }
}

// 4. E/Z double-bond stereochemistry restraint: 15 * (target_cos - cos_phi)^2
uint eb = m * n_ez;
for (uint t = 0; t < n_ez; ++t) {
    uint p = eb + t;
    if (ez_mask[p] < 0.5f) continue;
    uint ai = (uint)ez_idx[p * 4 + 0];
    uint aj = (uint)ez_idx[p * 4 + 1];
    uint ak = (uint)ez_idx[p * 4 + 2];
    uint al = (uint)ez_idx[p * 4 + 3];
    float3 ri = float3(coords[cbase + ai * 3], coords[cbase + ai * 3 + 1], coords[cbase + ai * 3 + 2]);
    float3 rj = float3(coords[cbase + aj * 3], coords[cbase + aj * 3 + 1], coords[cbase + aj * 3 + 2]);
    float3 rk = float3(coords[cbase + ak * 3], coords[cbase + ak * 3 + 1], coords[cbase + ak * 3 + 2]);
    float3 rl = float3(coords[cbase + al * 3], coords[cbase + al * 3 + 1], coords[cbase + al * 3 + 2]);
    float3 b1 = ri - rj, b2 = rk - rj, b3 = rj - rk, b4 = rl - rk;
    float3 n1 = cross(b1, b2), n2 = cross(b3, b4);
    float inv_n1 = 1.0f / sqrt(dot(n1, n1) + 1e-12f);
    float inv_n2 = 1.0f / sqrt(dot(n2, n2) + 1e-12f);
    float c = dot(n1, n2) * inv_n1 * inv_n2;
    float diff = ez_target_cos[p] - c;
    e_tot += 15.0f * diff * diff;
    float dE_dc = -30.0f * diff;
    float3 g_n1 = dE_dc * (n2 * (inv_n1 * inv_n2) - n1 * (c * inv_n1 * inv_n1));
    float3 g_n2 = dE_dc * (n1 * (inv_n1 * inv_n2) - n2 * (c * inv_n2 * inv_n2));
    float3 g_b1 = cross(b2, g_n1);
    float3 g_b2 = cross(g_n1, b1);
    float3 g_b3 = cross(b4, g_n2);
    float3 g_b4 = cross(g_n2, b3);
    float3 gi = g_b1, gj = -g_b1 - g_b2 + g_b3, gk = g_b2 - g_b3 - g_b4, gl = g_b4;
    out_grad[cbase + ai * 3] += gi.x; out_grad[cbase + ai * 3 + 1] += gi.y; out_grad[cbase + ai * 3 + 2] += gi.z;
    out_grad[cbase + aj * 3] += gj.x; out_grad[cbase + aj * 3 + 1] += gj.y; out_grad[cbase + aj * 3 + 2] += gj.z;
    out_grad[cbase + ak * 3] += gk.x; out_grad[cbase + ak * 3 + 1] += gk.y; out_grad[cbase + ak * 3 + 2] += gk.z;
    out_grad[cbase + al * 3] += gl.x; out_grad[cbase + al * 3 + 1] += gl.y; out_grad[cbase + al * 3 + 2] += gl.z;
}

out_energy[tid] = e_tot;
"""

_ETK_LOWER_3D_SRC = r"""
uint gid = thread_position_in_grid.x;
uint M = shape_info[0];
uint K = shape_info[1];
uint N = shape_info[2];
if (gid >= M * K * N) return;

uint conf = gid / N;
uint i = gid % N;
uint m = conf / K;
uint gbase = gid * 3;

if (atom_mask[m * N + i] < 0.5f) {
    out_grad[gbase] = 0.0f;
    out_grad[gbase + 1] = 0.0f;
    out_grad[gbase + 2] = 0.0f;
    out_e_atom[gid] = 0.0f;
    return;
}

float w_lo = weights[0];
uint cbase = conf * N * 3;
float3 ri = float3(coords[cbase + i * 3], coords[cbase + i * 3 + 1], coords[cbase + i * 3 + 2]);
uint row_base = m * N * N + i * N;

float e_acc = 0.0f;
float3 g_acc = float3(0.0f);

for (uint j = 0; j < N; ++j) {
    if (j == i) continue;
    uint pij = row_base + j;
    if (dg_mask[pij] < 0.5f) continue;
    float bl = bounds_lower[pij];
    float l2 = bl * bl;
    if (l2 <= 1e-6f) continue;
    float3 rj = float3(coords[cbase + j * 3], coords[cbase + j * 3 + 1], coords[cbase + j * 3 + 2]);
    float3 d = ri - rj;
    float d2 = dot(d, d);
    if (d2 < l2) {
        float denom = max(l2 + d2, 1e-6f);
        float diff_l = l2 - d2;
        float val_l = diff_l / denom;
        e_acc += 0.5f * w_lo * val_l * val_l;
        g_acc += (-8.0f * w_lo * l2 * diff_l / (denom * denom * denom)) * d;
    }
}

out_grad[gbase] = g_acc.x;
out_grad[gbase + 1] = g_acc.y;
out_grad[gbase + 2] = g_acc.z;
out_e_atom[gid] = e_acc;
"""

_DG_4D_PAIRWISE_KERNEL = mx.fast.metal_kernel(
    name="mlx_cluster_dg_4d_pairwise_fused",
    input_names=["coords", "shape_info", "weights", "atom_mask", "bounds_lower", "bounds_upper", "dg_mask", "upper_mask"],
    output_names=["out_e_atom", "out_grad"],
    source=_DG_4D_PAIRWISE_SRC,
)

_CHIRAL_KERNEL = mx.fast.metal_kernel(
    name="mlx_cluster_chiral_fused",
    input_names=[
        "coords", "shape_info", "weights",
        "chiral_idx", "chiral_center", "chiral_is_4coord",
        "chiral_vol_lo", "chiral_vol_hi", "chiral_sign", "chiral_subvol_min", "chiral_mask",
    ],
    output_names=["out_energy", "out_grad"],
    source=_CHIRAL_4D_SRC,
)

_ETK_3D_BONDED_KERNEL = mx.fast.metal_kernel(
    name="mlx_cluster_etk_3d_bonded_fused",
    input_names=[
        "coords", "shape_info",
        "etk_tors_idx", "etk_tors_V", "etk_tors_signs", "etk_tors_mask",
        "etk_imp_idx", "etk_imp_k", "etk_imp_mask",
        "etk_dist_idx", "etk_dist_lo", "etk_dist_hi", "etk_dist_k", "etk_dist_mask",
        "ez_idx", "ez_target_cos", "ez_mask",
    ],
    output_names=["out_energy", "out_grad"],
    source=_ETK_3D_BONDED_SRC,
)

_ETK_LOWER_3D_KERNEL = mx.fast.metal_kernel(
    name="mlx_cluster_etk_lower_3d_fused",
    input_names=["coords", "shape_info", "weights", "atom_mask", "bounds_lower", "dg_mask"],
    output_names=["out_e_atom", "out_grad"],
    source=_ETK_LOWER_3D_SRC,
)


def _as_bucket(sys_or_batch: BucketBatch | MolSystem) -> BucketBatch:
    if isinstance(sys_or_batch, BucketBatch):
        return sys_or_batch
    return collate_bucket([sys_or_batch], bucket_size=None, include_ff=False)


# ---------------------------------------------------------------------------
# GPU Coordinate Initialization (Zero mx.linalg.eigh / qr)
# ---------------------------------------------------------------------------


def _mgs4(z: mx.array, atom_mask: mx.array) -> mx.array:
    """Modified Gram-Schmidt orthonormalization of 4 columns (M, K, N, 4) — zero qr!"""
    z = z * atom_mask
    q0 = z[..., 0:1]
    q0 = q0 / mx.sqrt(mx.sum(q0 * q0, axis=2, keepdims=True) + 1e-12)

    q1 = z[..., 1:2]
    q1 = q1 - mx.sum(q0 * q1, axis=2, keepdims=True) * q0
    q1 = q1 / mx.sqrt(mx.sum(q1 * q1, axis=2, keepdims=True) + 1e-12)

    q2 = z[..., 2:3]
    q2 = q2 - mx.sum(q0 * q2, axis=2, keepdims=True) * q0
    q2 = q2 - mx.sum(q1 * q2, axis=2, keepdims=True) * q1
    q2 = q2 / mx.sqrt(mx.sum(q2 * q2, axis=2, keepdims=True) + 1e-12)

    q3 = z[..., 3:4]
    q3 = q3 - mx.sum(q0 * q3, axis=2, keepdims=True) * q0
    q3 = q3 - mx.sum(q1 * q3, axis=2, keepdims=True) * q1
    q3 = q3 - mx.sum(q2 * q3, axis=2, keepdims=True) * q2
    q3 = q3 / mx.sqrt(mx.sum(q3 * q3, axis=2, keepdims=True) + 1e-12)

    return mx.concatenate([q0, q1, q2, q3], axis=-1) * atom_mask


def _metric_embed_compiled(
    u_rand: mx.array,
    q_init: mx.array,
    neg_rand: mx.array,
    bounds_lower: mx.array,
    bounds_upper: mx.array,
    atom_mask: mx.array,
    num_atoms: mx.array,
) -> mx.array:
    """
    GPU-native metric-matrix embedding using Gershgorin-shifted block-4 orthogonal
    subspace iteration (100% mx.matmul + MGS4, zero mx.linalg.eigh).
    """
    u_sym = 0.5 * (u_rand + mx.swapaxes(u_rand, -2, -1))
    bl = bounds_lower[:, None, :, :]
    bu = bounds_upper[:, None, :, :]
    pair_mask = atom_mask[:, None, :, None] * atom_mask[:, None, None, :]

    d = (bl + u_sym * (bu - bl)) * pair_mask
    n = d.shape[-1]
    eye = mx.eye(n, dtype=mx.float32)[None, None, :, :]
    d = d * (1.0 - eye)
    s = d * d

    inv_n = 1.0 / mx.maximum(num_atoms[:, None, None, None], 1.0)
    row_mean = mx.sum(s, axis=-1, keepdims=True) * inv_n
    total_mean = mx.sum(s, axis=(-2, -1), keepdims=True) * (0.5 * inv_n * inv_n)
    d_i0_sq = row_mean - total_mean
    metric = 0.5 * (d_i0_sq + mx.swapaxes(d_i0_sq, -2, -1) - s) * pair_mask

    sigma = mx.max(mx.sum(mx.abs(metric), axis=-1), axis=-1, keepdims=True)[..., None]
    m_shift = metric + (sigma * eye) * pair_mask

    mask4 = atom_mask[:, None, :, None]
    q = _mgs4(q_init, mask4)
    for _ in range(25):
        q = _mgs4(mx.matmul(m_shift, q), mask4)

    mq = mx.matmul(metric, q)
    lam = mx.sum(q * mq, axis=2, keepdims=True)

    pos_coords = q * mx.sqrt(mx.maximum(lam, 1e-6))
    return mx.where(lam > 1e-4, pos_coords, neg_rand) * mask4


_METRIC_EMBED_COMPILED = mx.compile(_metric_embed_compiled)


def init_coords_4d(
    batch: BucketBatch,
    num_confs: int,
    init_method: str = "metric",
    box_size_mult: float = 2.0,
    key: Optional[mx.array] = None,
) -> mx.array:
    """
    Initialize ``(M, K, N_pad, 4)`` 4D coordinates on Apple Silicon GPU.

    :param batch: BucketBatch
        Collated molecule bucket.
    :param num_confs: int
        Number of conformers ``K`` per molecule.
    :param init_method: str
        ``"metric"`` (GPU block-4 power iteration) or ``"random_coords"`` (4D random box).
    :param box_size_mult: float
        Box multiplier for ``random_coords`` mode.
    :param key: Optional[mx.array]
        MLX PRNG key.
    :return: mx.array
        Initial 4D coordinates of shape ``(M, K, N_pad, 4)``, float32.
    """
    m = batch.num_mols
    n = batch.n_pad

    if init_method == "random_coords":
        k1 = mx.random.split(key)[0] if key is not None else None
        raw = mx.random.uniform(low=-1.0, high=1.0, shape=(m, num_confs, n, 4), key=k1)
        scale = (batch.box_radius * box_size_mult)[:, None, None, None]
        coords = raw * scale * batch.atom_mask[:, None, :, None]
        mx.eval(coords)
        return coords

    if init_method != "metric":
        raise ValueError(f"Unknown init_method '{init_method}'. Choose 'metric' or 'random_coords'.")

    if key is not None:
        k1, k2, k3 = mx.random.split(key, 3)
    else:
        k1 = k2 = k3 = None
    u_rand = mx.random.uniform(low=0.0, high=1.0, shape=(m, num_confs, n, n), key=k1)
    q_init = mx.random.normal(shape=(m, num_confs, n, 4), key=k2)
    neg_rand = mx.random.uniform(low=-1.0, high=1.0, shape=(m, num_confs, n, 4), key=k3)
    coords = _METRIC_EMBED_COMPILED(
        u_rand,
        q_init,
        neg_rand,
        batch.bounds_lower,
        batch.bounds_upper,
        batch.atom_mask,
        batch.num_atoms,
    )
    mx.eval(coords)
    return coords


# ---------------------------------------------------------------------------
# Stage 1 & 2: 4D -> 3D Distance-Geometry + Chiral Potential
# ---------------------------------------------------------------------------


def _signed_tet_volume(r0: mx.array, r1: mx.array, r2: mx.array, r3: mx.array) -> mx.array:
    """Signed parallelepiped volume (r0 - r3) . ((r1 - r3) x (r2 - r3))."""
    return mx.sum((r0 - r3) * _cross3(r1 - r3, r2 - r3), axis=-1)


def _chiral_energy(coords_3d: mx.array, batch: BucketBatch, include_subvol: bool = True) -> mx.array:
    """Pure-MLX flat-bottom chiral volume + center-in-tetrahedron penalty."""
    if not batch.has_chiral:
        return mx.zeros(coords_3d.shape[:2], dtype=mx.float32)

    mask = batch.chiral_mask[:, None, :]
    r0 = gather_atoms(coords_3d, batch.chiral_idx[:, :, 0])
    r1 = gather_atoms(coords_3d, batch.chiral_idx[:, :, 1])
    r2 = gather_atoms(coords_3d, batch.chiral_idx[:, :, 2])
    r3 = gather_atoms(coords_3d, batch.chiral_idx[:, :, 3])

    vol = _signed_tet_volume(r0, r1, r2, r3)
    lo_viol = mx.maximum(0.0, batch.chiral_vol_lo[:, None, :] - vol)
    hi_viol = mx.maximum(0.0, vol - batch.chiral_vol_hi[:, None, :])
    e = lo_viol * lo_viol + hi_viol * hi_viol

    if include_subvol:
        rc = gather_atoms(coords_3d, batch.chiral_center)
        sign = batch.chiral_sign[:, None, :]
        sub_min = batch.chiral_subvol_min[:, None, :]
        is_4 = batch.chiral_is_4coord[:, None, :]

        v0 = _signed_tet_volume(rc, r1, r2, r3)
        v1 = _signed_tet_volume(r0, rc, r2, r3)
        v2 = _signed_tet_volume(r0, r1, rc, r3)
        v3 = _signed_tet_volume(r0, r1, r2, rc)

        s0 = mx.maximum(0.0, sub_min - sign * v0)
        s1 = mx.maximum(0.0, sub_min - sign * v1)
        s2 = mx.maximum(0.0, sub_min - sign * v2)
        s3 = mx.maximum(0.0, sub_min - sign * v3)
        e = e + 0.5 * is_4 * (s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)

    return mx.sum(mx.where(mask > 0.5, e, 0.0), axis=-1)


def _chiral_energy_and_grad_metal(coords: mx.array, batch: BucketBatch, w_chiral: float) -> tuple[mx.array, mx.array]:
    m, k, n, d = coords.shape
    si = mx.array([m, k, n, batch.chiral_idx.shape[1], d], dtype=mx.uint32)
    w_arr = mx.array([float(w_chiral)], dtype=mx.float32)
    tot_c = m * k
    tg = min(64, tot_c)
    grid = (((tot_c + tg - 1) // tg) * tg, 1, 1)
    return _CHIRAL_KERNEL(
        inputs=[
            coords, si, w_arr,
            batch.chiral_idx, batch.chiral_center, batch.chiral_is_4coord,
            batch.chiral_vol_lo, batch.chiral_vol_hi, batch.chiral_sign, batch.chiral_subvol_min, batch.chiral_mask,
        ],
        grid=grid,
        threadgroup=(tg, 1, 1),
        output_shapes=[(m, k), (m, k, n, d)],
        output_dtypes=[mx.float32, mx.float32],
    )


def _dg_dist_energy_and_grad(
    coords: mx.array,
    bounds_lower: mx.array,
    bounds_upper: mx.array,
    dg_mask: mx.array,
    upper_mask: mx.array,
    atom_mask: mx.array,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX Blaney-Dixon distance-bounds violation energy + exact GEMM gradient."""
    r2 = mx.sum(coords * coords, axis=-1, keepdims=True)
    d2 = mx.maximum(r2 + mx.swapaxes(r2, -2, -1) - 2.0 * mx.matmul(coords, mx.swapaxes(coords, -2, -1)), 0.0)

    bl = bounds_lower[:, None, :, :]
    bu = bounds_upper[:, None, :, :]
    l2 = bl * bl
    u2 = mx.maximum(bu * bu, 1e-6)

    m_all = dg_mask[:, None, :, :] > 0.5
    m_up = upper_mask[:, None, :, :] > 0.5

    up_active = m_up & (d2 > u2)
    val_u = d2 / u2 - 1.0
    e_u = mx.where(up_active, val_u * val_u, 0.0)
    c_u = mx.where(up_active, 4.0 * val_u / u2, 0.0)

    lo_active = m_all & (d2 < l2) & (l2 > 1e-6)
    denom = mx.maximum(l2 + d2, 1e-6)
    diff_l = l2 - d2
    val_l = diff_l / denom
    e_l = mx.where(lo_active, val_l * val_l, 0.0)
    c_l = mx.where(lo_active, -8.0 * l2 * diff_l / (denom * denom * denom), 0.0)

    e_dist = 0.5 * mx.sum(e_u + e_l, axis=(-2, -1))
    c_tot = c_u + c_l
    c_row_sum = mx.sum(c_tot, axis=-1, keepdims=True)
    grad_dist = (c_row_sum * coords - mx.matmul(c_tot, coords)) * atom_mask[:, None, :, None]
    return e_dist, grad_dist


def dg_4d_energy_and_grad(
    coords_4d: mx.array,
    batch: BucketBatch,
    w_chiral: float = 1.0,
    w_4d: float = 0.1,
    use_basin_mask: bool = False,
) -> tuple[mx.array, mx.array]:
    """Combined 4D Distance-Geometry + Chiral + 4D-collapse energy and exact gradient."""
    upper_mask = batch.dg_upper_basin_mask if use_basin_mask else batch.dg_mask

    if _use_metal_kernels():
        m, k, n, _ = coords_4d.shape
        si = mx.array([m, k, n], dtype=mx.uint32)
        w_arr = mx.array([float(w_4d)], dtype=mx.float32)
        tot_a = m * k * n
        tg = min(64, tot_a)
        grid = (((tot_a + tg - 1) // tg) * tg, 1, 1)
        e_atom, g_pair = _DG_4D_PAIRWISE_KERNEL(
            inputs=[coords_4d, si, w_arr, batch.atom_mask, batch.bounds_lower, batch.bounds_upper, batch.dg_mask, upper_mask],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[(m, k, n), (m, k, n, 4)],
            output_dtypes=[mx.float32, mx.float32],
        )
        e_tot = mx.sum(e_atom, axis=-1)
        g_tot = g_pair
        if batch.has_chiral and w_chiral > 0.0:
            e_ch, g_ch = _chiral_energy_and_grad_metal(coords_4d, batch, w_chiral)
            e_tot = e_tot + e_ch
            g_tot = g_tot + g_ch * batch.atom_mask[:, None, :, None]
        return e_tot, g_tot

    e_dist, g_dist = _dg_dist_energy_and_grad(
        coords_4d,
        batch.bounds_lower,
        batch.bounds_upper,
        batch.dg_mask,
        upper_mask,
        batch.atom_mask,
    )
    w_coord = coords_4d[..., 3]
    e_4d = 0.5 * w_4d * mx.sum((w_coord * w_coord) * batch.atom_mask[:, None, :], axis=-1)
    g_4d_w = w_4d * w_coord * batch.atom_mask[:, None, :]

    if batch.has_chiral and w_chiral > 0.0:
        c3 = coords_4d[..., :3]
        ones = mx.ones(c3.shape[:2], dtype=mx.float32)
        (e_ch,), (g_ch3,) = mx.vjp(lambda x: _chiral_energy(x, batch, include_subvol=True), [c3], [ones])
        g_xyz = g_dist[..., :3] + w_chiral * g_ch3 * batch.atom_mask[:, None, :, None]
        g_w = g_dist[..., 3:4] + g_4d_w[..., None]
        return e_dist + w_chiral * e_ch + e_4d, mx.concatenate([g_xyz, g_w], axis=-1)

    g_xyz = g_dist[..., :3]
    g_w = g_dist[..., 3:4] + g_4d_w[..., None]
    return e_dist + e_4d, mx.concatenate([g_xyz, g_w], axis=-1)


# ---------------------------------------------------------------------------
# Stage 3: 3D ETKDG Experimental-Torsion + Planarity + Distance Potential
# ---------------------------------------------------------------------------


def _etk_bonded_energy(
    coords_3d: mx.array,
    batch: BucketBatch,
    w_chiral: float = 0.5,
) -> mx.array:
    """Pure-MLX 3D ETKDGv3 bonded terms."""
    e = mx.zeros(coords_3d.shape[:2], dtype=mx.float32)

    if batch.has_etk_tors:
        mask = batch.etk_tors_mask[:, None, :]
        ri = gather_atoms(coords_3d, batch.etk_tors_idx[:, :, 0])
        rj = gather_atoms(coords_3d, batch.etk_tors_idx[:, :, 1])
        rk = gather_atoms(coords_3d, batch.etk_tors_idx[:, :, 2])
        rl = gather_atoms(coords_3d, batch.etk_tors_idx[:, :, 3])
        c = _safe_dihedral_cos(ri, rj, rk, rl, mask)
        c2 = 2.0 * c * c - 1.0
        c3 = 4.0 * c * c * c - 3.0 * c
        c4 = 2.0 * c2 * c2 - 1.0
        c5 = 2.0 * c * c4 - c3
        c6 = 2.0 * c3 * c3 - 1.0
        cheb = mx.stack([c, c2, c3, c4, c5, c6], axis=-1)
        v = batch.etk_tors_V[:, None, :, :]
        s = batch.etk_tors_signs[:, None, :, :]
        e_tors = mx.sum(v * (1.0 + s * cheb), axis=-1)
        e = e + mx.sum(mx.where(mask > 0.5, e_tors, 0.0), axis=-1)

    if batch.has_etk_imp:
        mask = batch.etk_imp_mask[:, None, :]
        ri = gather_atoms(coords_3d, batch.etk_imp_idx[:, :, 0])
        rj = gather_atoms(coords_3d, batch.etk_imp_idx[:, :, 1])
        rk = gather_atoms(coords_3d, batch.etk_imp_idx[:, :, 2])
        rl = gather_atoms(coords_3d, batch.etk_imp_idx[:, :, 3])
        n = _cross3(ri - rj, rk - rj)
        v_jl = rl - rj
        n2 = mx.where(mask > 0.5, mx.sum(n * n, axis=-1) + 1e-8, 1.0)
        v2 = mx.where(mask > 0.5, mx.sum(v_jl * v_jl, axis=-1) + 1e-8, 1.0)
        nv = mx.sum(n * v_jl, axis=-1)
        e_imp = batch.etk_imp_k[:, None, :] * (nv * nv) / (n2 * v2)
        e = e + mx.sum(mx.where(mask > 0.5, e_imp, 0.0), axis=-1)

    if batch.has_etk_dist:
        mask = batch.etk_dist_mask[:, None, :]
        ri = gather_atoms(coords_3d, batch.etk_dist_idx[:, :, 0])
        rj = gather_atoms(coords_3d, batch.etk_dist_idx[:, :, 1])
        d = _safe_dist(ri - rj, mask)
        lo_v = mx.maximum(0.0, batch.etk_dist_lo[:, None, :] - d)
        hi_v = mx.maximum(0.0, d - batch.etk_dist_hi[:, None, :])
        e_d = 0.5 * batch.etk_dist_k[:, None, :] * (lo_v * lo_v + hi_v * hi_v)
        e = e + mx.sum(mx.where(mask > 0.5, e_d, 0.0), axis=-1)

    if batch.has_ez:
        mask = batch.ez_mask[:, None, :]
        ri = gather_atoms(coords_3d, batch.ez_idx[:, :, 0])
        rj = gather_atoms(coords_3d, batch.ez_idx[:, :, 1])
        rk = gather_atoms(coords_3d, batch.ez_idx[:, :, 2])
        rl = gather_atoms(coords_3d, batch.ez_idx[:, :, 3])
        c = _safe_dihedral_cos(ri, rj, rk, rl, mask)
        diff = batch.ez_target_cos[:, None, :] - c
        e_ez = 15.0 * diff * diff
        e = e + mx.sum(mx.where(mask > 0.5, e_ez, 0.0), axis=-1)

    if batch.has_chiral and w_chiral > 0.0:
        e = e + w_chiral * _chiral_energy(coords_3d, batch, include_subvol=True)

    return e


def _etk_lower_bound_energy_and_grad(coords_3d: mx.array, batch: BucketBatch, weight: float = 5.0) -> tuple[mx.array, mx.array]:
    r2 = mx.sum(coords_3d * coords_3d, axis=-1, keepdims=True)
    d2 = mx.maximum(r2 + mx.swapaxes(r2, -2, -1) - 2.0 * mx.matmul(coords_3d, mx.swapaxes(coords_3d, -2, -1)), 0.0)
    bl = batch.bounds_lower[:, None, :, :]
    l2 = bl * bl
    m_all = batch.dg_mask[:, None, :, :] > 0.5
    lo_active = m_all & (d2 < l2) & (l2 > 1e-6)
    denom = mx.maximum(l2 + d2, 1e-6)
    diff_l = l2 - d2
    val_l = diff_l / denom
    e_lo = 0.5 * weight * mx.sum(mx.where(lo_active, val_l * val_l, 0.0), axis=(-2, -1))
    c_l = mx.where(lo_active, -8.0 * weight * l2 * diff_l / (denom * denom * denom), 0.0)
    c_row_sum = mx.sum(c_l, axis=-1, keepdims=True)
    g_lo = (c_row_sum * coords_3d - mx.matmul(c_l, coords_3d)) * batch.atom_mask[:, None, :, None]
    return e_lo, g_lo


def etk_3d_energy_and_grad(
    coords_3d: mx.array,
    batch: BucketBatch,
    w_chiral: float = 0.5,
) -> tuple[mx.array, mx.array]:
    """Combined 3D ETKDGv3 energy and exact gradient using fused Metal kernels on GPU."""
    if _use_metal_kernels():
        m, k, n, _ = coords_3d.shape
        si_b = mx.array(
            [
                m, k, n,
                batch.etk_tors_idx.shape[1],
                batch.etk_imp_idx.shape[1],
                batch.etk_dist_idx.shape[1],
                batch.ez_idx.shape[1],
            ],
            dtype=mx.uint32,
        )
        tot_c = m * k
        tg_c = min(64, tot_c)
        grid_c = (((tot_c + tg_c - 1) // tg_c) * tg_c, 1, 1)
        e_b, g_b = _ETK_3D_BONDED_KERNEL(
            inputs=[
                coords_3d, si_b,
                batch.etk_tors_idx, batch.etk_tors_V, batch.etk_tors_signs, batch.etk_tors_mask,
                batch.etk_imp_idx, batch.etk_imp_k, batch.etk_imp_mask,
                batch.etk_dist_idx, batch.etk_dist_lo, batch.etk_dist_hi, batch.etk_dist_k, batch.etk_dist_mask,
                batch.ez_idx, batch.ez_target_cos, batch.ez_mask,
            ],
            grid=grid_c,
            threadgroup=(tg_c, 1, 1),
            output_shapes=[(m, k), (m, k, n, 3)],
            output_dtypes=[mx.float32, mx.float32],
        )

        si_l = mx.array([m, k, n], dtype=mx.uint32)
        w_lo = mx.array([5.0], dtype=mx.float32)
        tot_a = m * k * n
        tg_a = min(64, tot_a)
        grid_a = (((tot_a + tg_a - 1) // tg_a) * tg_a, 1, 1)
        e_atom, g_lo = _ETK_LOWER_3D_KERNEL(
            inputs=[coords_3d, si_l, w_lo, batch.atom_mask, batch.bounds_lower, batch.dg_mask],
            grid=grid_a,
            threadgroup=(tg_a, 1, 1),
            output_shapes=[(m, k, n), (m, k, n, 3)],
            output_dtypes=[mx.float32, mx.float32],
        )

        e_tot = e_b + mx.sum(e_atom, axis=-1)
        g_tot = g_b + g_lo
        if batch.has_chiral and w_chiral > 0.0:
            e_ch, g_ch = _chiral_energy_and_grad_metal(coords_3d, batch, w_chiral)
            e_tot = e_tot + e_ch
            g_tot = g_tot + g_ch
        return e_tot, g_tot * batch.atom_mask[:, None, :, None]

    ones = mx.ones(coords_3d.shape[:2], dtype=mx.float32)
    (e_b,), (g_b,) = mx.vjp(lambda x: _etk_bonded_energy(x, batch, w_chiral=w_chiral), [coords_3d], [ones])
    g_b = g_b * batch.atom_mask[:, None, :, None]
    e_lo, g_lo = _etk_lower_bound_energy_and_grad(coords_3d, batch, weight=5.0)
    return e_b + e_lo, g_b + g_lo


# ---------------------------------------------------------------------------
# End-to-End GPU Embedding Pipeline (Init -> Stage 1 -> Stage 2 -> Stage 3)
# ---------------------------------------------------------------------------


def embed_dg_gpu(
    sys_or_batch: BucketBatch | MolSystem,
    num_confs: int,
    init_method: str = "metric",
    use_exp_torsions: bool = True,
    dg_max_iter: int = 300,
    etk_max_iter: int = 60,
    optimizer: str = "fire",
    key: Optional[mx.array] = None,
) -> mx.array:
    """
    Generate 3D conformer coordinates on Apple Silicon GPU via:
    1. GPU 4D initialization (block-4 power iteration metric embedding or 4D random box)
    2. Stage 1: 4D distance-geometry + chiral minimization
    3. Stage 2: 4D -> 3D collapse + coordinate projection
    4. Stage 3: 3D ETKDGv3 experimental-torsion, planarity, and E/Z stereo refinement

    :param sys_or_batch: BucketBatch | MolSystem
        Prepared single molecule or multi-molecule bucket.
    :param num_confs: int
        Number of conformers ``K`` per molecule.
    :param init_method: str
        ``"metric"`` or ``"random_coords"``.
    :param use_exp_torsions: bool
        Whether to run Stage 3 ETKDGv3 refinement.
    :param dg_max_iter: int
        Total budget for Stages 1 + 2 (split ~60% Stage 1 / 40% Stage 2).
    :param etk_max_iter: int
        Maximum iterations for Stage 3 ETKDG refinement.
    :param optimizer: str
        Stage 3 optimizer: ``"fire"``, ``"lbfgs"``, or ``"hybrid"``.
    :param key: Optional[mx.array]
        MLX PRNG key.
    :return: mx.array
        3D coordinates of shape ``(K, N, 3)`` if passed a ``MolSystem``, or
        ``(M, K, N_pad, 3)`` if passed a ``BucketBatch``.
    """
    is_single_sys = isinstance(sys_or_batch, MolSystem)
    batch = _as_bucket(sys_or_batch)

    coords_4d = init_coords_4d(batch, num_confs=num_confs, init_method=init_method, key=key)

    if dg_max_iter <= 0:
        s1_iters = 0
        s2_iters = 0
    else:
        s1_iters = int(round(dg_max_iter * 0.60))
        s2_iters = dg_max_iter - s1_iters

    # Stage 1: 4D untangling (strong chirality, light 4D penalty)
    if s1_iters > 0:
        coords_4d, _ = fire_minimize(
            coords_4d,
            lambda x: dg_4d_energy_and_grad(x, batch, w_chiral=1.0, w_4d=0.1, use_basin_mask=False),
            atom_mask=batch.atom_mask,
            num_atoms=batch.num_atoms,
            max_iter=s1_iters,
            grad_tol=5e-3,
            dt_init=0.06,
            dt_max=0.25,
            max_step=0.25,
            eval_every=25,
        )

    # Stage 2: 4D -> 3D collapse
    if s2_iters > 0:
        coords_4d, _ = fire_minimize(
            coords_4d,
            lambda x: dg_4d_energy_and_grad(x, batch, w_chiral=0.5, w_4d=1.0, use_basin_mask=False),
            atom_mask=batch.atom_mask,
            num_atoms=batch.num_atoms,
            max_iter=s2_iters,
            grad_tol=5e-3,
            dt_init=0.05,
            dt_max=0.20,
            max_step=0.20,
            eval_every=25,
        )

    # Project 4D -> 3D
    coords_3d = coords_4d[..., :3] * batch.atom_mask[:, None, :, None]

    # Stage 3: 3D ETKDGv3 refinement (torsions + planarity + rigid distances + E/Z + chiral)
    if use_exp_torsions and etk_max_iter > 0 and (
        batch.has_etk_tors or batch.has_etk_imp or batch.has_etk_dist or batch.has_ez
    ):
        etk_fn = lambda x: etk_3d_energy_and_grad(x, batch, w_chiral=0.5)
        if optimizer == "fire":
            coords_3d, _ = fire_minimize(
                coords_3d,
                etk_fn,
                atom_mask=batch.atom_mask,
                num_atoms=batch.num_atoms,
                max_iter=etk_max_iter,
                grad_tol=2e-2,
                dt_init=0.03,
                dt_max=0.12,
                max_step=0.15,
                eval_every=20,
            )
        else:
            coords_3d, _ = lbfgs_minimize(
                coords_3d,
                etk_fn,
                atom_mask=batch.atom_mask,
                num_atoms=batch.num_atoms,
                max_iter=etk_max_iter,
                history_size=7,
                grad_tol=2e-2,
                max_step=0.25,
                eval_every=20,
            )

    mx.eval(coords_3d)
    return coords_3d[0] if is_single_sys else coords_3d


def check_chiral_gpu(coords_3d: mx.array, batch: BucketBatch) -> mx.array:
    """
    Fast GPU check verifying signed tetrahedral volume AND center-in-tetrahedron
    for every chiral center. Returns bool mask of shape ``(M, K)`` (True = passed).
    """
    m, k = coords_3d.shape[:2]
    if not batch.has_chiral:
        return mx.ones((m, k), dtype=mx.bool_)

    mask = batch.chiral_mask[:, None, :] > 0.5
    r0 = gather_atoms(coords_3d, batch.chiral_idx[:, :, 0])
    r1 = gather_atoms(coords_3d, batch.chiral_idx[:, :, 1])
    r2 = gather_atoms(coords_3d, batch.chiral_idx[:, :, 2])
    r3 = gather_atoms(coords_3d, batch.chiral_idx[:, :, 3])

    vol = _signed_tet_volume(r0, r1, r2, r3)
    sign = batch.chiral_sign[:, None, :]
    vol_ok = (sign * vol) > 0.2

    rc = gather_atoms(coords_3d, batch.chiral_center)
    is_4 = batch.chiral_is_4coord[:, None, :] > 0.5
    v0 = _signed_tet_volume(rc, r1, r2, r3)
    v1 = _signed_tet_volume(r0, rc, r2, r3)
    v2 = _signed_tet_volume(r0, r1, rc, r3)
    v3 = _signed_tet_volume(r0, r1, r2, rc)
    sub_ok = (~is_4) | (
        ((sign * v0) > 0.0) & ((sign * v1) > 0.0) & ((sign * v2) > 0.0) & ((sign * v3) > 0.0)
    )

    ok_per_center = (~mask) | (vol_ok & sub_ok)
    return mx.all(ok_per_center, axis=-1)

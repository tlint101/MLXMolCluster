"""Vectorized Apple Silicon GPU MMFF94 (7 terms) and UFF (5 terms) force fields in MLX.

Uses fused Metal Shading Language kernels (via ``mx.fast.metal_kernel``) on Apple Silicon
GPUs for zero-atomic, zero-intermediate-allocation energy+gradient evaluation, with pure-MLX
reference evaluators for per-term inspection and CPU fallback.
"""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx

from .prep import GPUFFBatch, MolSystem, collate_bucket

_MDYNE_A_TO_KCAL = 143.9325
_DEG2RAD = math.pi / 180.0
_RAD2DEG = 180.0 / math.pi

_MMFF_BOND_PREF = 0.5 * _MDYNE_A_TO_KCAL
_MMFF_BOND_CS = -2.0
_MMFF_BOND_CS2_7_12 = (7.0 / 12.0) * 4.0
_MMFF_BOND_DCS_15 = 1.5 * _MMFF_BOND_CS
_MMFF_BOND_DCS2_7_6 = (7.0 / 6.0) * 4.0

_MMFF_ANGLE_PREF = 0.5 * _MDYNE_A_TO_KCAL * (_DEG2RAD ** 2)
_MMFF_ANGLE_CB = -0.4 * _DEG2RAD
_MMFF_SB_PREF = _MDYNE_A_TO_KCAL * _DEG2RAD
_MMFF_OOP_PREF = 0.5 * _MDYNE_A_TO_KCAL * (_DEG2RAD ** 2)


# ---------------------------------------------------------------------------
# Fused Apple Silicon Metal Kernels (Zero Global Atomics, Zero N*N DRAM Tensors)
# ---------------------------------------------------------------------------

_MMFF_BONDED_KERNEL_SRC = r"""
uint tid = thread_position_in_grid.x;
uint M = shape_info[0];
uint K = shape_info[1];
uint N = shape_info[2];
uint n_ang = shape_info[3];
uint n_oop = shape_info[4];
uint n_tor = shape_info[5];
if (tid >= M * K) return;

uint m = tid / K;
uint coord_base = tid * N * 3;
for (uint i = 0; i < N * 3; ++i) {
    out_grad[coord_base + i] = 0.0f;
}

const float MDYNE = 143.9325f;
const float RAD2DEG = 57.29577951308232f;
const float DEG2RAD = 0.017453292519943295f;
const float ANG_PREF = 0.5f * MDYNE * DEG2RAD * DEG2RAD;
const float ANG_CB = -0.4f * DEG2RAD;
const float SB_PREF = MDYNE * DEG2RAD;
const float OOP_PREF = 0.5f * MDYNE * DEG2RAD * DEG2RAD;

float e_tot = 0.0f;

// 1. Fused Angle Bend + Stretch-Bend
uint ang_base = m * n_ang;
for (uint t = 0; t < n_ang; ++t) {
    uint p = ang_base + t;
    if (angle_mask[p] < 0.5f) continue;
    uint ai = (uint)angle_idx[p * 3 + 0];
    uint aj = (uint)angle_idx[p * 3 + 1];
    uint ak = (uint)angle_idx[p * 3 + 2];
    float3 ri = float3(coords[coord_base + ai * 3], coords[coord_base + ai * 3 + 1], coords[coord_base + ai * 3 + 2]);
    float3 rj = float3(coords[coord_base + aj * 3], coords[coord_base + aj * 3 + 1], coords[coord_base + aj * 3 + 2]);
    float3 rk = float3(coords[coord_base + ak * 3], coords[coord_base + ak * 3 + 1], coords[coord_base + ak * 3 + 2]);
    float3 v1 = ri - rj;
    float3 v2 = rk - rj;
    float r1 = sqrt(dot(v1, v1) + 1e-12f);
    float r2 = sqrt(dot(v2, v2) + 1e-12f);
    float inv_r1 = 1.0f / r1;
    float inv_r2 = 1.0f / r2;
    float3 u1 = v1 * inv_r1;
    float3 u2 = v2 * inv_r2;
    float cos_t = clamp(dot(u1, u2), -1.0f, 1.0f);
    float ka = angle_ka[p];

    float3 gi = float3(0.0f), gk = float3(0.0f);
    if (angle_is_linear[p] > 0.5f) {
        e_tot += MDYNE * ka * (1.0f + cos_t);
        float dE_dc = MDYNE * ka;
        gi = dE_dc * (u2 - cos_t * u1) * inv_r1;
        gk = dE_dc * (u1 - cos_t * u2) * inv_r2;
    } else {
        float3 cr = cross(v1, v2);
        float cr_norm = sqrt(dot(cr, cr) + 1e-14f);
        float theta_rad = atan2(cr_norm, dot(v1, v2));
        float dt = theta_rad * RAD2DEG - angle_theta0[p];
        e_tot += ANG_PREF * ka * dt * dt * (1.0f + ANG_CB * dt);
        float dE_dth_deg = ANG_PREF * ka * dt * (2.0f + 3.0f * ANG_CB * dt);

        float k1 = angle_kba_ijk[p];
        float k2 = angle_kba_kji[p];
        float dr1 = r1 - angle_r0_ij[p];
        float dr2 = r2 - angle_r0_kj[p];
        float sb_lin = k1 * dr1 + k2 * dr2;
        e_tot += SB_PREF * sb_lin * dt;
        dE_dth_deg += SB_PREF * sb_lin;

        float dE_dth_rad = dE_dth_deg * RAD2DEG;
        float sin_t = max(sqrt(max(1.0f - cos_t * cos_t, 0.0f)), 1e-6f);
        float fac = dE_dth_rad / sin_t;
        gi = fac * (cos_t * u1 - u2) * inv_r1 + (SB_PREF * k1 * dt) * u1;
        gk = fac * (cos_t * u2 - u1) * inv_r2 + (SB_PREF * k2 * dt) * u2;
    }
    float3 gj = -(gi + gk);
    out_grad[coord_base + ai * 3] += gi.x; out_grad[coord_base + ai * 3 + 1] += gi.y; out_grad[coord_base + ai * 3 + 2] += gi.z;
    out_grad[coord_base + aj * 3] += gj.x; out_grad[coord_base + aj * 3 + 1] += gj.y; out_grad[coord_base + aj * 3 + 2] += gj.z;
    out_grad[coord_base + ak * 3] += gk.x; out_grad[coord_base + ak * 3 + 1] += gk.y; out_grad[coord_base + ak * 3 + 2] += gk.z;
}

// 2. Out-of-Plane Bend
uint oop_base = m * n_oop;
for (uint t = 0; t < n_oop; ++t) {
    uint p = oop_base + t;
    if (oop_mask[p] < 0.5f) continue;
    uint ai = (uint)oop_idx[p * 4 + 0];
    uint aj = (uint)oop_idx[p * 4 + 1];
    uint ak = (uint)oop_idx[p * 4 + 2];
    uint al = (uint)oop_idx[p * 4 + 3];
    float3 ri = float3(coords[coord_base + ai * 3], coords[coord_base + ai * 3 + 1], coords[coord_base + ai * 3 + 2]);
    float3 rj = float3(coords[coord_base + aj * 3], coords[coord_base + aj * 3 + 1], coords[coord_base + aj * 3 + 2]);
    float3 rk = float3(coords[coord_base + ak * 3], coords[coord_base + ak * 3 + 1], coords[coord_base + ak * 3 + 2]);
    float3 rl = float3(coords[coord_base + al * 3], coords[coord_base + al * 3 + 1], coords[coord_base + al * 3 + 2]);
    float3 vji = ri - rj;
    float3 vjk = rk - rj;
    float3 vjl = rl - rj;
    float3 nv = cross(vji, vjk);
    float n_norm = sqrt(dot(nv, nv) + 1e-14f);
    float l_norm = sqrt(dot(vjl, vjl) + 1e-14f);
    float inv_n = 1.0f / n_norm;
    float inv_l = 1.0f / l_norm;
    float sin_chi = clamp(dot(nv, vjl) * inv_n * inv_l, -0.999999f, 0.999999f);
    float cos_chi = sqrt(max(1.0f - sin_chi * sin_chi, 1e-12f));
    float chi_deg = asin(sin_chi) * RAD2DEG;
    float koop = oop_koop[p];
    e_tot += OOP_PREF * koop * chi_deg * chi_deg;

    float dE_dsin = (2.0f * OOP_PREF * koop * chi_deg * RAD2DEG) / cos_chi;
    float3 g_n = dE_dsin * (vjl * (inv_n * inv_l) - nv * (sin_chi * inv_n * inv_n));
    float3 gl = dE_dsin * (nv * (inv_n * inv_l) - vjl * (sin_chi * inv_l * inv_l));
    float3 gi = cross(vjk, g_n);
    float3 gk = cross(g_n, vji);
    float3 gj = -(gi + gk + gl);
    out_grad[coord_base + ai * 3] += gi.x; out_grad[coord_base + ai * 3 + 1] += gi.y; out_grad[coord_base + ai * 3 + 2] += gi.z;
    out_grad[coord_base + aj * 3] += gj.x; out_grad[coord_base + aj * 3 + 1] += gj.y; out_grad[coord_base + aj * 3 + 2] += gj.z;
    out_grad[coord_base + ak * 3] += gk.x; out_grad[coord_base + ak * 3 + 1] += gk.y; out_grad[coord_base + ak * 3 + 2] += gk.z;
    out_grad[coord_base + al * 3] += gl.x; out_grad[coord_base + al * 3 + 1] += gl.y; out_grad[coord_base + al * 3 + 2] += gl.z;
}

// 3. 3-Term Chebyshev Torsion
uint tor_base = m * n_tor;
for (uint t = 0; t < n_tor; ++t) {
    uint p = tor_base + t;
    if (tors_mask[p] < 0.5f) continue;
    uint ai = (uint)tors_idx[p * 4 + 0];
    uint aj = (uint)tors_idx[p * 4 + 1];
    uint ak = (uint)tors_idx[p * 4 + 2];
    uint al = (uint)tors_idx[p * 4 + 3];
    float3 ri = float3(coords[coord_base + ai * 3], coords[coord_base + ai * 3 + 1], coords[coord_base + ai * 3 + 2]);
    float3 rj = float3(coords[coord_base + aj * 3], coords[coord_base + aj * 3 + 1], coords[coord_base + aj * 3 + 2]);
    float3 rk = float3(coords[coord_base + ak * 3], coords[coord_base + ak * 3 + 1], coords[coord_base + ak * 3 + 2]);
    float3 rl = float3(coords[coord_base + al * 3], coords[coord_base + al * 3 + 1], coords[coord_base + al * 3 + 2]);
    float3 b1 = ri - rj;
    float3 b2 = rk - rj;
    float3 b3 = rj - rk;
    float3 b4 = rl - rk;
    float3 n1 = cross(b1, b2);
    float3 n2 = cross(b3, b4);
    float inv_n1 = 1.0f / sqrt(dot(n1, n1) + 1e-12f);
    float inv_n2 = 1.0f / sqrt(dot(n2, n2) + 1e-12f);
    float c = dot(n1, n2) * inv_n1 * inv_n2;
    float c2 = 2.0f * c * c - 1.0f;
    float c3 = 4.0f * c * c * c - 3.0f * c;
    float v1 = tors_v1[p];
    float v2 = tors_v2[p];
    float v3 = tors_v3[p];
    e_tot += 0.5f * (v1 * (1.0f + c) + v2 * (1.0f - c2) + v3 * (1.0f + c3));

    float dE_dc = 0.5f * (v1 - 4.0f * v2 * c + v3 * (12.0f * c * c - 3.0f));
    float3 g_n1 = dE_dc * (n2 * (inv_n1 * inv_n2) - n1 * (c * inv_n1 * inv_n1));
    float3 g_n2 = dE_dc * (n1 * (inv_n1 * inv_n2) - n2 * (c * inv_n2 * inv_n2));
    float3 g_b1 = cross(b2, g_n1);
    float3 g_b2 = cross(g_n1, b1);
    float3 g_b3 = cross(b4, g_n2);
    float3 g_b4 = cross(g_n2, b3);
    float3 gi = g_b1;
    float3 gj = -g_b1 - g_b2 + g_b3;
    float3 gk = g_b2 - g_b3 - g_b4;
    float3 gl = g_b4;
    out_grad[coord_base + ai * 3] += gi.x; out_grad[coord_base + ai * 3 + 1] += gi.y; out_grad[coord_base + ai * 3 + 2] += gi.z;
    out_grad[coord_base + aj * 3] += gj.x; out_grad[coord_base + aj * 3 + 1] += gj.y; out_grad[coord_base + aj * 3 + 2] += gj.z;
    out_grad[coord_base + ak * 3] += gk.x; out_grad[coord_base + ak * 3 + 1] += gk.y; out_grad[coord_base + ak * 3 + 2] += gk.z;
    out_grad[coord_base + al * 3] += gl.x; out_grad[coord_base + al * 3 + 1] += gl.y; out_grad[coord_base + al * 3 + 2] += gl.z;
}

out_energy[tid] = e_tot;
"""

_MMFF_PAIRWISE_KERNEL_SRC = r"""
uint gid = thread_position_in_grid.x;
uint M = shape_info[0];
uint K = shape_info[1];
uint N = shape_info[2];
uint diel_model = shape_info[3];
if (gid >= M * K * N) return;

uint conf = gid / N;
uint i = gid % N;
uint m = conf / K;
uint atom_idx_m = m * N + i;
uint gbase = gid * 3;

if (atom_mask[atom_idx_m] < 0.5f) {
    out_grad[gbase] = 0.0f;
    out_grad[gbase + 1] = 0.0f;
    out_grad[gbase + 2] = 0.0f;
    out_e_atom[gid] = 0.0f;
    return;
}

const float MDYNE = 143.9325f;
const float BOND_PREF = 0.5f * MDYNE;
const float CS = -2.0f;
const float CS2_7_12 = (7.0f / 12.0f) * 4.0f;
const float DCS_15 = 1.5f * CS;
const float DCS2_7_6 = (7.0f / 6.0f) * 4.0f;

uint cbase = conf * N * 3;
float3 ri = float3(coords[cbase + i * 3], coords[cbase + i * 3 + 1], coords[cbase + i * 3 + 2]);
uint row_base = m * N * N + i * N;

float e_acc = 0.0f;
float3 g_acc = float3(0.0f);

for (uint j = 0; j < N; ++j) {
    if (j == i) continue;
    uint pij = row_base + j;
    float bm = bond_mask_mat[pij];
    float nm = nb_mask[pij];
    if (bm < 0.5f && nm < 0.5f) continue;

    float3 rj = float3(coords[cbase + j * 3], coords[cbase + j * 3 + 1], coords[cbase + j * 3 + 2]);
    float3 d = ri - rj;
    float r = sqrt(dot(d, d) + 1e-12f);
    float inv_r = 1.0f / r;
    float c_ij = 0.0f;

    if (bm > 0.5f) {
        float kb = bond_kb_mat[pij];
        float dr = r - bond_r0_mat[pij];
        float dr2 = dr * dr;
        e_acc += 0.5f * BOND_PREF * kb * dr2 * (1.0f + CS * dr + CS2_7_12 * dr2);
        c_ij += (MDYNE * kb * dr * (1.0f + DCS_15 * dr + DCS2_7_6 * dr2)) * inv_r;
    }
    if (nm > 0.5f) {
        float rstar = vdw_rstar[pij];
        float eps = vdw_eps[pij];
        if (eps > 0.0f) {
            float rho = r / rstar;
            float denom_a = rho + 0.07f;
            float a = 1.07f / denom_a;
            float a2 = a * a;
            float a4 = a2 * a2;
            float a7 = a4 * a2 * a;
            float rho2 = rho * rho;
            float rho4 = rho2 * rho2;
            float rho6 = rho4 * rho2;
            float rho7 = rho6 * rho;
            float denom_b = rho7 + 0.12f;
            float b = 1.12f / denom_b;
            float bm2 = b - 2.0f;
            e_acc += 0.5f * eps * a7 * bm2;
            float de_drho = -7.0f * eps * a7 * (bm2 / denom_a + (b * rho6) / denom_b);
            c_ij += de_drho * (inv_r / rstar);
        }
        float qq = ele_qq_scaled[pij];
        if (qq != 0.0f) {
            float r_buf = r + 0.05f;
            float inv_rb = 1.0f / r_buf;
            if (diel_model == 2) {
                float inv_rb2 = inv_rb * inv_rb;
                e_acc += 0.5f * qq * inv_rb2;
                c_ij += -2.0f * qq * inv_r * inv_rb2 * inv_rb;
            } else {
                e_acc += 0.5f * qq * inv_rb;
                c_ij += -qq * inv_r * inv_rb * inv_rb;
            }
        }
    }
    g_acc += c_ij * d;
}

out_grad[gbase] = g_acc.x;
out_grad[gbase + 1] = g_acc.y;
out_grad[gbase + 2] = g_acc.z;
out_e_atom[gid] = e_acc;
"""

_UFF_BONDED_KERNEL_SRC = r"""
uint tid = thread_position_in_grid.x;
uint M = shape_info[0];
uint K = shape_info[1];
uint N = shape_info[2];
uint n_ang = shape_info[3];
uint n_tor = shape_info[4];
uint n_inv = shape_info[5];
if (tid >= M * K) return;

uint m = tid / K;
uint coord_base = tid * N * 3;
for (uint i = 0; i < N * 3; ++i) {
    out_grad[coord_base + i] = 0.0f;
}

float e_tot = 0.0f;

// 1. UFF Angle Bend (Fourier order 0, 1, 3, 4)
uint ang_base = m * n_ang;
for (uint t = 0; t < n_ang; ++t) {
    uint p = ang_base + t;
    if (angle_mask[p] < 0.5f) continue;
    uint ai = (uint)angle_idx[p * 3 + 0];
    uint aj = (uint)angle_idx[p * 3 + 1];
    uint ak = (uint)angle_idx[p * 3 + 2];
    float3 ri = float3(coords[coord_base + ai * 3], coords[coord_base + ai * 3 + 1], coords[coord_base + ai * 3 + 2]);
    float3 rj = float3(coords[coord_base + aj * 3], coords[coord_base + aj * 3 + 1], coords[coord_base + aj * 3 + 2]);
    float3 rk = float3(coords[coord_base + ak * 3], coords[coord_base + ak * 3 + 1], coords[coord_base + ak * 3 + 2]);
    float3 v1 = ri - rj;
    float3 v2 = rk - rj;
    float inv_r1 = 1.0f / sqrt(dot(v1, v1) + 1e-12f);
    float inv_r2 = 1.0f / sqrt(dot(v2, v2) + 1e-12f);
    float3 u1 = v1 * inv_r1;
    float3 u2 = v2 * inv_r2;
    float c = dot(u1, u2);
    float ka = angle_ka[p];
    int ord = angle_order[p];
    float dE_dc = 0.0f;

    if (ord == 1) {
        e_tot += ka * (1.0f + c);
        dE_dc = ka;
    } else if (ord == 3) {
        float c3 = 4.0f * c * c * c - 3.0f * c;
        e_tot += (ka / 9.0f) * (1.0f - c3);
        dE_dc = -(ka / 9.0f) * (12.0f * c * c - 3.0f);
    } else if (ord == 4) {
        float c2s = c * c;
        float c4 = 8.0f * c2s * c2s - 8.0f * c2s + 1.0f;
        e_tot += (ka / 16.0f) * (1.0f - c4);
        dE_dc = -(ka / 16.0f) * (32.0f * c * c2s - 16.0f * c);
    } else {
        float c2 = 2.0f * c * c - 1.0f;
        float c0_p = angle_c0[p];
        float c1_p = angle_c1[p];
        float c2_p = angle_c2[p];
        e_tot += ka * (c0_p + c1_p * c + c2_p * c2);
        dE_dc = ka * (c1_p + 4.0f * c2_p * c);
    }
    float3 gi = dE_dc * (u2 - c * u1) * inv_r1;
    float3 gk = dE_dc * (u1 - c * u2) * inv_r2;
    float3 gj = -(gi + gk);
    out_grad[coord_base + ai * 3] += gi.x; out_grad[coord_base + ai * 3 + 1] += gi.y; out_grad[coord_base + ai * 3 + 2] += gi.z;
    out_grad[coord_base + aj * 3] += gj.x; out_grad[coord_base + aj * 3 + 1] += gj.y; out_grad[coord_base + aj * 3 + 2] += gj.z;
    out_grad[coord_base + ak * 3] += gk.x; out_grad[coord_base + ak * 3 + 1] += gk.y; out_grad[coord_base + ak * 3 + 2] += gk.z;
}

// 2. UFF Torsion (order 2, 3, 6 via Chebyshev polynomials)
uint tor_base = m * n_tor;
for (uint t = 0; t < n_tor; ++t) {
    uint p = tor_base + t;
    if (tors_mask[p] < 0.5f) continue;
    uint ai = (uint)tors_idx[p * 4 + 0];
    uint aj = (uint)tors_idx[p * 4 + 1];
    uint ak = (uint)tors_idx[p * 4 + 2];
    uint al = (uint)tors_idx[p * 4 + 3];
    float3 ri = float3(coords[coord_base + ai * 3], coords[coord_base + ai * 3 + 1], coords[coord_base + ai * 3 + 2]);
    float3 rj = float3(coords[coord_base + aj * 3], coords[coord_base + aj * 3 + 1], coords[coord_base + aj * 3 + 2]);
    float3 rk = float3(coords[coord_base + ak * 3], coords[coord_base + ak * 3 + 1], coords[coord_base + ak * 3 + 2]);
    float3 rl = float3(coords[coord_base + al * 3], coords[coord_base + al * 3 + 1], coords[coord_base + al * 3 + 2]);
    float3 b1 = ri - rj;
    float3 b2 = rk - rj;
    float3 b3 = rj - rk;
    float3 b4 = rl - rk;
    float3 n1 = cross(b1, b2);
    float3 n2 = cross(b3, b4);
    float inv_n1 = 1.0f / sqrt(dot(n1, n1) + 1e-12f);
    float inv_n2 = 1.0f / sqrt(dot(n2, n2) + 1e-12f);
    float c = dot(n1, n2) * inv_n1 * inv_n2;
    float v = tors_v[p];
    float cos_np0 = tors_cos_np0[p];
    int ord = tors_order[p];
    float cn = 0.0f, dcn_dc = 0.0f;

    if (ord == 2) {
        cn = 2.0f * c * c - 1.0f;
        dcn_dc = 4.0f * c;
    } else if (ord == 3) {
        cn = 4.0f * c * c * c - 3.0f * c;
        dcn_dc = 12.0f * c * c - 3.0f;
    } else {
        float c2 = c * c;
        float c3 = 4.0f * c * c2 - 3.0f * c;
        cn = 2.0f * c3 * c3 - 1.0f;
        dcn_dc = 4.0f * c3 * (12.0f * c2 - 3.0f);
    }
    e_tot += 0.5f * v * (1.0f - cos_np0 * cn);
    float dE_dc = -0.5f * v * cos_np0 * dcn_dc;
    float3 g_n1 = dE_dc * (n2 * (inv_n1 * inv_n2) - n1 * (c * inv_n1 * inv_n1));
    float3 g_n2 = dE_dc * (n1 * (inv_n1 * inv_n2) - n2 * (c * inv_n2 * inv_n2));
    float3 g_b1 = cross(b2, g_n1);
    float3 g_b2 = cross(g_n1, b1);
    float3 g_b3 = cross(b4, g_n2);
    float3 g_b4 = cross(g_n2, b3);
    float3 gi = g_b1;
    float3 gj = -g_b1 - g_b2 + g_b3;
    float3 gk = g_b2 - g_b3 - g_b4;
    float3 gl = g_b4;
    out_grad[coord_base + ai * 3] += gi.x; out_grad[coord_base + ai * 3 + 1] += gi.y; out_grad[coord_base + ai * 3 + 2] += gi.z;
    out_grad[coord_base + aj * 3] += gj.x; out_grad[coord_base + aj * 3 + 1] += gj.y; out_grad[coord_base + aj * 3 + 2] += gj.z;
    out_grad[coord_base + ak * 3] += gk.x; out_grad[coord_base + ak * 3 + 1] += gk.y; out_grad[coord_base + ak * 3 + 2] += gk.z;
    out_grad[coord_base + al * 3] += gl.x; out_grad[coord_base + al * 3 + 1] += gl.y; out_grad[coord_base + al * 3 + 2] += gl.z;
}

// 3. UFF Inversion
uint inv_base = m * n_inv;
for (uint t = 0; t < n_inv; ++t) {
    uint p = inv_base + t;
    if (inv_mask[p] < 0.5f) continue;
    uint ai = (uint)inv_idx[p * 4 + 0];
    uint aj = (uint)inv_idx[p * 4 + 1];
    uint ak = (uint)inv_idx[p * 4 + 2];
    uint al = (uint)inv_idx[p * 4 + 3];
    float3 ri = float3(coords[coord_base + ai * 3], coords[coord_base + ai * 3 + 1], coords[coord_base + ai * 3 + 2]);
    float3 rj = float3(coords[coord_base + aj * 3], coords[coord_base + aj * 3 + 1], coords[coord_base + aj * 3 + 2]);
    float3 rk = float3(coords[coord_base + ak * 3], coords[coord_base + ak * 3 + 1], coords[coord_base + ak * 3 + 2]);
    float3 rl = float3(coords[coord_base + al * 3], coords[coord_base + al * 3 + 1], coords[coord_base + al * 3 + 2]);
    float3 vji = ri - rj;
    float3 vjk = rk - rj;
    float3 vjl = rl - rj;
    float3 nv = cross(vji, vjk);
    float inv_n = 1.0f / sqrt(dot(nv, nv) + 1e-14f);
    float inv_l = 1.0f / sqrt(dot(vjl, vjl) + 1e-14f);
    float cos_y = clamp(dot(nv, vjl) * inv_n * inv_l, -0.999999f, 0.999999f);
    float sin_y = sqrt(max(1.0f - cos_y * cos_y, 1e-12f));
    float cos_2w = 2.0f * sin_y * sin_y - 1.0f;
    float k_inv = inv_k[p];
    float ic0 = inv_c0[p];
    float ic1 = inv_c1[p];
    float ic2 = inv_c2[p];
    e_tot += k_inv * (ic0 + ic1 * sin_y + ic2 * cos_2w);

    // d(sin_y)/d(cos_y) = -cos_y / sin_y, d(cos_2w)/d(cos_y) = -4 * cos_y
    float dE_dcosy = k_inv * (ic1 * (-cos_y / sin_y) + ic2 * (-4.0f * cos_y));
    float3 g_n = dE_dcosy * (vjl * (inv_n * inv_l) - nv * (cos_y * inv_n * inv_n));
    float3 gl = dE_dcosy * (nv * (inv_n * inv_l) - vjl * (cos_y * inv_l * inv_l));
    float3 gi = cross(vjk, g_n);
    float3 gk = cross(g_n, vji);
    float3 gj = -(gi + gk + gl);
    out_grad[coord_base + ai * 3] += gi.x; out_grad[coord_base + ai * 3 + 1] += gi.y; out_grad[coord_base + ai * 3 + 2] += gi.z;
    out_grad[coord_base + aj * 3] += gj.x; out_grad[coord_base + aj * 3 + 1] += gj.y; out_grad[coord_base + aj * 3 + 2] += gj.z;
    out_grad[coord_base + ak * 3] += gk.x; out_grad[coord_base + ak * 3 + 1] += gk.y; out_grad[coord_base + ak * 3 + 2] += gk.z;
    out_grad[coord_base + al * 3] += gl.x; out_grad[coord_base + al * 3 + 1] += gl.y; out_grad[coord_base + al * 3 + 2] += gl.z;
}

out_energy[tid] = e_tot;
"""

_UFF_PAIRWISE_KERNEL_SRC = r"""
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

float sc2 = soft_core_arr[0];
uint cbase = conf * N * 3;
float3 ri = float3(coords[cbase + i * 3], coords[cbase + i * 3 + 1], coords[cbase + i * 3 + 2]);
uint row_base = m * N * N + i * N;

float e_acc = 0.0f;
float3 g_acc = float3(0.0f);

for (uint j = 0; j < N; ++j) {
    if (j == i) continue;
    uint pij = row_base + j;
    float bm = bond_mask_mat[pij];
    float nm = nb_mask[pij];
    if (bm < 0.5f && nm < 0.5f) continue;

    float3 rj = float3(coords[cbase + j * 3], coords[cbase + j * 3 + 1], coords[cbase + j * 3 + 2]);
    float3 d = ri - rj;
    float d2 = dot(d, d);
    float c_ij = 0.0f;

    if (bm > 0.5f) {
        float r = sqrt(d2 + 1e-12f);
        float kb = bond_kb_mat[pij];
        float dr = r - bond_r0_mat[pij];
        e_acc += 0.25f * kb * dr * dr;
        c_ij += (kb * dr) / r;
    }
    if (nm > 0.5f) {
        float Dij = vdw_D[pij];
        if (Dij > 0.0f) {
            float xij = vdw_x[pij];
            float x2 = xij * xij;
            float r2_eff = (sc2 > 0.0f) ? (d2 + sc2 * x2) : max(d2, 1e-4f);
            float ratio2 = x2 / r2_eff;
            float ratio6 = ratio2 * ratio2 * ratio2;
            float ratio12 = ratio6 * ratio6;
            e_acc += 0.5f * Dij * (ratio12 - 2.0f * ratio6);
            c_ij += (-12.0f * Dij / r2_eff) * (ratio12 - ratio6);
        }
    }
    g_acc += c_ij * d;
}

out_grad[gbase] = g_acc.x;
out_grad[gbase + 1] = g_acc.y;
out_grad[gbase + 2] = g_acc.z;
out_e_atom[gid] = e_acc;
"""

_MMFF_BONDED_KERNEL = mx.fast.metal_kernel(
    name="mlx_cluster_mmff_bonded_fused",
    input_names=[
        "coords", "shape_info",
        "angle_idx", "angle_mask", "angle_ka", "angle_theta0", "angle_is_linear",
        "angle_kba_ijk", "angle_kba_kji", "angle_r0_ij", "angle_r0_kj",
        "oop_idx", "oop_mask", "oop_koop",
        "tors_idx", "tors_mask", "tors_v1", "tors_v2", "tors_v3",
    ],
    output_names=["out_energy", "out_grad"],
    source=_MMFF_BONDED_KERNEL_SRC,
)

_MMFF_PAIRWISE_KERNEL = mx.fast.metal_kernel(
    name="mlx_cluster_mmff_pairwise_fused",
    input_names=[
        "coords", "shape_info", "atom_mask",
        "bond_mask_mat", "bond_kb_mat", "bond_r0_mat",
        "nb_mask", "vdw_rstar", "vdw_eps", "ele_qq_scaled",
    ],
    output_names=["out_e_atom", "out_grad"],
    source=_MMFF_PAIRWISE_KERNEL_SRC,
)

_UFF_BONDED_KERNEL = mx.fast.metal_kernel(
    name="mlx_cluster_uff_bonded_fused",
    input_names=[
        "coords", "shape_info",
        "angle_idx", "angle_mask", "angle_ka", "angle_order", "angle_c0", "angle_c1", "angle_c2",
        "tors_idx", "tors_mask", "tors_v", "tors_order", "tors_cos_np0",
        "inv_idx", "inv_mask", "inv_k", "inv_c0", "inv_c1", "inv_c2",
    ],
    output_names=["out_energy", "out_grad"],
    source=_UFF_BONDED_KERNEL_SRC,
)

_UFF_PAIRWISE_KERNEL = mx.fast.metal_kernel(
    name="mlx_cluster_uff_pairwise_fused",
    input_names=[
        "coords", "shape_info", "atom_mask", "soft_core_arr",
        "bond_mask_mat", "bond_kb_mat", "bond_r0_mat",
        "nb_mask", "vdw_x", "vdw_D",
    ],
    output_names=["out_e_atom", "out_grad"],
    source=_UFF_PAIRWISE_KERNEL_SRC,
)


def _use_metal_kernels() -> bool:
    return mx.default_device().type == mx.gpu


def _as_ff_batch(params: GPUFFBatch | MolSystem) -> GPUFFBatch:
    if isinstance(params, GPUFFBatch):
        return params
    batch = collate_bucket([params], bucket_size=None, include_ff=True)
    assert batch.ff_batch is not None
    return batch.ff_batch


def _normalize_coords(coords: mx.array, num_mols: int) -> tuple[mx.array, bool]:
    """Ensure coords has shape (M, K, N, 3); return (coords_4d, was_3d)."""
    if coords.ndim == 3:
        if num_mols != 1:
            raise ValueError(f"Expected 4D coords (M, K, N, 3) for num_mols={num_mols}, got shape {coords.shape}.")
        return coords[None, :, :, :], True
    if coords.ndim == 4:
        return coords, False
    raise ValueError(f"Expected 3D or 4D coordinates, got shape {coords.shape}.")


def gather_atoms(coords: mx.array, idx: mx.array) -> mx.array:
    """
    Gather atom coordinates for interaction indices.

    :param coords: mx.array of shape ``(M, K, N, D)``
    :param idx: mx.array of shape ``(M, T)`` int32 atom indices
    :return: mx.array of shape ``(M, K, T, D)``
    """
    m, k, _, d = coords.shape
    if m == 1:
        return coords[:, :, idx[0], :]
    t = idx.shape[1]
    idx_exp = mx.broadcast_to(idx[:, None, :, None], (m, k, t, d))
    return mx.take_along_axis(coords, idx_exp, axis=2)


def _cross3(a: mx.array, b: mx.array) -> mx.array:
    """Elementwise 3D vector cross product along the last axis."""
    return mx.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _safe_dist(v: mx.array, mask: mx.array) -> mx.array:
    """Differentiable float32-safe Euclidean distance with guard BEFORE sqrt."""
    d2 = mx.sum(v * v, axis=-1)
    return mx.sqrt(mx.where(mask > 0.5, d2 + 1e-12, 1.0))


def _safe_angle_deg_and_cos(
    ri: mx.array,
    rj: mx.array,
    rk: mx.array,
    mask: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compute (theta_deg, cos_theta, r_ij, r_kj) smoothly without acos boundary singularities."""
    v1 = ri - rj
    v2 = rk - rj
    r1 = _safe_dist(v1, mask)
    r2 = _safe_dist(v2, mask)
    dot = mx.sum(v1 * v2, axis=-1)
    cross = _cross3(v1, v2)
    cross_norm = mx.sqrt(mx.where(mask > 0.5, mx.sum(cross * cross, axis=-1) + 1e-14, 1.0))
    safe_dot = mx.where(mask > 0.5, dot, 1.0)
    theta_deg = mx.arctan2(cross_norm, safe_dot) * _RAD2DEG
    cos_t = mx.clip(dot / (r1 * r2), -1.01, 1.01)
    return theta_deg, cos_t, r1, r2


def _safe_dihedral_cos(
    ri: mx.array,
    rj: mx.array,
    rk: mx.array,
    rl: mx.array,
    mask: mx.array,
) -> mx.array:
    """Compute cos(phi) for torsion (i, j, k, l) using RDKit's exact normal convention."""
    b1 = ri - rj
    b2 = rk - rj
    b3 = rj - rk
    b4 = rl - rk
    n1 = _cross3(b1, b2)
    n2 = _cross3(b3, b4)
    n1_norm = mx.sqrt(mx.where(mask > 0.5, mx.sum(n1 * n1, axis=-1) + 1e-12, 1.0))
    n2_norm = mx.sqrt(mx.where(mask > 0.5, mx.sum(n2 * n2, axis=-1) + 1e-12, 1.0))
    return mx.clip(mx.sum(n1 * n2, axis=-1) / (n1_norm * n2_norm), -1.01, 1.01)


def _pairwise_d2_gram(coords: mx.array) -> mx.array:
    """Fast pairwise squared distances (M, K, N, N) via single batched GEMM."""
    r2 = mx.sum(coords * coords, axis=-1, keepdims=True)
    return mx.maximum(r2 + mx.swapaxes(r2, -2, -1) - 2.0 * mx.matmul(coords, mx.swapaxes(coords, -2, -1)), 0.0)


# ---------------------------------------------------------------------------
# MMFF94 (All 7 Exact Terms — Metal Fast Path + Pure-MLX Reference)
# ---------------------------------------------------------------------------


def _mmff94_energy_and_grad_metal(coords: mx.array, ff: GPUFFBatch) -> tuple[mx.array, mx.array]:
    """Fused Metal evaluation of all 7 MMFF94 energy and gradient terms."""
    m, k, n, _ = coords.shape
    si_b = mx.array(
        [m, k, n, ff.angle_idx.shape[1], ff.oop_idx.shape[1], ff.tors_idx.shape[1]],
        dtype=mx.uint32,
    )
    tot_c = m * k
    tg_b = min(64, tot_c)
    grid_b = (((tot_c + tg_b - 1) // tg_b) * tg_b, 1, 1)
    e_bond_mb, g_mb = _MMFF_BONDED_KERNEL(
        inputs=[
            coords, si_b,
            ff.angle_idx, ff.angle_mask, ff.angle_ka, ff.angle_theta0, ff.angle_is_linear,
            ff.angle_kba_ijk, ff.angle_kba_kji, ff.angle_r0_ij, ff.angle_r0_kj,
            ff.oop_idx, ff.oop_mask, ff.oop_koop,
            ff.tors_idx, ff.tors_mask, ff.tors_v1, ff.tors_v2, ff.tors_v3,
        ],
        grid=grid_b,
        threadgroup=(tg_b, 1, 1),
        output_shapes=[(m, k), (m, k, n, 3)],
        output_dtypes=[mx.float32, mx.float32],
    )

    si_p = mx.array([m, k, n, ff.diel_model], dtype=mx.uint32)
    tot_a = m * k * n
    tg_p = min(64, tot_a)
    grid_p = (((tot_a + tg_p - 1) // tg_p) * tg_p, 1, 1)
    e_atom, g_pair = _MMFF_PAIRWISE_KERNEL(
        inputs=[
            coords, si_p, ff.atom_mask,
            ff.bond_mask_mat, ff.bond_kb_mat, ff.bond_r0_mat,
            ff.nb_mask, ff.vdw_rstar, ff.vdw_eps, ff.ele_qq_scaled,
        ],
        grid=grid_p,
        threadgroup=(tg_p, 1, 1),
        output_shapes=[(m, k, n), (m, k, n, 3)],
        output_dtypes=[mx.float32, mx.float32],
    )
    e_tot = e_bond_mb + mx.sum(e_atom, axis=-1)
    g_tot = (g_mb + g_pair) * ff.atom_mask[:, None, :, None]
    return e_tot, g_tot


def _mmff94_angle_and_sb_energy(coords: mx.array, ff: GPUFFBatch) -> tuple[mx.array, mx.array]:
    mask = ff.angle_mask[:, None, :]
    ri = gather_atoms(coords, ff.angle_idx[:, :, 0])
    rj = gather_atoms(coords, ff.angle_idx[:, :, 1])
    rk = gather_atoms(coords, ff.angle_idx[:, :, 2])
    theta_deg, cos_t, r_ij, r_kj = _safe_angle_deg_and_cos(ri, rj, rk, mask)
    dt = theta_deg - ff.angle_theta0[:, None, :]
    ka = ff.angle_ka[:, None, :]
    e_std = _MMFF_ANGLE_PREF * ka * (dt * dt) * (1.0 + _MMFF_ANGLE_CB * dt)
    e_lin = _MDYNE_A_TO_KCAL * ka * (1.0 + cos_t)
    is_lin = ff.angle_is_linear[:, None, :]
    e_ang = mx.where(is_lin > 0.5, e_lin, e_std)

    dr_ij = r_ij - ff.angle_r0_ij[:, None, :]
    dr_kj = r_kj - ff.angle_r0_kj[:, None, :]
    e_sb = _MMFF_SB_PREF * (ff.angle_kba_ijk[:, None, :] * dr_ij + ff.angle_kba_kji[:, None, :] * dr_kj) * dt

    m_bool = mask > 0.5
    return mx.sum(mx.where(m_bool, e_ang, 0.0), axis=-1), mx.sum(mx.where(m_bool, e_sb, 0.0), axis=-1)


def _mmff94_oop_energy(coords: mx.array, ff: GPUFFBatch) -> mx.array:
    mask = ff.oop_mask[:, None, :]
    ri = gather_atoms(coords, ff.oop_idx[:, :, 0])
    rj = gather_atoms(coords, ff.oop_idx[:, :, 1])
    rk = gather_atoms(coords, ff.oop_idx[:, :, 2])
    rl = gather_atoms(coords, ff.oop_idx[:, :, 3])
    v_ji = ri - rj
    v_jk = rk - rj
    v_jl = rl - rj
    n = _cross3(v_ji, v_jk)
    n_norm = mx.sqrt(mx.where(mask > 0.5, mx.sum(n * n, axis=-1) + 1e-14, 1.0))
    jl_norm = mx.sqrt(mx.where(mask > 0.5, mx.sum(v_jl * v_jl, axis=-1) + 1e-14, 1.0))
    sin_chi = mx.clip(mx.sum(n * v_jl, axis=-1) / (n_norm * jl_norm), -1.0 + 1e-6, 1.0 - 1e-6)
    chi_deg = mx.arcsin(mx.where(mask > 0.5, sin_chi, 0.0)) * _RAD2DEG
    e = _MMFF_OOP_PREF * ff.oop_koop[:, None, :] * (chi_deg * chi_deg)
    return mx.sum(mx.where(mask > 0.5, e, 0.0), axis=-1)


def _mmff94_torsion_energy(coords: mx.array, ff: GPUFFBatch) -> mx.array:
    mask = ff.tors_mask[:, None, :]
    ri = gather_atoms(coords, ff.tors_idx[:, :, 0])
    rj = gather_atoms(coords, ff.tors_idx[:, :, 1])
    rk = gather_atoms(coords, ff.tors_idx[:, :, 2])
    rl = gather_atoms(coords, ff.tors_idx[:, :, 3])
    c = _safe_dihedral_cos(ri, rj, rk, rl, mask)
    c2 = 2.0 * c * c - 1.0
    c3 = 4.0 * c * c * c - 3.0 * c
    e = 0.5 * (
        ff.tors_v1[:, None, :] * (1.0 + c)
        + ff.tors_v2[:, None, :] * (1.0 - c2)
        + ff.tors_v3[:, None, :] * (1.0 + c3)
    )
    return mx.sum(mx.where(mask > 0.5, e, 0.0), axis=-1)


def _mmff94_multibody_energy(coords: mx.array, ff: GPUFFBatch) -> mx.array:
    e_ang, e_sb = _mmff94_angle_and_sb_energy(coords, ff)
    return e_ang + e_sb + _mmff94_oop_energy(coords, ff) + _mmff94_torsion_energy(coords, ff)


def _mmff94_pairwise_energy_and_grad(
    coords: mx.array,
    ff: GPUFFBatch,
    compute_grad: bool = True,
) -> tuple[mx.array, mx.array, mx.array, Optional[mx.array]]:
    nb_mask = ff.nb_mask[:, None, :, :] > 0.5
    bond_mask = ff.bond_mask_mat[:, None, :, :] > 0.5
    any_pair = nb_mask | bond_mask

    d2 = _pairwise_d2_gram(coords)
    r = mx.sqrt(mx.where(any_pair, d2 + 1e-12, 1.0))

    kb = ff.bond_kb_mat[:, None, :, :]
    r0 = ff.bond_r0_mat[:, None, :, :]
    dr = r - r0
    dr2 = dr * dr
    e_bond = 0.5 * mx.sum(
        mx.where(bond_mask, _MMFF_BOND_PREF * kb * dr2 * (1.0 + _MMFF_BOND_CS * dr + _MMFF_BOND_CS2_7_12 * dr2), 0.0),
        axis=(-2, -1),
    )

    rstar = ff.vdw_rstar[:, None, :, :]
    eps = ff.vdw_eps[:, None, :, :]
    rho = r / rstar
    denom_a = rho + 0.07
    a = 1.07 / denom_a
    a2 = a * a
    a4 = a2 * a2
    a7 = a4 * a2 * a

    rho2 = rho * rho
    rho4 = rho2 * rho2
    rho6 = rho4 * rho2
    rho7 = rho6 * rho
    denom_b = rho7 + 0.12
    b = 1.12 / denom_b
    b_m2 = b - 2.0

    e_vdw = 0.5 * mx.sum(mx.where(nb_mask, eps * a7 * b_m2, 0.0), axis=(-2, -1))

    qq = ff.ele_qq_scaled[:, None, :, :]
    r_buf = r + 0.05
    if ff.diel_model == 2:
        e_ele = 0.5 * mx.sum(mx.where(nb_mask, qq / (r_buf * r_buf), 0.0), axis=(-2, -1))
    else:
        e_ele = 0.5 * mx.sum(mx.where(nb_mask, qq / r_buf, 0.0), axis=(-2, -1))

    if not compute_grad:
        return e_bond, e_vdw, e_ele, None

    c_bond = mx.where(
        bond_mask,
        (_MDYNE_A_TO_KCAL * kb * dr * (1.0 + _MMFF_BOND_DCS_15 * dr + _MMFF_BOND_DCS2_7_6 * dr2)) / r,
        0.0,
    )
    de_drho = -7.0 * eps * a7 * (b_m2 / denom_a + (b * rho6) / denom_b)
    c_vdw = de_drho / (r * rstar)
    if ff.diel_model == 2:
        c_ele = -2.0 * qq / (r * r_buf * r_buf * r_buf)
    else:
        c_ele = -qq / (r * r_buf * r_buf)
    c_tot = c_bond + mx.where(nb_mask, c_vdw + c_ele, 0.0)

    c_row_sum = mx.sum(c_tot, axis=-1, keepdims=True)
    grad_pair = (c_row_sum * coords - mx.matmul(c_tot, coords)) * ff.atom_mask[:, None, :, None]
    return e_bond, e_vdw, e_ele, grad_pair


def mmff94_energy_terms(coords: mx.array, params: GPUFFBatch | MolSystem) -> dict[str, mx.array]:
    """
    Evaluate all 7 individual MMFF94 energy terms (in kcal/mol) on Apple Silicon GPU.

    :param coords: mx.array
        Coordinates of shape ``(K, N, 3)`` (single molecule) or ``(M, K, N_pad, 3)``.
    :param params: GPUFFBatch | MolSystem
        Prepared MMFF94 force-field parameters.
    :return: dict[str, mx.array]
        Dictionary with keys ``bond, angle, sb, oop, tors, vdw, ele, total``.
    """
    ff = _as_ff_batch(params)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)
    e_angle, e_sb = _mmff94_angle_and_sb_energy(c4, ff)
    e_oop = _mmff94_oop_energy(c4, ff)
    e_tors = _mmff94_torsion_energy(c4, ff)
    e_bond, e_vdw, e_ele, _ = _mmff94_pairwise_energy_and_grad(c4, ff, compute_grad=False)
    e_tot = e_bond + e_angle + e_sb + e_oop + e_tors + e_vdw + e_ele
    out = {
        "bond": e_bond,
        "angle": e_angle,
        "sb": e_sb,
        "oop": e_oop,
        "tors": e_tors,
        "vdw": e_vdw,
        "ele": e_ele,
        "total": e_tot,
    }
    if was_3d:
        return {k: v[0] for k, v in out.items()}
    return out


def mmff94_energy(coords: mx.array, params: GPUFFBatch | MolSystem) -> mx.array:
    """Evaluate total MMFF94 energy (kcal/mol) for a batch of conformers."""
    ff = _as_ff_batch(params)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)
    e_mb = _mmff94_multibody_energy(c4, ff)
    e_bond, e_vdw, e_ele, _ = _mmff94_pairwise_energy_and_grad(c4, ff, compute_grad=False)
    e_tot = e_mb + e_bond + e_vdw + e_ele
    return e_tot[0] if was_3d else e_tot


def mmff94_energy_and_grad(coords: mx.array, params: GPUFFBatch | MolSystem) -> tuple[mx.array, mx.array]:
    """
    Evaluate MMFF94 energy ``(M, K)`` (or ``(K,)``) and exact gradient ``(M, K, N, 3)`` (or ``(K, N, 3)``).
    Dispatches to fused Apple Silicon Metal kernels on GPU with pure-MLX VJP fallback on CPU.
    """
    ff = _as_ff_batch(params)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)

    if _use_metal_kernels():
        e_tot, g_tot = _mmff94_energy_and_grad_metal(c4, ff)
    else:
        ones = mx.ones(c4.shape[:2], dtype=mx.float32)
        (e_mb,), (g_mb,) = mx.vjp(lambda x: _mmff94_multibody_energy(x, ff), [c4], [ones])
        g_mb = g_mb * ff.atom_mask[:, None, :, None]
        e_bond, e_vdw, e_ele, g_pair = _mmff94_pairwise_energy_and_grad(c4, ff, compute_grad=True)
        e_tot = e_mb + e_bond + e_vdw + e_ele
        g_tot = g_mb + g_pair

    if was_3d:
        return e_tot[0], g_tot[0]
    return e_tot, g_tot


# ---------------------------------------------------------------------------
# UFF (All 5 Exact Terms — Metal Fast Path + Pure-MLX Reference)
# ---------------------------------------------------------------------------


def _uff_energy_and_grad_metal(
    coords: mx.array,
    ff: GPUFFBatch,
    soft_core: float = 0.0,
) -> tuple[mx.array, mx.array]:
    """Fused Metal evaluation of all 5 UFF energy and gradient terms."""
    m, k, n, _ = coords.shape
    si_b = mx.array(
        [m, k, n, ff.angle_idx.shape[1], ff.tors_idx.shape[1], ff.uff_inv_idx.shape[1]],
        dtype=mx.uint32,
    )
    tot_c = m * k
    tg_b = min(64, tot_c)
    grid_b = (((tot_c + tg_b - 1) // tg_b) * tg_b, 1, 1)
    e_mb, g_mb = _UFF_BONDED_KERNEL(
        inputs=[
            coords, si_b,
            ff.angle_idx, ff.angle_mask, ff.angle_ka, ff.uff_angle_order,
            ff.uff_angle_c0, ff.uff_angle_c1, ff.uff_angle_c2,
            ff.tors_idx, ff.tors_mask, ff.uff_tors_v, ff.uff_tors_order, ff.uff_tors_cos_np0,
            ff.uff_inv_idx, ff.uff_inv_mask, ff.uff_inv_k, ff.uff_inv_c0, ff.uff_inv_c1, ff.uff_inv_c2,
        ],
        grid=grid_b,
        threadgroup=(tg_b, 1, 1),
        output_shapes=[(m, k), (m, k, n, 3)],
        output_dtypes=[mx.float32, mx.float32],
    )

    si_p = mx.array([m, k, n], dtype=mx.uint32)
    sc_arr = mx.array([float(soft_core * soft_core)], dtype=mx.float32)
    tot_a = m * k * n
    tg_p = min(64, tot_a)
    grid_p = (((tot_a + tg_p - 1) // tg_p) * tg_p, 1, 1)
    e_atom, g_pair = _UFF_PAIRWISE_KERNEL(
        inputs=[
            coords, si_p, ff.atom_mask, sc_arr,
            ff.bond_mask_mat, ff.bond_kb_mat, ff.bond_r0_mat,
            ff.nb_mask, ff.uff_vdw_x, ff.uff_vdw_D,
        ],
        grid=grid_p,
        threadgroup=(tg_p, 1, 1),
        output_shapes=[(m, k, n), (m, k, n, 3)],
        output_dtypes=[mx.float32, mx.float32],
    )
    e_tot = e_mb + mx.sum(e_atom, axis=-1)
    g_tot = (g_mb + g_pair) * ff.atom_mask[:, None, :, None]
    return e_tot, g_tot


def _uff_angle_energy(coords: mx.array, ff: GPUFFBatch) -> mx.array:
    mask = ff.angle_mask[:, None, :]
    ri = gather_atoms(coords, ff.angle_idx[:, :, 0])
    rj = gather_atoms(coords, ff.angle_idx[:, :, 1])
    rk = gather_atoms(coords, ff.angle_idx[:, :, 2])
    v1 = ri - rj
    v2 = rk - rj
    r1 = _safe_dist(v1, mask)
    r2 = _safe_dist(v2, mask)
    c = mx.clip(mx.sum(v1 * v2, axis=-1) / (r1 * r2), -1.01, 1.01)
    c2 = 2.0 * c * c - 1.0
    c3 = 4.0 * c * c * c - 3.0 * c
    c4 = 8.0 * (c * c) * (c * c) - 8.0 * (c * c) + 1.0

    ka = ff.angle_ka[:, None, :]
    order = ff.uff_angle_order[:, None, :]
    e0 = ka * (ff.uff_angle_c0[:, None, :] + ff.uff_angle_c1[:, None, :] * c + ff.uff_angle_c2[:, None, :] * c2)
    e1 = ka * (1.0 + c)
    e3 = (ka / 9.0) * (1.0 - c3)
    e4 = (ka / 16.0) * (1.0 - c4)

    e = mx.where(order == 1, e1, mx.where(order == 3, e3, mx.where(order == 4, e4, e0)))
    return mx.sum(mx.where(mask > 0.5, e, 0.0), axis=-1)


def _uff_torsion_energy(coords: mx.array, ff: GPUFFBatch) -> mx.array:
    mask = ff.tors_mask[:, None, :]
    ri = gather_atoms(coords, ff.tors_idx[:, :, 0])
    rj = gather_atoms(coords, ff.tors_idx[:, :, 1])
    rk = gather_atoms(coords, ff.tors_idx[:, :, 2])
    rl = gather_atoms(coords, ff.tors_idx[:, :, 3])
    c = _safe_dihedral_cos(ri, rj, rk, rl, mask)
    c2 = 2.0 * c * c - 1.0
    c3 = 4.0 * c * c * c - 3.0 * c
    c6 = 2.0 * c3 * c3 - 1.0

    order = ff.uff_tors_order[:, None, :]
    cn = mx.where(order == 2, c2, mx.where(order == 3, c3, c6))
    e = 0.5 * ff.uff_tors_v[:, None, :] * (1.0 - ff.uff_tors_cos_np0[:, None, :] * cn)
    return mx.sum(mx.where(mask > 0.5, e, 0.0), axis=-1)


def _uff_inversion_energy(coords: mx.array, ff: GPUFFBatch) -> mx.array:
    mask = ff.uff_inv_mask[:, None, :]
    ri = gather_atoms(coords, ff.uff_inv_idx[:, :, 0])
    rj = gather_atoms(coords, ff.uff_inv_idx[:, :, 1])
    rk = gather_atoms(coords, ff.uff_inv_idx[:, :, 2])
    rl = gather_atoms(coords, ff.uff_inv_idx[:, :, 3])
    v_ji = ri - rj
    v_jk = rk - rj
    v_jl = rl - rj
    n = _cross3(v_ji, v_jk)
    n_norm = mx.sqrt(mx.where(mask > 0.5, mx.sum(n * n, axis=-1) + 1e-14, 1.0))
    jl_norm = mx.sqrt(mx.where(mask > 0.5, mx.sum(v_jl * v_jl, axis=-1) + 1e-14, 1.0))
    cos_y = mx.clip(mx.sum(n * v_jl, axis=-1) / (n_norm * jl_norm), -1.0 + 1e-6, 1.0 - 1e-6)
    sin_y = mx.sqrt(mx.where(mask > 0.5, mx.maximum(1.0 - cos_y * cos_y, 1e-12), 1.0))
    cos_2w = 2.0 * sin_y * sin_y - 1.0
    e = ff.uff_inv_k[:, None, :] * (
        ff.uff_inv_c0[:, None, :] + ff.uff_inv_c1[:, None, :] * sin_y + ff.uff_inv_c2[:, None, :] * cos_2w
    )
    return mx.sum(mx.where(mask > 0.5, e, 0.0), axis=-1)


def _uff_multibody_energy(coords: mx.array, ff: GPUFFBatch) -> mx.array:
    return _uff_angle_energy(coords, ff) + _uff_torsion_energy(coords, ff) + _uff_inversion_energy(coords, ff)


def _uff_pairwise_energy_and_grad(
    coords: mx.array,
    ff: GPUFFBatch,
    compute_grad: bool = True,
    soft_core: float = 0.0,
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    nb_mask = ff.nb_mask[:, None, :, :] > 0.5
    bond_mask = ff.bond_mask_mat[:, None, :, :] > 0.5
    any_pair = nb_mask | bond_mask

    d2 = _pairwise_d2_gram(coords)
    r = mx.sqrt(mx.where(any_pair, d2 + 1e-12, 1.0))

    kb = ff.bond_kb_mat[:, None, :, :]
    r0 = ff.bond_r0_mat[:, None, :, :]
    dr = r - r0
    e_bond = 0.5 * mx.sum(mx.where(bond_mask, 0.5 * kb * (dr * dr), 0.0), axis=(-2, -1))

    xij = ff.uff_vdw_x[:, None, :, :]
    Dij = ff.uff_vdw_D[:, None, :, :]
    x2 = xij * xij
    if soft_core > 0.0:
        r2_eff = mx.where(nb_mask, d2 + (soft_core * soft_core) * x2, 1.0)
    else:
        r2_eff = mx.where(nb_mask, mx.maximum(d2, 1e-4), 1.0)

    ratio2 = x2 / r2_eff
    ratio6 = ratio2 * ratio2 * ratio2
    ratio12 = ratio6 * ratio6
    e_vdw = 0.5 * mx.sum(mx.where(nb_mask, Dij * (ratio12 - 2.0 * ratio6), 0.0), axis=(-2, -1))

    if not compute_grad:
        return e_bond, e_vdw, None

    c_bond = mx.where(bond_mask, (kb * dr) / r, 0.0)
    c_vdw = mx.where(nb_mask, (-12.0 * Dij / r2_eff) * (ratio12 - ratio6), 0.0)
    c_tot = c_bond + c_vdw
    c_row_sum = mx.sum(c_tot, axis=-1, keepdims=True)
    grad_pair = (c_row_sum * coords - mx.matmul(c_tot, coords)) * ff.atom_mask[:, None, :, None]
    return e_bond, e_vdw, grad_pair


def uff_energy_terms(coords: mx.array, params: GPUFFBatch | MolSystem) -> dict[str, mx.array]:
    """Evaluate all 5 individual UFF energy terms (kcal/mol) on Apple Silicon GPU."""
    ff = _as_ff_batch(params)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)
    e_angle = _uff_angle_energy(c4, ff)
    e_tors = _uff_torsion_energy(c4, ff)
    e_inv = _uff_inversion_energy(c4, ff)
    e_bond, e_vdw, _ = _uff_pairwise_energy_and_grad(c4, ff, compute_grad=False, soft_core=0.0)
    e_tot = e_bond + e_angle + e_tors + e_inv + e_vdw
    out = {
        "bond": e_bond,
        "angle": e_angle,
        "tors": e_tors,
        "inv": e_inv,
        "vdw": e_vdw,
        "total": e_tot,
    }
    if was_3d:
        return {k: v[0] for k, v in out.items()}
    return out


def uff_energy(coords: mx.array, params: GPUFFBatch | MolSystem, soft_core: float = 0.0) -> mx.array:
    """Evaluate total UFF energy (kcal/mol) for a batch of conformers."""
    ff = _as_ff_batch(params)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)
    e_mb = _uff_multibody_energy(c4, ff)
    e_bond, e_vdw, _ = _uff_pairwise_energy_and_grad(c4, ff, compute_grad=False, soft_core=soft_core)
    e_tot = e_mb + e_bond + e_vdw
    return e_tot[0] if was_3d else e_tot


def uff_energy_and_grad(
    coords: mx.array,
    params: GPUFFBatch | MolSystem,
    soft_core: float = 0.0,
) -> tuple[mx.array, mx.array]:
    """Evaluate UFF energy and exact gradient using fused Metal kernels on GPU."""
    ff = _as_ff_batch(params)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)

    if _use_metal_kernels():
        e_tot, g_tot = _uff_energy_and_grad_metal(c4, ff, soft_core=soft_core)
    else:
        ones = mx.ones(c4.shape[:2], dtype=mx.float32)
        (e_mb,), (g_mb,) = mx.vjp(lambda x: _uff_multibody_energy(x, ff), [c4], [ones])
        g_mb = g_mb * ff.atom_mask[:, None, :, None]
        e_bond, e_vdw, g_pair = _uff_pairwise_energy_and_grad(c4, ff, compute_grad=True, soft_core=soft_core)
        e_tot = e_mb + e_bond + e_vdw
        g_tot = g_mb + g_pair

    if was_3d:
        return e_tot[0], g_tot[0]
    return e_tot, g_tot


def ff_energy(coords: mx.array, params: GPUFFBatch | MolSystem) -> mx.array:
    """Dispatch to MMFF94 or UFF energy evaluator based on ``params.ff_type``."""
    ff = _as_ff_batch(params)
    if ff.ff_type == "mmff94":
        return mmff94_energy(coords, ff)
    if ff.ff_type == "uff":
        return uff_energy(coords, ff)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)
    zeros = mx.zeros(c4.shape[:2], dtype=mx.float32)
    return zeros[0] if was_3d else zeros


def ff_energy_and_grad(
    coords: mx.array,
    params: GPUFFBatch | MolSystem,
    soft_core: float = 0.0,
) -> tuple[mx.array, mx.array]:
    """Dispatch to MMFF94 or UFF energy+gradient evaluator based on ``params.ff_type``."""
    ff = _as_ff_batch(params)
    if ff.ff_type == "mmff94":
        return mmff94_energy_and_grad(coords, ff)
    if ff.ff_type == "uff":
        return uff_energy_and_grad(coords, ff, soft_core=soft_core)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)
    zeros_e = mx.zeros(c4.shape[:2], dtype=mx.float32)
    zeros_g = mx.zeros_like(c4)
    if was_3d:
        return zeros_e[0], zeros_g[0]
    return zeros_e, zeros_g


def optimize_ff_gpu(
    coords: mx.array,
    params: GPUFFBatch | MolSystem,
    num_atoms: Optional[mx.array] = None,
    max_iter: int = 200,
    optimizer: str = "lbfgs",
    grad_tol: float = 1e-2,
    clash_fire_steps: int = 20,
) -> tuple[mx.array, mx.array]:
    """
    Optimize a batch of 3D molecular conformers under MMFF94 or UFF on Apple Silicon GPU.

    Automatically runs a short FIRE clash-relief warmup (with soft-core LJ for UFF)
    whenever the initial maximum force exceeds ``500 kcal/(mol*A)`` before switching
    to batched L-BFGS for tight convergence.

    :param coords: mx.array
        Initial 3D coordinates of shape ``(K, N, 3)`` or ``(M, K, N_pad, 3)``, float32.
    :param params: GPUFFBatch | MolSystem
        Prepared force-field parameters.
    :param num_atoms: Optional[mx.array]
        Valid atom counts per molecule of shape ``(M,)``. Inferred from ``atom_mask`` if omitted.
    :param max_iter: int
        Maximum force-field optimization iterations.
    :param optimizer: str
        ``"lbfgs"``, ``"fire"``, or ``"hybrid"`` (FIRE warmup + L-BFGS).
    :param grad_tol: float
        Infinity-norm force convergence threshold (kcal/(mol*A)).
    :param clash_fire_steps: int
        Number of FIRE warmup steps when severe steric clashes are detected.
    :return: tuple[mx.array, mx.array]
        ``(optimized_coords, energies)`` matching input batch rank.
    """
    from .optimizers import fire_minimize, lbfgs_minimize

    ff = _as_ff_batch(params)
    c4, was_3d = _normalize_coords(coords, ff.num_mols)
    if ff.ff_type == "none" or max_iter <= 0:
        e = ff_energy(c4, ff)
        mx.eval(e)
        return (c4[0], e[0]) if was_3d else (c4, e)

    if num_atoms is None:
        num_atoms = mx.sum(ff.atom_mask, axis=-1)

    opt = optimizer.lower()
    if opt not in ("lbfgs", "fire", "hybrid"):
        raise ValueError(f"Unknown optimizer '{optimizer}'. Choose 'lbfgs', 'fire', or 'hybrid'.")

    _, g0 = ff_energy_and_grad(c4, ff, soft_core=0.0)
    init_max_g = float(mx.max(mx.abs(g0)))

    x = c4
    rem_iter = int(max_iter)

    if (init_max_g > 500.0 or not math.isfinite(init_max_g)) and clash_fire_steps > 0:
        warmup = min(clash_fire_steps, rem_iter)
        sc = 0.35 if ff.ff_type == "uff" else 0.0
        x, _ = fire_minimize(
            x,
            lambda pos: ff_energy_and_grad(pos, ff, soft_core=sc),
            atom_mask=ff.atom_mask,
            num_atoms=num_atoms,
            max_iter=warmup,
            grad_tol=grad_tol,
            dt_init=0.02,
            dt_max=0.08,
            max_step=0.15,
            eval_every=warmup,
        )
        rem_iter = max(0, rem_iter - warmup)

    if rem_iter > 0:
        if opt == "fire":
            x, e = fire_minimize(
                x,
                lambda pos: ff_energy_and_grad(pos, ff, soft_core=0.0),
                atom_mask=ff.atom_mask,
                num_atoms=num_atoms,
                max_iter=rem_iter,
                grad_tol=grad_tol,
                dt_init=0.03,
                dt_max=0.12,
                max_step=0.20,
                eval_every=25,
            )
        else:
            x, e = lbfgs_minimize(
                x,
                lambda pos: ff_energy_and_grad(pos, ff, soft_core=0.0),
                atom_mask=ff.atom_mask,
                num_atoms=num_atoms,
                max_iter=rem_iter,
                history_size=7,
                grad_tol=grad_tol,
                max_step=0.40,
                eval_every=25,
            )
    else:
        e = ff_energy(x, ff)
        mx.eval(e)

    return (x[0], e[0]) if was_3d else (x, e)

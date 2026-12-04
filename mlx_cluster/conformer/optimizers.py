"""GPU-native batched FIRE and L-BFGS (m=7) optimizers in MLX float32 with zero matrix inversions."""

from __future__ import annotations

from typing import Callable

import mlx.core as mx

EnergyGradFn = Callable[[mx.array], tuple[mx.array, mx.array]]


def _recenter_coords(x: mx.array, atom_mask: mx.array, num_atoms: mx.array) -> mx.array:
    """Subtract per-conformer centroid on valid atoms to preserve float32 mantissa precision."""
    centroid = mx.sum(x * atom_mask, axis=2, keepdims=True) / mx.maximum(num_atoms, 1.0)
    return (x - centroid) * atom_mask


def fire_minimize(
    coords: mx.array,
    energy_and_grad_fn: EnergyGradFn,
    atom_mask: mx.array,
    num_atoms: mx.array,
    max_iter: int = 200,
    grad_tol: float = 1e-2,
    dt_init: float = 0.05,
    dt_max: float = 0.2,
    dt_min: float = 1e-4,
    alpha_init: float = 0.1,
    n_min: int = 5,
    f_inc: float = 1.1,
    f_dec: float = 0.5,
    f_alpha: float = 0.99,
    max_step: float = 0.25,
    eval_every: int = 25,
    compile_step: bool = True,
) -> tuple[mx.array, mx.array]:
    """
    Batched FIRE (Fast Inertial Relaxation Engine, Bitzek et al. 2006 / Guenole et al. 2020)
    for coordinates of shape ``(M, K, N, D)``.

    Compiles a compact single-step Metal graph and pipelines ``eval_every`` iterations
    asynchronously per ``mx.eval`` to eliminate both compile bloat and GPU-CPU sync stalls.

    :param coords: mx.array
        Initial coordinates of shape ``(M, K, N, D)``, float32.
    :param energy_and_grad_fn: Callable
        Returns ``(energy (M, K), grad (M, K, N, D))``.
    :param atom_mask: mx.array
        Valid-atom mask of shape ``(M, N)`` float32.
    :param num_atoms: mx.array
        Valid atom count per molecule of shape ``(M,)`` float32.
    :param max_iter: int
        Maximum optimizer iterations.
    :param grad_tol: float
        Infinity-norm force convergence threshold per conformer.
    :param max_step: float
        Maximum per-atom displacement (Angstroms) per iteration.
    :param eval_every: int
        Number of async GPU iterations queued before evaluating and checking early stopping.
    :return: tuple[mx.array, mx.array]
        ``(optimized_coords, final_energies)``.
    """
    if max_iter <= 0:
        e, _ = energy_and_grad_fn(coords)
        mx.eval(e)
        return coords, e

    m, k, _, _ = coords.shape
    mask4 = atom_mask[:, None, :, None]
    n_atoms4 = num_atoms[:, None, None, None]
    sync_stride = max(1, int(eval_every))

    x = coords * mask4
    v = mx.zeros_like(x)
    dt = mx.full((m, k, 1, 1), dt_init, dtype=mx.float32)
    alpha = mx.full((m, k, 1, 1), alpha_init, dtype=mx.float32)
    n_pos = mx.zeros((m, k, 1, 1), dtype=mx.int32)
    active = mx.ones((m, k, 1, 1), dtype=mx.bool_)

    def _one_step(x_cur, v_cur, dt_cur, alpha_cur, n_pos_cur, active_cur):
        e, g = energy_and_grad_fn(x_cur)
        g = mx.where(mx.isfinite(g), g, 0.0) * mask4
        max_g = mx.max(mx.abs(g), axis=(-2, -1), keepdims=True)
        active_now = active_cur & (max_g > grad_tol)

        f = -g
        power = mx.sum(f * v_cur, axis=(-2, -1), keepdims=True)
        pos_power = power > 0.0

        v_norm = mx.sqrt(mx.sum(v_cur * v_cur, axis=(-2, -1), keepdims=True) + 1e-12)
        f_norm = mx.sqrt(mx.sum(f * f, axis=(-2, -1), keepdims=True) + 1e-12)
        v_mix = (1.0 - alpha_cur) * v_cur + alpha_cur * (v_norm / f_norm) * f

        n_pos_up = n_pos_cur + 1
        grow = pos_power & (n_pos_up > n_min)
        dt_up = mx.where(grow, mx.minimum(dt_cur * f_inc, dt_max), dt_cur)
        alpha_up = mx.where(grow, alpha_cur * f_alpha, alpha_cur)

        dt_down = mx.maximum(dt_cur * f_dec, dt_min)
        dt_next = mx.where(active_now, mx.where(pos_power, dt_up, dt_down), dt_cur)
        alpha_next = mx.where(active_now, mx.where(pos_power, alpha_up, alpha_init), alpha_cur)
        n_pos_next = mx.where(active_now, mx.where(pos_power, n_pos_up, 0), n_pos_cur)
        v_mixed = mx.where(pos_power, v_mix, 0.0)

        v_new = v_mixed + dt_next * f
        dx = dt_next * v_new
        dx_norm = mx.sqrt(mx.sum(dx * dx, axis=-1, keepdims=True) + 1e-12)
        cap_scale = mx.minimum(1.0, max_step / dx_norm)
        dx = dx * cap_scale
        v_new = v_new * cap_scale

        x_next = mx.where(active_now, (x_cur + dx) * mask4, x_cur)
        v_next = mx.where(active_now, v_new * mask4, 0.0)
        return x_next, v_next, dt_next, alpha_next, n_pos_next, active_now, e

    step_fn = mx.compile(_one_step) if compile_step else _one_step
    last_e = mx.zeros((m, k), dtype=mx.float32)

    for it in range(1, max_iter + 1):
        x, v, dt, alpha, n_pos, active, last_e = step_fn(x, v, dt, alpha, n_pos, active)
        if it % sync_stride == 0 or it == max_iter:
            x = _recenter_coords(x, mask4, n_atoms4)
            mx.eval(x, v, dt, alpha, n_pos, active, last_e)
            if not bool(mx.any(active)):
                break

    e_final, _ = energy_and_grad_fn(x)
    mx.eval(e_final)
    return x, e_final


def lbfgs_minimize(
    coords: mx.array,
    energy_and_grad_fn: EnergyGradFn,
    atom_mask: mx.array,
    num_atoms: mx.array,
    max_iter: int = 200,
    history_size: int = 7,
    grad_tol: float = 1e-2,
    max_step: float = 0.40,
    c1: float = 1e-4,
    eval_every: int = 25,
    compile_step: bool = True,
) -> tuple[mx.array, mx.array]:
    """
    Batched GPU L-BFGS (two-loop recursion, zero matrix inversions) with single-evaluation
    adaptive per-conformer Armijo backtracking, history preservation on rejected trials,
    and automatic curvature reset on stalls.

    :param coords: mx.array
        Initial coordinates of shape ``(M, K, N, D)``, float32.
    :param energy_and_grad_fn: Callable
        Returns ``(energy (M, K), grad (M, K, N, D))``.
    :param atom_mask: mx.array
        Valid-atom mask of shape ``(M, N)`` float32.
    :param num_atoms: mx.array
        Valid atom count per molecule of shape ``(M,)`` float32.
    :param max_iter: int
        Maximum L-BFGS iterations.
    :param history_size: int
        Number of curvature pairs ``m`` retained in the two-loop recursion (default 7).
    :param grad_tol: float
        Infinity-norm force convergence threshold per conformer.
    :param max_step: float
        Maximum per-atom step norm (Angstroms) per iteration.
    :param c1: float
        Armijo sufficient-decrease constant.
    :param eval_every: int
        Number of async GPU iterations queued per ``mx.eval`` / early-stop check.
    :return: tuple[mx.array, mx.array]
        ``(optimized_coords, final_energies)``.
    """
    if max_iter <= 0:
        e, _ = energy_and_grad_fn(coords)
        mx.eval(e)
        return coords, e

    m, k, _, _ = coords.shape
    h = int(history_size)
    mask4 = atom_mask[:, None, :, None]
    n_atoms4 = num_atoms[:, None, None, None]
    sync_stride = max(1, int(eval_every))

    x = coords * mask4
    e, g = energy_and_grad_fn(x)
    g = mx.where(mx.isfinite(g), g, 0.0) * mask4
    mx.eval(x, e, g)

    s_hist = [mx.zeros_like(x) for _ in range(h)]
    y_hist = [mx.zeros_like(x) for _ in range(h)]
    rho_hist = [mx.zeros((m, k, 1, 1), dtype=mx.float32) for _ in range(h)]
    gamma = mx.full((m, k, 1, 1), 0.005, dtype=mx.float32)
    step_scale = mx.ones((m, k, 1, 1), dtype=mx.float32)
    reject_count = mx.zeros((m, k, 1, 1), dtype=mx.int32)
    active = mx.max(mx.abs(g), axis=(-2, -1), keepdims=True) > grad_tol

    def _one_step(x_cur, e_cur, g_cur, gamma_cur, scale_cur, rej_cur, active_cur, *hist):
        s_list = list(hist[:h])
        y_list = list(hist[h : 2 * h])
        rho_list = list(hist[2 * h : 3 * h])

        # Two-loop L-BFGS recursion (dot products + AXPY only)
        q = g_cur
        alphas = [None] * h
        for idx in range(h - 1, -1, -1):
            a_i = rho_list[idx] * mx.sum(s_list[idx] * q, axis=(-2, -1), keepdims=True)
            alphas[idx] = a_i
            q = q - a_i * y_list[idx]

        r = gamma_cur * q
        for idx in range(h):
            b_i = rho_list[idx] * mx.sum(y_list[idx] * r, axis=(-2, -1), keepdims=True)
            r = r + s_list[idx] * (alphas[idx] - b_i)

        p = -r * mask4

        # Ensure strict descent direction
        pg = mx.sum(p * g_cur, axis=(-2, -1), keepdims=True)
        bad_dir = pg >= 0.0
        p = mx.where(bad_dir, -gamma_cur * g_cur, p)
        pg = mx.sum(p * g_cur, axis=(-2, -1), keepdims=True)

        # Cap per-atom trial step length
        atom_p_norm = mx.sqrt(mx.sum(p * p, axis=-1, keepdims=True) + 1e-12)
        max_atom_p = mx.max(atom_p_norm, axis=2, keepdims=True)
        cap = mx.minimum(1.0, max_step / mx.maximum(max_atom_p, 1e-8))
        alpha_try = scale_cur * cap

        x_try = mx.where(active_cur, (x_cur + alpha_try * p) * mask4, x_cur)
        e_try, g_try = energy_and_grad_fn(x_try)
        g_try = mx.where(mx.isfinite(g_try), g_try, g_cur) * mask4

        # Armijo sufficient-decrease test (with tiny float32 quantization slack)
        dg_step = (alpha_try * pg)[:, :, 0, 0]
        finite_e = mx.isfinite(e_try)
        armijo = finite_e & (e_try <= e_cur + c1 * dg_step + 1e-5 * mx.maximum(mx.abs(e_cur), 1.0))
        accept_2d = active_cur[:, :, 0, 0] & armijo
        accept = accept_2d[:, :, None, None]

        x_next = mx.where(accept, x_try, x_cur)
        e_next = mx.where(accept_2d, e_try, e_cur)
        g_next = mx.where(accept, g_try, g_cur)

        # Curvature update (preserve existing history on rejected trials!)
        s_vec = x_next - x_cur
        y_vec = g_next - g_cur
        sy = mx.sum(s_vec * y_vec, axis=(-2, -1), keepdims=True)
        yy = mx.sum(y_vec * y_vec, axis=(-2, -1), keepdims=True)
        ss = mx.sum(s_vec * s_vec, axis=(-2, -1), keepdims=True)
        curv_ok = accept & (sy > 1e-8 * mx.sqrt(ss * yy + 1e-24)) & (yy > 1e-16)

        rho_new = mx.where(curv_ok, 1.0 / mx.where(curv_ok, sy, 1.0), 0.0)
        gamma_cand = mx.clip(sy / mx.where(curv_ok, yy, 1.0), 1e-5, 10.0)
        gamma_next = mx.where(curv_ok, gamma_cand, gamma_cur)

        s_shifted = s_list[1:] + [s_vec]
        y_shifted = y_list[1:] + [y_vec]
        rho_shifted = rho_list[1:] + [rho_new]
        s_list_next = [mx.where(curv_ok, sn, so) for sn, so in zip(s_shifted, s_list)]
        y_list_next = [mx.where(curv_ok, yn, yo) for yn, yo in zip(y_shifted, y_list)]
        rho_list_next = [mx.where(curv_ok, rn, ro) for rn, ro in zip(rho_shifted, rho_list)]

        rej_next = mx.where(active_cur, mx.where(accept, 0, rej_cur + 1), rej_cur)
        stalled = active_cur & (rej_next >= 5)
        if h > 0:
            keep_hist = ~stalled
            rho_list_next = [mx.where(keep_hist, r_i, 0.0) for r_i in rho_list_next]
        gamma_next = mx.where(stalled, mx.minimum(gamma_next * 0.5, 0.005), gamma_next)
        scale_up = mx.minimum(1.0, scale_cur * 2.0)
        scale_down = mx.maximum(1e-4, scale_cur * 0.25)
        scale_next = mx.where(
            active_cur,
            mx.where(stalled, 1.0, mx.where(accept, scale_up, scale_down)),
            scale_cur,
        )
        rej_next = mx.where(stalled, 0, rej_next)

        max_g = mx.max(mx.abs(g_next), axis=(-2, -1), keepdims=True)
        active_next = active_cur & (max_g > grad_tol)

        return (
            x_next,
            e_next,
            g_next,
            gamma_next,
            scale_next,
            rej_next,
            active_next,
            *s_list_next,
            *y_list_next,
            *rho_list_next,
        )

    step_fn = mx.compile(_one_step) if compile_step else _one_step
    state = (x, e, g, gamma, step_scale, reject_count, active, *s_hist, *y_hist, *rho_hist)

    for it in range(1, max_iter + 1):
        state = step_fn(*state)
        if it % sync_stride == 0 or it == max_iter:
            x_rec = _recenter_coords(state[0], mask4, n_atoms4)
            state = (x_rec, *state[1:])
            mx.eval(state)
            if not bool(mx.any(state[6])):
                break

    return state[0], state[1]

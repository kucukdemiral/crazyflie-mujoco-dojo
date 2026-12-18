"""Data-Driven Koopman Conformal Delay (KCD) Outer Controller for MuJoCo Flight Dojo.

Implements the Input-Delay Switched-Lyapunov LMI synthesis (Theorem / Corollary on
discrete time-varying input delays d_k in D), state-inclusive shift-invariant Koopman
identification with cubic aerodynamic drag lifting, split-conformal tube calibration,
label-free one-step Lyapunov residual inference, and online Adaptive Conformal Inference (ACI).
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.linalg as sla

from crazyflie_mpc.params import CrazyflieParams

from .mujoco_world import CrazyflieMuJoCoDojo
from .perception_planning import SO3AttitudeInnerLoop


def quat_to_z_axis(q: np.ndarray) -> np.ndarray:
    """Return the world-frame body +Z thrust axis [w, x, y, z] -> R @ e_3."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 1e-9:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dtype=float,
    )


def conformal_quantile(scores: np.ndarray, delta: float) -> float:
    """Exact finite-sample split-conformal quantile: ceil((K + 1)(1 - delta))-th smallest score."""
    s = np.sort(np.asarray(scores, dtype=float))
    k_cnt = s.size
    rank = math.ceil((k_cnt + 1) * (1.0 - delta) - 1e-12)
    return float(s[rank - 1]) if rank <= k_cnt else float("inf")


def tube_radius(v0: float, rho: float, beta: np.ndarray, omega: float | np.ndarray) -> np.ndarray:
    """Propagate Switched-Lyapunov tube level: r_0 = v0, r_{k+1} = rho * r_k + beta_k + omega_k."""
    beta_arr = np.asarray(beta, dtype=float)
    omega_arr = np.broadcast_to(np.asarray(omega, dtype=float), beta_arr.shape)
    r = np.empty(beta_arr.size + 1, dtype=float)
    r[0] = float(v0)
    for k in range(beta_arr.size):
        r[k + 1] = rho * r[k] + beta_arr[k] + omega_arr[k]
    return r


def _compute_axis_step_ref(
    dt_ctrl: float,
    Ax: np.ndarray,
    Bx: np.ndarray,
    Ag: np.ndarray,
    p_r: float,
    v_r: float,
    a_r: float,
    v_next_r: float,
    a_next_r: float,
) -> tuple[np.ndarray, float]:
    """Compute reference state vector and minimax-style steady feedforward input u_ref along axis."""
    x_r = np.array([p_r, v_r, a_r], dtype=float)
    g_vr = (0.5 * v_r) ** 3
    b = Bx[:, 0]
    rhs = (
        np.array([p_r + dt_ctrl * v_r, v_next_r, a_next_r], dtype=float)
        - Ax @ x_r
        - Ag[:, 0] * g_vr
    )
    u_ref = float(np.clip(np.dot(b, rhs) / max(float(np.dot(b, b)), 1e-12), -3.5, 3.5))
    return x_r, u_ref


def _solve_axis_input_delay_lmi(
    Ax: np.ndarray,
    Bx: np.ndarray,
    Ag: np.ndarray,
    delays: tuple[int, ...],
    rho: float,
    v_max: float = 1.3,
    u_pen: float = 0.10,
) -> dict | None:
    """Solve Input-Delay Switched-Lyapunov LMI with cubic drag slope vertices + control bound."""
    n, m = Ax.shape[0], Bx.shape[1]
    dM = max(delays)
    Nx = n + dM * m
    Ex = np.zeros((Nx, n), dtype=float)
    Ex[:n, :] = np.eye(n)
    F = {j: np.zeros((Nx, m), dtype=float) for j in range(1, dM + 1)}
    for j in range(1, dM + 1):
        F[j][n + (j - 1) * m : n + j * m, :] = np.eye(m)
    Su = sum(F[j] @ F[j - 1].T for j in range(2, dM + 1)) if dM >= 2 else np.zeros((Nx, Nx), dtype=float)
    F1 = F[1] if dM >= 1 else np.zeros((Nx, m), dtype=float)

    slope_max = 3.0 * (0.5**3) * (v_max**2)
    V_Ax = [Ax]
    Av = Ax.copy()
    Av[:, 1] += Ag[:, 0] * slope_max
    V_Ax.append(Av)

    G = cp.Variable((Nx, Nx))
    Y = cp.Variable((m, Nx))
    Wu = cp.Variable((m, m), symmetric=True)
    S = {j: cp.Variable((Nx, Nx), symmetric=True) for j in delays}
    cons = []
    I2 = np.eye(2 * Nx)

    for Av_m in V_Ax:
        baseA = Su + Ex @ Av_m @ Ex.T
        for i in delays:
            Xi = baseA @ G - (F1 + Ex @ Bx) @ Y if i == 0 else (baseA + Ex @ Bx @ F[i].T) @ G - F1 @ Y
            for l in delays:
                cons.append(cp.bmat([[G + G.T - S[i], Xi.T], [Xi, (rho**2) * S[l]]]) >> 1e-7 * I2)

    for l in delays:
        cons.append(cp.bmat([[Wu, Y], [Y.T, G + G.T - S[l]]]) >> 0)

    floor = Ex @ np.eye(n) @ Ex.T + 1e-4 * np.eye(Nx)
    Cs = np.diag([1.0 / 0.15, 1.0 / 0.45, 1.0 / 1.5]) @ Ex.T
    obj = u_pen * cp.trace(Wu)
    for l in delays:
        cons.append(S[l] - floor >> 0)
        obj = obj + cp.trace(Cs @ S[l] @ Cs.T)

    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver="CLARABEL", verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or G.value is None:
        return None

    K = Y.value @ np.linalg.inv(G.value)
    P = {j: 0.5 * (np.linalg.inv(S[j].value) + np.linalg.inv(S[j].value).T) for j in delays}

    # Exact post-solve generalized eigenvalue certification across delay transitions and drag vertices
    rho2 = 0.0
    for Av_m in V_Ax:
        baseA = Su + Ex @ Av_m @ Ex.T
        for i in delays:
            A_cl = baseA - F1 @ K + Ex @ Bx @ (-K if i == 0 else F[i].T)
            for l in delays:
                M = A_cl.T @ P[l] @ A_cl
                rho2 = max(rho2, float(sla.eigh(0.5 * (M + M.T), P[i], eigvals_only=True)[-1]))
    rho_ver = float(math.sqrt(max(rho2, 0.0)))
    if not np.isfinite(rho_ver) or rho_ver >= 1.0:
        return None

    P_stack = np.stack([P[j] for j in delays], axis=0)
    R_stack = np.stack([np.linalg.cholesky(Ex.T @ P[j] @ Ex).T for j in delays], axis=0)
    bx = np.sqrt(np.min([np.diag(Ex.T @ np.linalg.solve(P[j], Ex)) for j in delays], axis=0))
    bu = np.sqrt(np.min([np.diag(K @ np.linalg.solve(P[j], K.T)) for j in delays], axis=0))
    return {
        "K": np.asarray(K, dtype=float),
        "P_stack": P_stack,
        "R_stack": R_stack,
        "Ax": Ax,
        "Bx": Bx,
        "Ag": Ag,
        "bx": np.asarray(bx, dtype=float),
        "bu": np.asarray(bu, dtype=float),
        "rho_ver": rho_ver,
    }


def _collect_mujoco_koopman_data(
    asset_dir: Path, params: CrazyflieParams, dt_ctrl: float = 0.05, n_ep: int = 24, ep_steps: int = 50, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect state-inclusive [p(3), v(3), a_est(3)] transitions from high-fidelity MuJoCo rollouts."""
    rng = np.random.default_rng(seed)
    p_id = CrazyflieParams(
        mass=params.mass,
        gravity=params.gravity,
        motor_tau=params.motor_tau,
        drag_coeff=params.drag_coeff.copy(),
        enable_sensor_noise=False,
    )
    dojo = CrazyflieMuJoCoDojo(asset_dir=asset_dir, params=p_id, seed=seed)
    so3 = SO3AttitudeInnerLoop(p_id, initial_yaw=0.0)
    sub = int(round(dt_ctrl / 0.001))
    hover_thrust = p_id.hover_thrust_total

    X9, U, X9n = [], [], []
    for _ in range(n_ep):
        p0 = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.6, 0.6), rng.uniform(0.8, 1.5)], dtype=float)
        dojo.reset(p0, start_yaw=0.0)
        so3.reset(yaw_des=0.0)
        dojo.data.qvel[dojo.cf2_dof_adr : dojo.cf2_dof_adr + 3] = rng.uniform([-1.0, -1.0, -0.5], [1.0, 1.0, 0.5])
        f_est = hover_thrust
        u = np.zeros(3, dtype=float)
        for k in range(ep_steps):
            if k % 2 == 0:
                u = rng.uniform([-2.5, -2.5, -2.0], [2.5, 2.5, 2.5])
            xe0 = dojo.get_true_state13()
            if xe0[2] < 0.35 and u[2] < 1.5:
                u[2] = 2.0
            a0 = quat_to_z_axis(xe0[6:10]) * (f_est / p_id.mass) - np.array([0.0, 0.0, p_id.gravity])
            xk = np.concatenate([xe0[0:6], a0])
            thrust = hover_thrust
            torque = np.zeros(3, dtype=float)
            for s in range(sub):
                if s % 2 == 0:
                    thrust, torque = so3.compute_wrench(u, dojo.get_true_state13(), dt_att=0.002)
                f_est += (0.001 / p_id.motor_tau) * (thrust - f_est)
                dojo.step_physics_1khz(thrust, torque)
            xe1 = dojo.get_true_state13()
            a1 = quat_to_z_axis(xe1[6:10]) * (f_est / p_id.mass) - np.array([0.0, 0.0, p_id.gravity])
            xn = np.concatenate([xe1[0:6], a1])
            if k >= 3:
                X9.append(xk)
                U.append(u.copy())
                X9n.append(xn)
    return np.array(X9, dtype=float), np.array(U, dtype=float), np.array(X9n, dtype=float)


def _rollout_conformal_eval(
    axes: list[dict],
    params: CrazyflieParams,
    asset_dir: Path,
    dt_ctrl: float,
    delays: tuple[int, ...],
    horizon_steps: int,
    n_rollouts: int,
    seed_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run closed-loop MuJoCo calibration/evaluation rollouts with noise, crosswind, and random delays."""
    dojo = CrazyflieMuJoCoDojo(asset_dir=asset_dir, params=params, seed=seed_offset)
    so3 = SO3AttitudeInnerLoop(params, initial_yaw=0.0)
    dM = max(delays)
    sub = int(round(dt_ctrl / 0.001))
    T_cal = 40
    H = horizon_steps

    traj_peak_omegas = []
    step_omegas = []
    pos_errs = []

    for b in range(n_rollouts):
        rng = np.random.default_rng(seed_offset + b)
        p0 = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-0.8, 0.8), rng.uniform(0.7, 1.4)], dtype=float)
        yaw0 = float(rng.uniform(-0.2, 0.2))
        dojo.reset(p0, start_yaw=yaw0)
        so3.reset(yaw_des=yaw0)

        p_tgt = p0 + np.array([rng.uniform(0.5, 1.8), rng.uniform(-0.8, 0.8), rng.uniform(-0.2, 0.25)], dtype=float)
        p_tgt[2] = float(np.clip(p_tgt[2], 0.45, 1.55))
        f_est = params.hover_thrust_total
        u_hist = [np.zeros(3, dtype=float) for _ in range(dM + 2)]
        u_sent = [np.zeros(3, dtype=float) for _ in range(dM + 2)]
        wind_acc = rng.normal(0.0, [0.18, 0.18, 0.08], size=3)

        traj_x = []
        traj_u = []
        traj_pred = None
        for k in range(T_cal):
            xe0 = dojo.get_estimated_state13()
            a_est = quat_to_z_axis(xe0[6:10]) * (f_est / params.mass) - np.array([0.0, 0.0, params.gravity])
            xk = np.concatenate([xe0[0:6], a_est])

            err_p = p_tgt - xe0[0:3]
            dist = float(np.linalg.norm(err_p))
            dir_p = err_p / max(dist, 1e-6)
            v_ref = dir_p * min(1.05, 1.3 * dist)
            p_ref = p_tgt if dist < 0.7 else xe0[0:3] + dir_p * 0.7

            u_k = np.zeros(3, dtype=float)
            for ax_i in range(3):
                ax = axes[ax_i]
                x_a = np.array([xk[ax_i], xk[3 + ax_i], xk[6 + ax_i]])
                x_r = np.array([p_ref[ax_i], v_ref[ax_i], 0.0])
                uh = [u_hist[-1 - j][ax_i] for j in range(dM)]
                th_e = np.concatenate([x_a - x_r, uh]) if dM > 0 else (x_a - x_r)
                u_k[ax_i] = float(-ax["K"][0] @ th_e)
            u_k = np.clip(u_k, [-4.8, -4.8, -3.5], [4.8, 4.8, 5.5])

            if k == 10:
                pred_p = [xk[0:3].copy()]
                st_a = [np.array([xk[i], xk[3 + i], xk[6 + i]]) for i in range(3)]
                uh_a = [[u_hist[-1 - j][i] for j in range(dM)] for i in range(3)]
                for _ in range(H):
                    pos_cur = np.array([st_a[i][0] for i in range(3)])
                    ep = p_tgt - pos_cur
                    ds = float(np.linalg.norm(ep))
                    dp = ep / max(ds, 1e-6)
                    vr = dp * min(1.05, 1.3 * ds)
                    pr = p_tgt if ds < 0.7 else pos_cur + dp * 0.7
                    for ax_i in range(3):
                        ax = axes[ax_i]
                        xr = np.array([pr[ax_i], vr[ax_i], 0.0])
                        th_e = np.concatenate([st_a[ax_i] - xr, uh_a[ax_i]]) if dM > 0 else (st_a[ax_i] - xr)
                        uc = float(np.clip(-ax["K"][0] @ th_e, -4.8 if ax_i < 2 else -3.5, 4.8 if ax_i < 2 else 5.5))
                        u_eff = uc if len(delays) == 1 else uh_a[ax_i][0]
                        g_v = (0.5 * st_a[ax_i][1]) ** 3
                        st_a[ax_i] = ax["Ax"] @ st_a[ax_i] + ax["Ag"][:, 0] * g_v + ax["Bx"][:, 0] * u_eff
                        if dM > 0:
                            uh_a[ax_i] = [uc] + uh_a[ax_i][:-1]
                    pred_p.append(np.array([st_a[i][0] for i in range(3)]))
                traj_pred = np.array(pred_p, dtype=float)

            traj_x.append(xk.copy())
            traj_u.append(u_k.copy())
            u_hist.append(u_k.copy())
            u_sent.append(u_k.copy())

            dk = int(rng.choice(delays))
            u_app = u_sent[-1 - dk].copy()
            thrust = params.hover_thrust_total
            torque = np.zeros(3, dtype=float)
            for s in range(sub):
                if s % 2 == 0:
                    thrust, torque = so3.compute_wrench(u_app, dojo.get_estimated_state13(), dt_att=0.002)
                dojo.data.xfrc_applied[dojo.cf2_body_id, :3] = params.mass * wind_acc
                f_est += (0.001 / params.motor_tau) * (thrust - f_est)
                dojo.step_physics_1khz(thrust, torque)
            dojo.data.xfrc_applied[dojo.cf2_body_id, :3] = 0.0

        traj_x_arr = np.array(traj_x, dtype=float)
        traj_u_arr = np.array(traj_u, dtype=float)
        om_traj = []
        for k in range(dM, T_cal - 1):
            om_ax = []
            for ax_i in range(3):
                ax = axes[ax_i]
                xk_a = np.array([traj_x_arr[k, ax_i], traj_x_arr[k, 3 + ax_i], traj_x_arr[k, 6 + ax_i]])
                xn_a = np.array([traj_x_arr[k + 1, ax_i], traj_x_arr[k + 1, 3 + ax_i], traj_x_arr[k + 1, 6 + ax_i]])
                base = xn_a - ax["Ax"] @ xk_a - ax["Ag"][:, 0] * ((0.5 * xk_a[1]) ** 3)
                om_j = [
                    max(float(np.linalg.norm(R @ (base - ax["Bx"][:, 0] * traj_u_arr[k - j, ax_i]))) for R in ax["R_stack"])
                    for j in delays
                ]
                om_ax.append(min(om_j))
            om_val = float(np.linalg.norm(om_ax))
            om_traj.append(om_val)
            step_omegas.append(om_val)
        traj_peak_omegas.append(float(np.percentile(om_traj, 95)))
        pos_errs.append(np.abs(traj_x_arr[10 : 10 + H + 1, 0:3] - traj_pred))

    return np.array(pos_errs, dtype=float), np.array(traj_peak_omegas, dtype=float), np.array(step_omegas, dtype=float)


@dataclass
class KCDModelBundle:
    """Certified Koopman Conformal Delay bundle (models, LMI gains, Lyapunov matrices, conformal quantiles)."""

    axes: list[dict]
    dt_ctrl: float
    delays: tuple[int, ...]
    rho: float
    delta: float
    horizon_steps: int
    q_omega_traj: float
    q_omega_step: float
    q_tube: float
    sigma_h: np.ndarray
    heldout_coverage: float


def _cache_signature(params: CrazyflieParams, dt_ctrl: float, delays: tuple[int, ...], rho: float, delta: float, H: int) -> str:
    payload = (
        f"v2|{params.mass:.6f}|{params.motor_tau:.6f}|{params.drag_coeff.tolist()}|"
        f"{dt_ctrl:.4f}|{delays}|{rho:.4f}|{delta:.4f}|{H}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def identify_and_synthesize_kcd(
    asset_dir: Path,
    params: CrazyflieParams | None = None,
    dt_ctrl: float = 0.05,
    delays: tuple[int, ...] = (0, 1, 2),
    rho: float = 0.92,
    delta: float = 0.10,
    horizon_steps: int = 12,
    u_pen: float = 0.10,
    n_cal: int = 24,
    force_recompute: bool = False,
) -> KCDModelBundle:
    """Load cached certified KCD bundle or identify from MuJoCo, solve LMIs, and calibrate conformal bounds."""
    p = params or CrazyflieParams()
    delays_t = tuple(sorted({int(d) for d in delays}))
    sig = _cache_signature(p, dt_ctrl, delays_t, rho, delta, horizon_steps)
    cache_path = asset_dir / "kcd_mujoco_cache.npz"

    if (not force_recompute) and cache_path.exists():
        try:
            d = np.load(cache_path, allow_pickle=False)
            if str(d["signature"].item()) == sig:
                axes = []
                for ax_i in range(3):
                    axes.append(
                        {
                            "K": np.array(d[f"K_{ax_i}"], dtype=float),
                            "P_stack": np.array(d[f"P_{ax_i}"], dtype=float),
                            "R_stack": np.array(d[f"R_{ax_i}"], dtype=float),
                            "Ax": np.array(d[f"Ax_{ax_i}"], dtype=float),
                            "Bx": np.array(d[f"Bx_{ax_i}"], dtype=float),
                            "Ag": np.array(d[f"Ag_{ax_i}"], dtype=float),
                            "bx": np.array(d[f"bx_{ax_i}"], dtype=float),
                            "bu": np.array(d[f"bu_{ax_i}"], dtype=float),
                            "rho_ver": float(d[f"rho_{ax_i}"].item()),
                        }
                    )
                return KCDModelBundle(
                    axes=axes,
                    dt_ctrl=float(d["dt_ctrl"].item()),
                    delays=tuple(int(x) for x in d["delays"]),
                    rho=float(d["rho"].item()),
                    delta=float(d["delta"].item()),
                    horizon_steps=int(d["horizon_steps"].item()),
                    q_omega_traj=float(d["q_omega_traj"].item()),
                    q_omega_step=float(d["q_omega_step"].item()),
                    q_tube=float(d["q_tube"].item()),
                    sigma_h=np.array(d["sigma_h"], dtype=float),
                    heldout_coverage=float(d["heldout_coverage"].item()),
                )
        except Exception:
            pass

    X9, U, X9n = _collect_mujoco_koopman_data(asset_dir=asset_dir, params=p, dt_ctrl=dt_ctrl)
    axes: list[dict] = []
    for ax_i in range(3):
        pk, vk, ak = X9[:, ax_i], X9[:, 3 + ax_i], X9[:, 6 + ax_i]
        pn, vn, an = X9n[:, ax_i], X9n[:, 3 + ax_i], X9n[:, 6 + ax_i]
        u = U[:, ax_i : ax_i + 1]
        g = ((0.5 * vk) ** 3)[:, None]
        gn = ((0.5 * vn) ** 3)[:, None]
        reg_M = np.diag([1e-2, 1e-2, 0.5, 1e-2])
        R = np.column_stack([vk, ak, g, u])
        M_dp = np.linalg.solve(R.T @ R + reg_M, R.T @ (pn - pk)[:, None]).T
        M_va = np.linalg.solve(R.T @ R + reg_M, R.T @ np.column_stack([vn, an, gn])).T

        Ax = np.eye(3, dtype=float)
        Ax[0, 1:] = M_dp[0, :2]
        Ax[1:, 1:] = M_va[:2, :2]
        Bx = np.vstack([M_dp[:, 3:4], M_va[:2, 3:4]])
        Ag = np.array([[0.0], [float(M_va[0, 2])], [0.0]], dtype=float)

        solved = None
        for rho_try in [rho, min(0.95, rho + 0.02), min(0.97, rho + 0.04)]:
            solved = _solve_axis_input_delay_lmi(Ax, Bx, Ag, delays_t, rho=rho_try, u_pen=u_pen)
            if solved is not None:
                break
        if solved is None:
            raise RuntimeError(f"Clarabel Switched-Lyapunov LMI failed on axis {ax_i} for delays={delays_t}")
        axes.append(solved)

    rho_eff = max(ax["rho_ver"] for ax in axes)

    # Split-conformal calibration + held-out trajectory coverage verification
    cal_errs, traj_omegas, step_omegas = _rollout_conformal_eval(
        axes, p, asset_dir, dt_ctrl, delays_t, horizon_steps, n_cal, seed_offset=1000
    )
    sigma_h = np.maximum(
        0.025, np.std(cal_errs, axis=0) + 0.02 * (np.arange(horizon_steps + 1)[:, None] / max(1, horizon_steps))
    )
    scores = np.max(cal_errs / sigma_h[None, :, :], axis=(1, 2))
    q_tube = conformal_quantile(scores, delta=delta)
    q_omega_traj = conformal_quantile(traj_omegas, delta=delta)
    q_omega_step = conformal_quantile(step_omegas, delta=delta)

    eval_errs, _, _ = _rollout_conformal_eval(
        axes, p, asset_dir, dt_ctrl, delays_t, horizon_steps, n_cal, seed_offset=5000
    )
    heldout_cov = float(np.mean(np.all(eval_errs <= (q_tube * sigma_h)[None, :, :], axis=(1, 2))))

    save_dict: dict[str, object] = {
        "signature": np.array(sig),
        "dt_ctrl": np.array(dt_ctrl),
        "delays": np.array(delays_t, dtype=np.int32),
        "rho": np.array(rho_eff),
        "delta": np.array(delta),
        "horizon_steps": np.array(horizon_steps, dtype=np.int32),
        "q_omega_traj": np.array(q_omega_traj),
        "q_omega_step": np.array(q_omega_step),
        "q_tube": np.array(q_tube),
        "sigma_h": sigma_h,
        "heldout_coverage": np.array(heldout_cov),
    }
    for ax_i, ax in enumerate(axes):
        save_dict[f"K_{ax_i}"] = ax["K"]
        save_dict[f"P_{ax_i}"] = ax["P_stack"]
        save_dict[f"R_{ax_i}"] = ax["R_stack"]
        save_dict[f"Ax_{ax_i}"] = ax["Ax"]
        save_dict[f"Bx_{ax_i}"] = ax["Bx"]
        save_dict[f"Ag_{ax_i}"] = ax["Ag"]
        save_dict[f"bx_{ax_i}"] = ax["bx"]
        save_dict[f"bu_{ax_i}"] = ax["bu"]
        save_dict[f"rho_{ax_i}"] = np.array(ax["rho_ver"])

    asset_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **save_dict)

    return KCDModelBundle(
        axes=axes,
        dt_ctrl=dt_ctrl,
        delays=delays_t,
        rho=rho_eff,
        delta=delta,
        horizon_steps=horizon_steps,
        q_omega_traj=q_omega_traj,
        q_omega_step=q_omega_step,
        q_tube=q_tube,
        sigma_h=sigma_h,
        heldout_coverage=heldout_cov,
    )


class KoopmanConformalController:
    """20 Hz Data-Driven Koopman Input-Delay LMI Controller + Online ACI Safety Tube + 500 Hz SO(3) Loop."""

    def __init__(
        self,
        bundle: KCDModelBundle,
        params: CrazyflieParams | None = None,
        aci_eta: float = 0.14,
        initial_yaw: float = 0.40,
    ) -> None:
        self.b = bundle
        self.p = params or CrazyflieParams()
        self._so3 = SO3AttitudeInnerLoop(self.p, initial_yaw=initial_yaw)
        self.dM = max(bundle.delays)
        self.H = bundle.horizon_steps
        self.dt = bundle.dt_ctrl
        self.aci_eta = float(aci_eta)

        self.reset(yaw_des=initial_yaw)

    @property
    def yaw_des(self) -> float:
        return self._so3.yaw_des

    @yaw_des.setter
    def yaw_des(self, val: float) -> None:
        self._so3.yaw_des = float(val)

    def reset(self, yaw_des: float = 0.40) -> None:
        self._so3.reset(yaw_des=yaw_des)
        self.f_est = self.p.hover_thrust_total
        self.u_hist: list[np.ndarray] = [np.zeros(3, dtype=float) for _ in range(max(1, self.dM) + 2)]
        self.last_acc_opt = np.zeros(3, dtype=float)
        self.last_cmd_sent = np.zeros(3, dtype=float)
        self.last_solve_ms = 0.0
        self.last_pred_pos = np.zeros((self.H + 1, 3), dtype=float)
        self.last_tube_hw = np.tile(self.b.q_tube * self.b.sigma_h[0], (self.H + 1, 1))
        self.conformal_margin_m = 0.0
        self.q_aci = 1.0
        self.last_omega = 0.0
        self.last_inferred_delay = 0
        self.aci_exceed_count = 0
        self.aci_steps = 0
        self._prev_xk: np.ndarray | None = None

    def update_motor_thrust_estimate(self, thrust_si: float, dt_sim: float = 0.001) -> None:
        """Causal onboard motor force filter driven strictly by commanded SO(3) thrust."""
        self.f_est += (dt_sim / self.p.motor_tau) * (float(thrust_si) - self.f_est)

    def solve_step(
        self,
        sim_t: float,
        x_est13: np.ndarray,
        mppi_pos: np.ndarray,
        mppi_vel: np.ndarray,
        goal_xyz: np.ndarray,
    ) -> np.ndarray:
        """Compute delay-robust Koopman LMI control action and online ACI reachable safety tube."""
        del sim_t
        t0 = time.perf_counter()

        a_est = quat_to_z_axis(x_est13[6:10]) * (self.f_est / self.p.mass) - np.array(
            [0.0, 0.0, self.p.gravity], dtype=float
        )
        xk = np.concatenate([x_est13[0:6], a_est])

        # 1) Label-free 1-step Lyapunov residual + online ACI update (Eq. conformal.aci)
        if self._prev_xk is not None:
            om_ax = []
            delay_votes = []
            for ax_i in range(3):
                ax = self.b.axes[ax_i]
                xk_a = np.array([self._prev_xk[ax_i], self._prev_xk[3 + ax_i], self._prev_xk[6 + ax_i]])
                xn_a = np.array([xk[ax_i], xk[3 + ax_i], xk[6 + ax_i]])
                base = xn_a - ax["Ax"] @ xk_a - ax["Ag"][:, 0] * ((0.5 * xk_a[1]) ** 3)
                om_j = [
                    max(
                        float(np.linalg.norm(R @ (base - ax["Bx"][:, 0] * self.u_hist[-1 - j][ax_i])))
                        for R in ax["R_stack"]
                    )
                    for j in self.b.delays
                ]
                j_best = int(np.argmin(om_j))
                delay_votes.append(self.b.delays[j_best])
                om_ax.append(om_j[j_best])
            self.last_omega = float(np.linalg.norm(om_ax))
            self.last_inferred_delay = int(np.median(delay_votes))
            s_k = self.last_omega / max(self.b.q_omega_step, 1e-6)
            err_ind = 1.0 if s_k > self.q_aci else 0.0
            self.q_aci = float(np.clip(self.q_aci + self.aci_eta * (err_ind - self.b.delta), 0.65, 2.30))
            self.aci_exceed_count += int(err_ind)
            self.aci_steps += 1

        # 2) Build reference trajectory along MPPI horizon interpolated to KCD dt_ctrl
        n_m = max(1, len(mppi_pos) - 1)
        idx_target = min(n_m, 1)
        p_ref = mppi_pos[idx_target]
        v_ref = mppi_vel[idx_target]
        idx_next = min(n_m, 2)
        dt_mppi = 0.08
        a_ref = np.clip((mppi_vel[idx_next] - mppi_vel[0]) / max(2.0 * dt_mppi, 1e-3), -2.5, 2.5)

        # 3) Switched-Lyapunov delayed feedback u_k = u_ref - K (theta_k - theta_ref)
        u_k = np.zeros(3, dtype=float)
        u_refs = np.zeros(3, dtype=float)
        for ax_i in range(3):
            ax = self.b.axes[ax_i]
            x_a = np.array([xk[ax_i], xk[3 + ax_i], xk[6 + ax_i]])
            x_r, u_ref_i = _compute_axis_step_ref(
                self.dt, ax["Ax"], ax["Bx"], ax["Ag"],
                float(p_ref[ax_i]), float(v_ref[ax_i]), float(a_ref[ax_i]),
                float(v_ref[ax_i] + self.dt * a_ref[ax_i]), float(a_ref[ax_i]),
            )
            u_refs[ax_i] = u_ref_i
            uh = [self.u_hist[-1 - j][ax_i] - u_ref_i for j in range(self.dM)]
            th_e = np.concatenate([x_a - x_r, uh]) if self.dM > 0 else (x_a - x_r)
            u_k[ax_i] = float(u_ref_i - ax["K"][0] @ th_e)
        u_k = np.clip(u_k, [-4.8, -4.8, -3.5], [4.8, 4.8, 5.5])

        # 4) Roll forward nominal Koopman horizon & compute Switched-Lyapunov + ACI conformal tube
        pred_pos = [xk[0:3].copy()]
        st_a = [np.array([xk[i], xk[3 + i], xk[6 + i]]) for i in range(3)]
        uh_a = [[self.u_hist[-1 - j][i] for j in range(self.dM)] for i in range(3)]
        t_mppi_grid = np.arange(len(mppi_pos), dtype=float) * dt_mppi

        for h in range(self.H):
            t_q = (h + 1) * self.dt
            pr_h = np.array([np.interp(t_q, t_mppi_grid, mppi_pos[:, c]) for c in range(3)], dtype=float)
            vr_h = np.array([np.interp(t_q, t_mppi_grid, mppi_vel[:, c]) for c in range(3)], dtype=float)
            t_qn = (h + 2) * self.dt
            vr_hn = np.array([np.interp(t_qn, t_mppi_grid, mppi_vel[:, c]) for c in range(3)], dtype=float)
            ar_h = np.clip((vr_hn - vr_h) / self.dt, -2.5, 2.5)
            for ax_i in range(3):
                ax = self.b.axes[ax_i]
                xr_h, ur_h = _compute_axis_step_ref(
                    self.dt, ax["Ax"], ax["Bx"], ax["Ag"],
                    float(pr_h[ax_i]), float(vr_h[ax_i]), float(ar_h[ax_i]),
                    float(vr_hn[ax_i]), float(ar_h[ax_i]),
                )
                uh_rel = [uh_a[ax_i][j] - ur_h for j in range(self.dM)]
                th_e = np.concatenate([st_a[ax_i] - xr_h, uh_rel]) if self.dM > 0 else (st_a[ax_i] - xr_h)
                uc = float(np.clip(ur_h - ax["K"][0] @ th_e, -4.8 if ax_i < 2 else -3.5, 4.8 if ax_i < 2 else 5.5))
                u_eff = uc if len(self.b.delays) == 1 else uh_a[ax_i][0]
                g_v = (0.5 * st_a[ax_i][1]) ** 3
                st_a[ax_i] = ax["Ax"] @ st_a[ax_i] + ax["Ag"][:, 0] * g_v + ax["Bx"][:, 0] * u_eff
                if self.dM > 0:
                    uh_a[ax_i] = [uc] + uh_a[ax_i][:-1]
            pred_pos.append(np.array([st_a[i][0] for i in range(3)], dtype=float))

        self.last_pred_pos = np.array(pred_pos, dtype=float)

        # Combine calibrated conformal horizon tube with live ACI multiplier + local residual inflation
        base_tube = self.b.q_tube * self.b.sigma_h
        dyn_scale = 0.65 * self.q_aci + 0.35 * max(0.85, 1.0 + 3.0 * (self.last_omega - self.b.q_omega_step))
        self.last_tube_hw = np.clip(base_tube * dyn_scale, 0.038, 0.28)
        self.conformal_margin_m = float(np.clip(np.mean(self.last_tube_hw[1:4, :2]) - 0.048, 0.0, 0.065))

        # Smooth yaw tracking along planned path
        look_xy = mppi_pos[min(len(mppi_pos) - 1, 4), 0:2]
        self._so3.update_yaw_target(x_est13[0:2], look_xy, goal_xyz[0:2], max_step_rad=0.06)

        self._prev_xk = xk.copy()
        self.u_hist.append(u_k.copy())
        if len(self.u_hist) > max(8, self.dM + 4):
            self.u_hist.pop(0)
        self.last_cmd_sent = u_k.copy()
        self.last_acc_opt = u_k.copy()
        self.last_solve_ms = (time.perf_counter() - t0) * 1000.0
        return u_k

    def compute_500hz_attitude_wrench(self, x_est13: np.ndarray, dt_att: float = 0.002) -> tuple[float, np.ndarray]:
        """500 Hz firmware SO(3) attitude/rate control tracking latest received delayed packet."""
        return self._so3.compute_wrench(self.last_acc_opt, x_est13, dt_att=dt_att)


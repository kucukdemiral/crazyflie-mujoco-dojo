"""Run the full MuJoCo 3.10 Crazyflie 2.1+ 'Reality vs. What the Crazyflie Knows' Simulation & Render."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_VENV_DIR = Path(__file__).resolve().parent / ".venv"
_VENV_PY = _VENV_DIR / "bin" / "python"
if (
    _VENV_PY.exists()
    and Path(sys.prefix).resolve() != _VENV_DIR.resolve()
    and os.environ.get("_BITCRAZE_VENV_REEXEC") != "1"
):
    os.environ["_BITCRAZE_VENV_REEXEC"] = "1"
    os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

import argparse
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from crazyflie_mpc.params import CrazyflieParams
from crazyflie_dojo.koopman_conformal import KoopmanConformalController, identify_and_synthesize_kcd
from crazyflie_dojo.mujoco_world import CrazyflieMuJoCoDojo, SensorScan
from crazyflie_dojo.perception_planning import (
    ConvexMPC100Hz,
    DynamicAStarPlanner,
    MPPILocalPlanner,
    VoxelElevationGrid4cm,
)
from crazyflie_dojo.renderer_split import SplitScreenDojoRenderer, encode_mp4_and_gif


def save_dojo_summary_plot(
    out_path: Path,
    grid: VoxelElevationGrid4cm,
    t_arr: np.ndarray,
    pos_arr: np.ndarray,
    vel_arr: np.ndarray,
    thrusts_arr: np.ndarray,
    vbat_arr: np.ndarray,
    known_arr: np.ndarray,
    mpc_ms_arr: np.ndarray,
    initial_path: np.ndarray,
    replanned_path: np.ndarray,
    crate_xy: tuple[float, float],
    replan_events: list,
    params: CrazyflieParams,
    ctrl_label: str = "20 Hz KCD-LMI",
    q_aci_arr: np.ndarray | None = None,
    delay_ms_arr: np.ndarray | None = None,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#f8fafc",
            "grid.color": "#1e293b",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), dpi=140)
    fig.suptitle(
        f"Crazyflie 2.1+ MuJoCo Flight Dojo — 360° LiDAR + Dual Depth → 4 cm Grid + Dynamic A* + MPPI + {ctrl_label}",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )

    # (0, 0) Top-down 4 cm Discovered Grid Map + Pre/Post-Crate A* Routes + Flown Trajectory
    ax = axes[0, 0]
    disp = np.full((grid.nx, grid.ny, 3), [0.05, 0.09, 0.15], dtype=float)
    occ = grid.occupied_mask
    free_k = grid.known & (~occ)
    elev_norm = np.clip(grid.elev_ground / 0.08, 0.0, 1.0)
    disp[free_k, 0] = 0.16 + 0.18 * elev_norm[free_k]
    disp[free_k, 1] = 0.44 + 0.22 * elev_norm[free_k]
    disp[free_k, 2] = 0.52 + 0.20 * elev_norm[free_k]

    obs_norm = np.clip((grid.obs_top - 0.20) / 0.75, 0.0, 1.0)
    disp[occ, 0] = 0.92 + 0.06 * obs_norm[occ]
    disp[occ, 1] = 0.50 - 0.28 * obs_norm[occ]
    disp[occ, 2] = 0.30 - 0.12 * obs_norm[occ]

    ax.imshow(
        np.transpose(disp, (1, 0, 2)),
        origin="lower",
        extent=[grid.xmin, grid.xmax, grid.ymin, grid.ymax],
        aspect="equal",
    )
    if len(initial_path) > 0:
        ax.plot(
            initial_path[:, 0], initial_path[:, 1],
            "--", color="#cbd5e1", lw=1.6, alpha=0.85, label="Initial A* Route (Pre-Crate)",
        )
    if len(replanned_path) > 0:
        ax.plot(
            replanned_path[:, 0], replanned_path[:, 1],
            "-.", color="#38bdf8", lw=2.0, label="Replanned A* Route (Post-Crate)",
        )
    ax.plot(pos_arr[:, 0], pos_arr[:, 1], "-", color="#4ade80", lw=2.5, label="MuJoCo Crazyflie 2.1+ Path")
    ax.scatter([pos_arr[0, 0]], [pos_arr[0, 1]], c="#38bdf8", s=65, zorder=5, label="Start Pad")
    ax.scatter([1.85], [0.72], c="#22c55e", marker="*", s=130, zorder=5, label="Goal Pad")
    ax.annotate(
        "Dropped Crate\n(Dynamic Replan!)",
        xy=crate_xy,
        xytext=(crate_xy[0] - 0.95, crate_xy[1] + 0.58),
        color="#fecaca",
        fontsize=8.5,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#f87171", lw=1.5),
    )
    ax.set_title("Discovered 4 cm Grid Map & Dynamic Crate Detour")
    ax.set_xlabel("World X [m]")
    ax.set_ylabel("World Y [m]")
    ax.legend(loc="lower right", fontsize=7.8, facecolor="#0f172a")

    # (0, 1) Map Discovery & A* Replan Timings
    ax = axes[0, 1]
    ax.plot(t_arr, known_arr, color="#38bdf8", lw=2.2, label="Scanned 4 cm Grid Cells")
    ax.set_ylabel("Discovered 4 cm Cells", color="#38bdf8")
    ax.set_xlabel("Time [s]")
    ax.grid(True, alpha=0.4)
    ax2 = ax.twinx()
    ev_t = [e.t for e in replan_events]
    ev_ms = [e.solve_ms for e in replan_events]
    ax2.stem(ev_t, ev_ms, linefmt="#fb7185", markerfmt="o", basefmt=" ")
    ax2.set_ylabel("A* Replan Latency [ms]", color="#fb7185")
    ax2.set_ylim(0, max(25.0, max(ev_ms) * 1.35))
    ax.set_title("Real-Time 4 cm Mapping Coverage & A* Replan Latency")

    # (1, 0) 3D Velocity + Controller Solve Time & Online ACI Safety Scale / Packet Delay
    ax = axes[1, 0]
    speed = np.linalg.norm(vel_arr, axis=1)
    ax.plot(t_arr, vel_arr[:, 0], color="#38bdf8", lw=1.4, label="v_x [m/s]")
    ax.plot(t_arr, vel_arr[:, 1], color="#a3e635", lw=1.4, label="v_y [m/s]")
    ax.plot(t_arr, speed, "--", color="#facc15", lw=1.6, label="|v| Speed [m/s]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Velocity [m/s]")
    if q_aci_arr is not None and len(q_aci_arr) == len(t_arr):
        ax_q = ax.twinx()
        ax_q.plot(t_arr, q_aci_arr, color="#fb923c", lw=1.6, alpha=0.9, label="ACI q_k")
        if delay_ms_arr is not None:
            ax_q.step(t_arr, delay_ms_arr / 100.0, where="post", color="#e879f9", lw=1.0, alpha=0.55, label="Delay d_k/100ms")
        ax_q.set_ylabel("ACI q_k  /  Delay (×100 ms)", color="#fb923c")
        ax_q.set_ylim(0.0, max(1.6, float(np.max(q_aci_arr)) * 1.2))
        ax.set_title(f"3D Flight Velocities · {ctrl_label} ({np.mean(mpc_ms_arr):.2f} ms) · ACI Tube & Delays")
    else:
        ax.set_title(f"3D Flight Velocities  |  {ctrl_label} Mean = {np.mean(mpc_ms_arr):.2f} ms")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.0, facecolor="#0f172a")

    # (1, 1) Firmware Per-Rotor Thrusts & LiPo Sag
    ax = axes[1, 1]
    for m_i, col in enumerate(["#22d3ee", "#f472b6", "#fb923c", "#a3e635"]):
        ax.plot(t_arr, 1000.0 * thrusts_arr[:, m_i], color=col, lw=1.4, label=f"M{m_i+1} [mN]")
    ax.axhline(1000.0 * params.thrust_max, color="#ef4444", ls="--", lw=1.2, label="THRUST_MAX (120 mN)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Rotor Thrust [mN]")
    ax.set_ylim(0, 132)
    ax.grid(True, alpha=0.4)
    ax.legend(loc="lower right", ncol=2, fontsize=7.8, facecolor="#0f172a")
    ax_v = ax.twinx()
    ax_v.plot(t_arr, vbat_arr, color="#facc15", lw=1.5, alpha=0.75)
    ax_v.set_ylabel("1S LiPo V_bat [V]", color="#facc15")
    ax_v.set_ylim(3.5, 4.25)
    ax.set_title("Crazyflie 2.1+ Rotor Thrusts & Cardano Battery Compensation")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def run_dojo(
    render_video: bool = True,
    duration_s: float = 9.0,
    controller: str = "kcd",
    delay_steps: tuple[int, ...] = (0, 1, 2),
) -> dict:
    root = Path(__file__).resolve().parent
    asset_dir = root / "crazyflie_dojo" / "assets"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    use_kcd = controller.lower() == "kcd"
    delay_tuple = tuple(sorted({int(d) for d in delay_steps})) or (0,)

    params = CrazyflieParams()
    dojo = CrazyflieMuJoCoDojo(
        asset_dir=asset_dir,
        params=params,
        seed=42,
        delay_steps=delay_tuple,
        delay_switch_prob=0.25 if len(delay_tuple) > 1 else 0.0,
        dt_outer_ms=50.0 if use_kcd else 10.0,
    )
    grid = VoxelElevationGrid4cm()
    planner = DynamicAStarPlanner(grid)
    mppi = MPPILocalPlanner(grid)
    bundle = None
    if use_kcd:
        bundle = identify_and_synthesize_kcd(
            asset_dir=asset_dir,
            params=params,
            dt_ctrl=0.05,
            delays=delay_tuple,
        )
        ctrl: KoopmanConformalController | ConvexMPC100Hz = KoopmanConformalController(
            bundle, params=params, initial_yaw=0.38
        )
        ctrl_label = f"20Hz KCD LMI (rho={bundle.rho:.2f})"
        hud_ctrl_tag = "KCD LMI"
    else:
        ctrl = ConvexMPC100Hz(params)
        ctrl_label = "100Hz OSQP MPC"
        hud_ctrl_tag = "100Hz MPC"

    start_xyz = np.array([-1.85, -0.78, 0.055], dtype=float)
    goal_xyz = np.array([1.85, 0.72, 0.48], dtype=float)
    dojo.reset(start_xyz, start_yaw=0.38)
    grid.seed_launch_pad(start_xyz[:2])

    scan: SensorScan = dojo.scan_lidar_and_depth()
    grid.integrate_scan(scan)
    astar_path = planner.plan(start_xyz, goal_xyz, 0.0, reason="INITIAL ROUTE")
    initial_path_saved = astar_path.copy()
    replanned_crate_path = astar_path.copy()
    mppi_pos, mppi_vel, mppi_rollouts = mppi.compute_local_reference(start_xyz, np.zeros(3), astar_path, goal_xyz)

    renderer = SplitScreenDojoRenderer(dojo.model, panel_size=640) if render_video else None

    n_steps = int(round(duration_s * 1000))
    fps = 25
    frame_div = 1000 // fps  # 40 ms -> 25 fps

    thrust_cmd = params.hover_thrust_total
    torque_cmd = np.zeros(3, dtype=float)

    crate_triggered = False
    crate_drop_t = -1.0
    crate_replan_t = -1.0
    crate_replan_ms = 0.0
    crate_xy = (0.38, 0.70)

    frames_rgb: list[np.ndarray] = []
    t_log, pos_log, quat_log, vel_log = [], [], [], []
    thrust_log, vbat_log, known_log, mpc_ms_log = [], [], [], []
    q_aci_log, delay_ms_log, tube_hw_log = [], [], []
    crate_pos_log, astar_log, mpc_hor_log, beams_log = [], [], [], []
    grid_snapshots = []

    for step in range(n_steps + 1):
        t = step * 0.001
        x_true = dojo.get_true_state13()
        x_est = dojo.get_estimated_state13()

        # Trigger dynamic wooden crate drop onto active route ~0.95m ahead of flying Crazyflie
        if not crate_triggered and x_true[0] > -0.55:
            dists_p = np.linalg.norm(planner.active_path_3d[:, :2] - x_true[:2], axis=1)
            idx_near = int(np.argmin(dists_p))
            rem = planner.active_path_3d[idx_near:]
            d_ahead = np.linalg.norm(rem[:, :2] - x_true[:2], axis=1)
            idx_drop = int(np.argmin(np.abs(d_ahead - 0.95)))
            crate_xy = (float(rem[idx_drop, 0]), float(rem[idx_drop, 1]))
            dojo.trigger_crate_drop(drop_xy=crate_xy)
            crate_triggered = True
            crate_drop_t = t
            print(f"[t={t:4.2f}s] Surprise 4.5 kg wooden crate dropped onto active path at ({crate_xy[0]:.2f}, {crate_xy[1]:.2f})!")

        # 20 Hz Onboard 360 LiDAR + Dual Depth Scan -> 4 cm Grid Update -> Dynamic A* + MPPI (+ KCD if active)
        if step % 50 == 0:
            scan = dojo.scan_lidar_and_depth()
            grid.integrate_scan(scan)

            if use_kcd:
                assert isinstance(ctrl, KoopmanConformalController)
                planner.set_conformal_margin(ctrl.conformal_margin_m)

            blocked = planner.path_is_blocked(x_est[:2])
            periodic = (
                step > 0
                and step % 500 == 0
                and float(np.linalg.norm(x_est[:2] - goal_xyz[:2])) > 0.45
            )
            if blocked or periodic:
                reason = "CRATE / OBSTACLE BLOCKED" if blocked else "MAP UPDATE"
                astar_path = planner.plan(x_est[:3], goal_xyz, t, reason=reason)
                if step < 2500 and not crate_triggered:
                    initial_path_saved = astar_path.copy()
                if blocked and crate_triggered and crate_replan_t < 0.0:
                    crate_replan_t = t
                    crate_replan_ms = planner.last_solve_ms
                    replanned_crate_path = astar_path.copy()
                    print(
                        f"[t={t:4.2f}s] Front Depth + LiDAR detected crate! "
                        f"A* replanned detour in {crate_replan_ms:.2f} ms."
                    )

            margin_m = ctrl.conformal_margin_m if isinstance(ctrl, KoopmanConformalController) else 0.0
            mppi_pos, mppi_vel, mppi_rollouts = mppi.compute_local_reference(
                x_est[:3], x_est[3:6], astar_path, goal_xyz, conformal_margin=margin_m
            )

            if isinstance(ctrl, KoopmanConformalController):
                u_cmd = ctrl.solve_step(t, x_est, mppi_pos, mppi_vel, goal_xyz)
                delayed_acc, _ = dojo.push_and_sample_delayed_cmd(u_cmd)
                ctrl.last_acc_opt = delayed_acc

        # 100 Hz OSQP Convex MPC (optional baseline when --controller mpc)
        if (not use_kcd) and (step % 10 == 0):
            assert isinstance(ctrl, ConvexMPC100Hz)
            acc_cmd = ctrl.solve_100hz(t, x_est, mppi_pos, mppi_vel, goal_xyz)
            delayed_acc, _ = dojo.push_and_sample_delayed_cmd(acc_cmd)
            ctrl.last_acc_opt = delayed_acc

        # 500 Hz Bitcraze Firmware SO(3) Attitude & Gyro Rate Control
        if step % 2 == 0:
            thrust_cmd, torque_cmd = ctrl.compute_500hz_attitude_wrench(x_est)

        # Gentle warehouse cross-draft
        wind_w = np.array([0.0, -0.35 * np.sin(0.7 * t), 0.0], dtype=float) if 1.5 <= t <= 7.5 else np.zeros(3)

        if step % frame_div == 0:
            t_log.append(t)
            pos_log.append(x_true[0:3].copy())
            quat_log.append(x_true[6:10].copy())
            vel_log.append(x_true[3:6].copy())
            thrust_log.append(dojo.motor_thrusts.copy())
            vbat_log.append(dojo.vbat)
            known_log.append(int(grid.known.sum()))
            mpc_ms_log.append(ctrl.last_solve_ms)
            q_aci_log.append(ctrl.q_aci if isinstance(ctrl, KoopmanConformalController) else 1.0)
            delay_ms_log.append(dojo.current_delay_ms)
            c_qpos = dojo.data.qpos[dojo.crate_qpos_adr : dojo.crate_qpos_adr + 7].copy()
            crate_pos_log.append(c_qpos)
            astar_log.append(np.round(astar_path[::3], 3).tolist())
            mpc_hor_log.append(np.round(ctrl.last_pred_pos[::2], 3).tolist())
            tube_hw_log.append(
                np.round(ctrl.last_tube_hw[::2], 3).tolist() if isinstance(ctrl, KoopmanConformalController) else []
            )
            beams_log.append(np.round(scan.front_beam_hits[::2], 3).tolist())

            if renderer is not None:
                banner = ""
                if crate_replan_t > 0.0 and (t - crate_replan_t) <= 1.85:
                    banner = f"CRATE DETECTED ON PATH — A* REPLANNED IN {crate_replan_ms:.1f} ms!"
                m_mN = np.round(1000.0 * dojo.motor_thrusts).astype(int)
                hud = {
                    "ctrl_label": hud_ctrl_tag,
                    "delay_ms": dojo.current_delay_ms if use_kcd else None,
                    "q_aci": ctrl.q_aci if isinstance(ctrl, KoopmanConformalController) else None,
                    "replan_ms": planner.last_solve_ms,
                    "mpc_ms": ctrl.last_solve_ms,
                    "known_cells": int(grid.known.sum()),
                    "occ_cells": int(grid.occupied_mask.sum()),
                    "vbat": dojo.vbat,
                    "m_str": f"{m_mN[0]}/{m_mN[1]}/{m_mN[2]}/{m_mN[3]}",
                    "crate_banner": banner,
                }
                rgb = renderer.render_split_frame(
                    data=dojo.data,
                    drone_pos=x_true[0:3],
                    t=t,
                    sensor_origin=scan.sensor_pos,
                    front_beams=scan.front_beam_hits,
                    grid=grid,
                    astar_path=astar_path,
                    mppi_rollouts=mppi_rollouts,
                    mpc_pred=ctrl.last_pred_pos,
                    goal_xyz=goal_xyz,
                    hud_info=hud,
                    tube_hw=ctrl.last_tube_hw if isinstance(ctrl, KoopmanConformalController) else None,
                )
                frames_rgb.append(rgb)

                # Save 3 diagnostic snapshots for visual verification
                if abs(t - 2.20) < 0.02:
                    Image.fromarray(rgb).save(out_dir / "dojo_snap_1_scanning.png")
                elif crate_replan_t > 0.0 and abs(t - (crate_replan_t + 0.36)) < 0.025:
                    Image.fromarray(rgb).save(out_dir / "dojo_snap_2_crate_replan.png")
                elif abs(t - 8.20) < 0.02:
                    Image.fromarray(rgb).save(out_dir / "dojo_snap_3_goal.png")

            # Store 32 keyframes of discovered map cells for interactive 3D browser viewer
            if len(t_log) % 8 == 1:
                occ = grid.occupied_mask
                ox, oy = np.nonzero(occ)
                obs_cells = [
                    [round(float(grid.cell_x[i]), 2), round(float(grid.cell_y[j]), 2), round(float(max(0.25, grid.obs_top[i, j])), 2)]
                    for i, j in zip(ox[::2], oy[::2])
                ]
                nx4, ny4 = grid.nx // 4, grid.ny // 4
                fk4 = (grid.known & (~occ))[: 4 * nx4, : 4 * ny4].reshape(nx4, 4, ny4, 4).any(axis=(1, 3))
                fx, fy = np.nonzero(fk4)
                free_tiles = [
                    [round(float(grid.xmin + (4 * i + 2) * grid.res), 2), round(float(grid.ymin + (4 * j + 2) * grid.res), 2)]
                    for i, j in zip(fx, fy)
                ]
                grid_snapshots.append({"frame": len(t_log) - 1, "obs": obs_cells, "free": free_tiles})

        if step < n_steps:
            if use_kcd:
                ctrl.update_motor_thrust_estimate(thrust_cmd, dt_sim=0.001)
            dojo.step_physics_1khz(thrust_cmd, torque_cmd, wind_world=wind_w)

    if renderer is not None:
        renderer.close()

    pos_arr = np.array(pos_log)
    vel_arr = np.array(vel_log)
    thrusts_arr = np.array(thrust_log)
    vbat_arr = np.array(vbat_log)
    t_arr = np.array(t_log)
    known_arr = np.array(known_log)
    mpc_ms_arr = np.array(mpc_ms_log)
    q_aci_arr = np.array(q_aci_log)
    delay_ms_arr = np.array(delay_ms_log)

    final_goal_err_cm = float(100.0 * np.linalg.norm(pos_arr[-1] - goal_xyz))
    min_obs_clr_cm = float(100.0 * np.min(grid.query_clearance(pos_arr[15:, :2])))

    if render_video and frames_rgb:
        mp4_p = out_dir / "crazyflie_dojo_reality_vs_brain.mp4"
        gif_p = out_dir / "crazyflie_dojo_reality_vs_brain.gif"
        print(f"Encoding {len(frames_rgb)} split-screen OpenGL frames -> {mp4_p.name} & {gif_p.name} ...")
        encode_mp4_and_gif(frames_rgb, mp4_p, gif_p, fps=fps)

        summary_png = out_dir / "crazyflie_dojo_autonomy_summary.png"
        save_dojo_summary_plot(
            out_path=summary_png,
            grid=grid,
            t_arr=t_arr,
            pos_arr=pos_arr,
            vel_arr=vel_arr,
            thrusts_arr=thrusts_arr,
            vbat_arr=vbat_arr,
            known_arr=known_arr,
            mpc_ms_arr=mpc_ms_arr,
            initial_path=initial_path_saved,
            replanned_path=replanned_crate_path,
            crate_xy=crate_xy,
            replan_events=planner.replan_events,
            params=params,
            ctrl_label=ctrl_label,
            q_aci_arr=q_aci_arr if use_kcd else None,
            delay_ms_arr=delay_ms_arr if use_kcd else None,
        )

        # Save interactive WebGL / widget telemetry JSON + sync embedded DOJO payload inside HTML viewer
        viewer_json = {
            "fps": fps,
            "duration": duration_s,
            "controller_label": ctrl_label,
            "start": start_xyz.tolist(),
            "goal": goal_xyz.tolist(),
            "crate_drop_t": round(crate_drop_t, 2),
            "crate_replan_t": round(crate_replan_t, 2),
            "crate_replan_ms": round(crate_replan_ms, 2),
            "mean_mpc_ms": round(float(np.mean(mpc_ms_arr)), 3),
            "final_goal_err_cm": round(final_goal_err_cm, 2),
            "known_cells_final": int(known_arr[-1]),
            "static_boxes": [
                {"pos": [0.0, 1.78, 0.82], "size": [2.95, 0.18, 0.82], "yaw": 0.0, "kind": "container"},
                {"pos": [-0.98, -0.52, 0.44], "size": [0.24, 0.22, 0.44], "yaw": 0.22, "kind": "crate"},
                {"pos": [-0.76, -0.76, 0.27], "size": [0.17, 0.15, 0.27], "yaw": 0.55, "kind": "rock"},
                {"pos": [0.15, -1.36, 0.48], "size": [0.30, 0.20, 0.48], "yaw": -0.12, "kind": "concrete"},
                {"pos": [1.18, 1.18, 0.46], "size": [0.26, 0.25, 0.46], "yaw": -0.18, "kind": "crate"},
                {"pos": [0.92, 1.38, 0.26], "size": [0.18, 0.15, 0.26], "yaw": 0.42, "kind": "rock"},
            ],
            "t": np.round(t_arr, 3).tolist(),
            "pos": np.round(pos_arr, 3).tolist(),
            "quat": np.round(np.array(quat_log), 4).tolist(),
            "thrusts_mN": np.round(1000.0 * thrusts_arr).astype(int).tolist(),
            "vbat": np.round(vbat_arr, 3).tolist(),
            "known_cells": known_arr.tolist(),
            "crate_qpos": np.round(np.array(crate_pos_log), 3).tolist(),
            "astar": astar_log,
            "mpc_hor": mpc_hor_log,
            "mpc_ms": np.round(mpc_ms_arr, 2).tolist(),
            "tube_hw": tube_hw_log,
            "delay_ms": np.round(delay_ms_arr, 1).tolist(),
            "q_aci": np.round(q_aci_arr, 3).tolist(),
            "beams": beams_log,
            "grid_snaps": grid_snapshots,
        }
        dojo_json_str = json.dumps(viewer_json, separators=(",", ":"))
        (out_dir / "dojo_flight_data.json").write_text(dojo_json_str)
        viewer_html_path = out_dir / "crazyflie_dojo_viewer.html"
        if viewer_html_path.exists():
            html_txt = viewer_html_path.read_text()
            updated_html, n_sub = re.subn(
                r"const DOJO = \{.*?\};",
                lambda _m: f"const DOJO = {dojo_json_str};",
                html_txt,
                count=1,
            )
            if n_sub == 1:
                viewer_html_path.write_text(updated_html)

    metrics = {
        "controller": ctrl_label,
        "crate_drop_t": crate_drop_t,
        "crate_replan_t": crate_replan_t,
        "crate_replan_ms": crate_replan_ms,
        "mean_mpc_ms": float(np.mean(mpc_ms_arr)),
        "final_goal_err_cm": final_goal_err_cm,
        "min_obs_clr_cm": min_obs_clr_cm,
        "known_4cm_cells": int(known_arr[-1]),
    }
    if use_kcd and bundle is not None:
        metrics["certified_rho"] = float(bundle.rho)
        metrics["heldout_coverage"] = float(bundle.heldout_coverage)
        metrics["mean_q_aci"] = float(np.mean(q_aci_arr))
        metrics["aci_exceed_rate"] = float(ctrl.aci_exceed_count / max(1, ctrl.aci_steps))
        metrics["mean_delay_ms"] = float(np.mean(delay_ms_arr))
    print(f"=== Crazyflie 2.1+ Flight Dojo Summary ({ctrl_label}) ===")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crazyflie 2.1+ MuJoCo Flight Dojo Simulation")
    parser.add_argument("--controller", choices=("kcd", "mpc"), default="kcd")
    parser.add_argument("--delays", default="0,1,2", help="Comma-separated discrete packet delay steps (x50 ms)")
    parser.add_argument("--duration", type=float, default=9.0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    delays_parsed = tuple(int(x.strip()) for x in args.delays.split(",") if x.strip())
    run_dojo(
        render_video=not args.no_video,
        duration_s=args.duration,
        controller=args.controller,
        delay_steps=delays_parsed,
    )


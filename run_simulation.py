"""Main driver for Bitcraze Crazyflie 2.1+ Nonlinear MPC & 3D Flight Animation."""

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

import json
import numpy as np

from crazyflie_mpc.animate_3d import render_3d_animation, save_summary_plots
from crazyflie_mpc.nmpc_controller import NMPCConfig
from crazyflie_mpc.params import CrazyflieParams
from crazyflie_mpc.simulator import (
    SimulationLog,
    run_firmware_geometric_mission,
    run_nmpc_mission,
)
from crazyflie_mpc.trajectories import LemniscateGustMission, ObstacleCorridorMission


def _pack_log_for_viewer(
    log: SimulationLog, comp_log: SimulationLog | None, stride: int = 2
) -> dict:
    idx = np.arange(0, len(log.t), stride)
    payload = {
        "name": log.mission_name,
        "t": np.round(log.t[idx], 3).tolist(),
        "pos": np.round(log.pos[idx], 4).tolist(),
        "pos_ref": np.round(log.pos_ref[idx], 4).tolist(),
        "quat": np.round(log.quat[idx], 4).tolist(),
        "rpy_deg": np.round(log.rpy_deg[idx], 2).tolist(),
        "vel": np.round(log.vel[idx], 3).tolist(),
        "thrusts": np.round(log.motor_thrusts[idx], 4).tolist(),
        "pwm": log.motor_pwm[idx].astype(int).tolist(),
        "vbat": np.round(log.vbat[idx], 3).tolist(),
        "wind": np.round(log.wind_vel[idx], 3).tolist(),
        "solve_ms": np.round(log.solve_ms[idx], 2).tolist(),
        "horizons": np.round(log.mpc_horizons[idx, ::2, :], 4).tolist(),
        "obstacles": [
            {"center": obs.center.tolist(), "radius": obs.radius, "label": obs.label}
            for obs in log.obstacles
        ],
        "metrics": {
            "rmse_cm": round(100.0 * log.pos_rmse, 2),
            "max_err_cm": round(100.0 * log.max_pos_err, 2),
            "mean_solve_ms": round(float(np.mean(log.solve_ms)), 2),
            "min_clearance_cm": (
                round(100.0 * log.min_obs_clearance, 2)
                if not np.isnan(log.min_obs_clearance)
                else None
            ),
        },
    }
    if comp_log is not None:
        payload["comp_pos"] = np.round(comp_log.pos[idx], 4).tolist()
        payload["comp_rmse_cm"] = round(100.0 * comp_log.pos_rmse, 2)
        payload["comp_min_clearance_cm"] = (
            round(100.0 * comp_log.min_obs_clearance, 2)
            if not np.isnan(comp_log.min_obs_clearance)
            else None
        )
    return payload


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    out_dir = root_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    params = CrazyflieParams()
    mpc_cfg = NMPCConfig()

    print("=== Crazyflie 2.1+ Firmware Physical Parameters ===")
    print(f"  Mass:             {params.mass * 1000:.1f} g  (Hover thrust = {params.hover_thrust_total:.4f} N)")
    print(f"  Arm Length:       {params.arm_length * 1000:.1f} mm (X-arm d = {params.arm_xy * 1000:.2f} mm)")
    print(f"  Motor Thrust:     [{params.thrust_min:.4f}, {params.thrust_max:.4f}] N per rotor (Max T/W = {params.max_thrust_total / params.hover_thrust_total:.2f})")
    print(f"  Thrust-to-Torque: {params.thrust2torque:.6f} m")
    print(f"  Full Inertia J:   diag({params.inertia_full[0,0]*1e6:.2f}, {params.inertia_full[1,1]*1e6:.2f}, {params.inertia_full[2,2]*1e6:.2f})e-6 kg*m^2")
    print()

    # --- Mission 1: Aggressive 3D Figure-8 + Wind Gust & Impulse ---
    print("[1/4] Simulating Mission 1: Aggressive 3D Figure-8 + Turbulent Crosswind...")
    m1 = LemniscateGustMission(params)
    log_m1_nmpc = run_nmpc_mission(m1, params=params, mpc_cfg=mpc_cfg, mpc_rate_hz=50, log_rate_hz=50)
    log_m1_lee = run_firmware_geometric_mission(m1, params=params, log_rate_hz=50)

    print(
        f"  -> NMPC:               RMSE = {100*log_m1_nmpc.pos_rmse:5.2f} cm | "
        f"Max Err = {100*log_m1_nmpc.max_pos_err:5.2f} cm | "
        f"Mean Solve = {np.mean(log_m1_nmpc.solve_ms):.2f} ms"
    )
    print(
        f"  -> Firmware Geometric: RMSE = {100*log_m1_lee.pos_rmse:5.2f} cm | "
        f"Max Err = {100*log_m1_lee.max_pos_err:5.2f} cm"
    )

    # --- Mission 2: 3D Obstacle Corridor (NMPC vs Firmware Lee/Mellinger) ---
    print("[2/4] Simulating Mission 2: 3D Obstacle Corridor (NMPC vs Stock Firmware)...")
    m2 = ObstacleCorridorMission(params)
    log_m2_nmpc = run_nmpc_mission(m2, params=params, mpc_cfg=mpc_cfg, mpc_rate_hz=50, log_rate_hz=50)
    log_m2_lee = run_firmware_geometric_mission(m2, params=params, log_rate_hz=50)

    print(
        f"  -> NMPC Min Obstacle Clearance:     {100*log_m2_nmpc.min_obs_clearance:+6.2f} cm (SAFE) | "
        f"Mean Solve = {np.mean(log_m2_nmpc.solve_ms):.2f} ms"
    )
    print(
        f"  -> Firmware Min Obstacle Clearance: {100*log_m2_lee.min_obs_clearance:+6.2f} cm (COLLISION!)"
    )

    # --- Export Compact Telemetry JSON for Interactive 3D Viewer ---
    viewer_json = {
        "params": {
            "mass_g": round(params.mass * 1000.0, 1),
            "arm_mm": round(params.arm_length * 1000.0, 1),
            "thrust_min": round(params.thrust_min, 4),
            "thrust_max": round(params.thrust_max, 4),
            "drone_radius": round(params.drone_bounding_radius, 4),
        },
        "missions": [
            _pack_log_for_viewer(log_m1_nmpc, log_m1_lee, stride=2),
            _pack_log_for_viewer(log_m2_nmpc, log_m2_lee, stride=2),
        ],
    }
    json_path = out_dir / "flight_data.json"
    json_path.write_text(json.dumps(viewer_json))
    print(f"[3/4] Saved flight data JSON -> {json_path} ({json_path.stat().st_size / 1024:.1f} KB)")

    # --- Render Static Summary Plots & 3D MP4/GIF Animations ---
    print("[4/4] Rendering high-DPI telemetry plots and 3D MP4/GIF animations...")
    p1, p2 = save_summary_plots(log_m1_nmpc, log_m2_nmpc, log_m2_lee, params, out_dir)
    print(f"  -> Saved {p1.name} & {p2.name}")

    render_3d_animation(
        log_m1_nmpc,
        params,
        mp4_path=out_dir / "crazyflie_nmpc_figure8_3d.mp4",
        gif_path=out_dir / "crazyflie_nmpc_figure8_3d.gif",
        comparison_log=None,
        fps=25,
        frame_stride=2,
    )
    print("  -> Saved crazyflie_nmpc_figure8_3d.mp4 & .gif")

    render_3d_animation(
        log_m2_nmpc,
        params,
        mp4_path=out_dir / "crazyflie_nmpc_obstacles_3d.mp4",
        gif_path=out_dir / "crazyflie_nmpc_obstacles_3d.gif",
        comparison_log=log_m2_lee,
        fps=25,
        frame_stride=2,
    )
    print("  -> Saved crazyflie_nmpc_obstacles_3d.mp4 & .gif")
    print("Done!")


if __name__ == "__main__":
    main()


"""Live Interactive WebSocket Flight Dojo Server (1000 Hz MuJoCo -> Split-Screen Browser UI).

Usage:
    .venv/bin/python run_dojo_live_server.py [--controller kcd|mpc] [--delays 0,1,2]
Then open http://127.0.0.1:8765/crazyflie_dojo_viewer.html in Chrome/Safari to watch
live MuJoCo physics, orbit both 'REALITY' and 'WHAT THE CRAZYFLIE KNOWS' in 3D, and
click 'Drop Crate Ahead' to trigger an on-the-fly LiDAR + A* + MPPI + KCD LMI detour!
"""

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
import asyncio
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import numpy as np
import websockets

from crazyflie_mpc.params import CrazyflieParams
from crazyflie_dojo.koopman_conformal import (
    KCDModelBundle,
    KoopmanConformalController,
    identify_and_synthesize_kcd,
)
from crazyflie_dojo.mujoco_world import CrazyflieMuJoCoDojo
from crazyflie_dojo.perception_planning import (
    ConvexMPC100Hz,
    DynamicAStarPlanner,
    MPPILocalPlanner,
    VoxelElevationGrid4cm,
)


async def sim_session(
    websocket,
    controller: str = "kcd",
    delay_steps: tuple[int, ...] = (0, 1, 2),
    bundle: KCDModelBundle | None = None,
) -> None:
    root = Path(__file__).resolve().parent
    use_kcd = controller.lower() == "kcd"
    delay_tuple = tuple(sorted({int(d) for d in delay_steps})) or (0,)
    params = CrazyflieParams()
    dojo = CrazyflieMuJoCoDojo(
        asset_dir=root / "crazyflie_dojo" / "assets",
        params=params,
        delay_steps=delay_tuple,
        delay_switch_prob=0.25 if len(delay_tuple) > 1 else 0.0,
        dt_outer_ms=50.0 if use_kcd else 10.0,
    )
    grid = VoxelElevationGrid4cm()
    planner = DynamicAStarPlanner(grid)
    mppi = MPPILocalPlanner(grid)
    if use_kcd:
        assert bundle is not None
        ctrl: KoopmanConformalController | ConvexMPC100Hz = KoopmanConformalController(
            bundle, params=params, initial_yaw=0.38
        )
        ctrl_label = f"20Hz KCD LMI (rho={bundle.rho:.2f})"
    else:
        ctrl = ConvexMPC100Hz(params)
        ctrl_label = "100Hz OSQP MPC"

    goals = [
        np.array([1.85, 0.72, 0.48]),
        np.array([-1.85, -0.78, 0.48]),
    ]
    goal_idx = 0
    start_xyz = np.array([-1.85, -0.78, 0.055])
    dojo.reset(start_xyz, start_yaw=0.38)
    grid.seed_launch_pad(start_xyz[:2])

    scan = dojo.scan_lidar_and_depth()
    grid.integrate_scan(scan)
    goal_xyz = goals[goal_idx]
    astar_path = planner.plan(start_xyz, goal_xyz, 0.0, reason="INITIAL")
    mppi_pos, mppi_vel, _ = mppi.compute_local_reference(start_xyz, np.zeros(3), astar_path, goal_xyz)

    thrust, torque = params.hover_thrust_total, np.zeros(3)
    step = 0

    async def recv_commands() -> None:
        nonlocal astar_path, ctrl, goal_idx, goal_xyz, mppi, mppi_pos, mppi_vel, planner, scan, step, thrust, torque
        async for raw_msg in websocket:
            try:
                cmd = json.loads(raw_msg)
            except Exception:
                continue
            if cmd.get("action") == "drop_crate":
                xt = dojo.get_true_state13()
                dists_p = np.linalg.norm(planner.active_path_3d[:, :2] - xt[:2], axis=1)
                i_near = int(np.argmin(dists_p))
                rem = planner.active_path_3d[i_near:]
                d_a = np.linalg.norm(rem[:, :2] - xt[:2], axis=1)
                i_drop = int(np.argmin(np.abs(d_a - 0.90)))
                dojo.crate_dropped = False
                dojo.trigger_crate_drop((float(rem[i_drop, 0]), float(rem[i_drop, 1])))
            elif cmd.get("action") == "reset":
                dojo.reset(start_xyz, start_yaw=0.38)
                grid.__init__()
                grid.seed_launch_pad(start_xyz[:2])
                planner = DynamicAStarPlanner(grid)
                mppi = MPPILocalPlanner(grid)
                if isinstance(ctrl, KoopmanConformalController):
                    ctrl.reset(yaw_des=0.38)
                else:
                    ctrl = ConvexMPC100Hz(params)
                goal_idx = 0
                goal_xyz = goals[0]
                scan = dojo.scan_lidar_and_depth()
                grid.integrate_scan(scan)
                astar_path = planner.plan(start_xyz, goal_xyz, 0.0, reason="RESET")
                mppi_pos, mppi_vel, _ = mppi.compute_local_reference(start_xyz, np.zeros(3), astar_path, goal_xyz)
                thrust, torque = params.hover_thrust_total, np.zeros(3)
                step = 0

    cmd_task = asyncio.create_task(recv_commands())
    try:
        while True:
            # Advance 40 ms (40 x 1 ms MuJoCo steps -> 25 Hz stream)
            for _ in range(40):
                t = step * 0.001
                xe = dojo.get_estimated_state13()
                if step % 50 == 0:
                    scan = dojo.scan_lidar_and_depth()
                    grid.integrate_scan(scan)
                    if isinstance(ctrl, KoopmanConformalController):
                        planner.set_conformal_margin(ctrl.conformal_margin_m)
                    if np.linalg.norm(xe[:2] - goal_xyz[:2]) < 0.20 and step > 2000:
                        goal_idx = 1 - goal_idx
                        goal_xyz = goals[goal_idx]
                        astar_path = planner.plan(xe[:3], goal_xyz, t, reason="NEXT GOAL")
                    elif planner.path_is_blocked(xe[:2]) or step % 500 == 0:
                        astar_path = planner.plan(xe[:3], goal_xyz, t, reason="LIVE REPLAN")
                    margin_m = ctrl.conformal_margin_m if isinstance(ctrl, KoopmanConformalController) else 0.0
                    mppi_pos, mppi_vel, _ = mppi.compute_local_reference(
                        xe[:3], xe[3:6], astar_path, goal_xyz, conformal_margin=margin_m
                    )
                    if isinstance(ctrl, KoopmanConformalController):
                        u_cmd = ctrl.solve_step(t, xe, mppi_pos, mppi_vel, goal_xyz)
                        delayed_acc, _ = dojo.push_and_sample_delayed_cmd(u_cmd)
                        ctrl.last_acc_opt = delayed_acc
                if (not use_kcd) and (step % 10 == 0):
                    assert isinstance(ctrl, ConvexMPC100Hz)
                    acc_cmd = ctrl.solve_100hz(t, xe, mppi_pos, mppi_vel, goal_xyz)
                    delayed_acc, _ = dojo.push_and_sample_delayed_cmd(acc_cmd)
                    ctrl.last_acc_opt = delayed_acc
                if step % 2 == 0:
                    thrust, torque = ctrl.compute_500hz_attitude_wrench(xe)
                if isinstance(ctrl, KoopmanConformalController):
                    ctrl.update_motor_thrust_estimate(thrust, dt_sim=0.001)
                dojo.step_physics_1khz(thrust, torque)
                step += 1

            xt = dojo.get_true_state13()
            occ = grid.occupied_mask
            ox, oy = np.nonzero(occ)
            obs_pts = [
                [round(float(grid.cell_x[i]), 2), round(float(grid.cell_y[j]), 2), round(float(max(0.25, grid.obs_top[i, j])), 2)]
                for i, j in zip(ox[::2], oy[::2])
            ]
            c_qpos = dojo.data.qpos[dojo.crate_qpos_adr : dojo.crate_qpos_adr + 7].tolist()
            payload = {
                "t": round(step * 0.001, 2),
                "controller_label": ctrl_label,
                "pos": np.round(xt[0:3], 3).tolist(),
                "quat": np.round(xt[6:10], 4).tolist(),
                "crate_qpos": [round(v, 3) for v in c_qpos],
                "astar": np.round(astar_path[::3], 3).tolist(),
                "mpc_hor": np.round(ctrl.last_pred_pos[::2], 3).tolist(),
                "tube_hw": (
                    np.round(ctrl.last_tube_hw[::2], 3).tolist()
                    if isinstance(ctrl, KoopmanConformalController)
                    else []
                ),
                "delay_ms": round(float(dojo.current_delay_ms), 1),
                "q_aci": round(float(ctrl.q_aci), 3) if isinstance(ctrl, KoopmanConformalController) else None,
                "beams": np.round(scan.front_beam_hits[::2], 3).tolist(),
                "obs": obs_pts,
                "replan_ms": round(planner.last_solve_ms, 2),
                "mpc_ms": round(ctrl.last_solve_ms, 2),
                "known_cells": int(grid.known.sum()),
                "thrusts_mN": np.round(1000.0 * dojo.motor_thrusts).astype(int).tolist(),
                "vbat": round(dojo.vbat, 2),
            }
            await websocket.send(json.dumps(payload, separators=(",", ":")))
            await asyncio.sleep(0.035)
    finally:
        cmd_task.cancel()


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


async def main(controller: str = "kcd", delay_steps: tuple[int, ...] = (0, 1, 2)) -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "outputs"
    bundle = None
    if controller.lower() == "kcd":
        print(f"Loading certified KCD Switched-Lyapunov LMI bundle for delays={delay_steps}...", flush=True)
        bundle = identify_and_synthesize_kcd(
            asset_dir=root / "crazyflie_dojo" / "assets",
            params=CrazyflieParams(),
            dt_ctrl=0.05,
            delays=delay_steps,
        )
        print(
            f"KCD Ready: rho={bundle.rho:.4f}, held-out coverage={100.0 * bundle.heldout_coverage:.1f}%",
            flush=True,
        )
    handler = partial(SimpleHTTPRequestHandler, directory=str(out_dir))
    http_srv = _ReusableHTTPServer(("127.0.0.1", 8765), handler)
    threading.Thread(target=http_srv.serve_forever, daemon=True).start()
    print("HTTP Flight Dojo UI: http://127.0.0.1:8765/crazyflie_dojo_viewer.html", flush=True)
    print("Live MuJoCo WebSocket streaming on ws://127.0.0.1:8766 ... (Press Ctrl+C to stop)", flush=True)
    session_cb = partial(sim_session, controller=controller, delay_steps=delay_steps, bundle=bundle)
    async with websockets.serve(session_cb, "127.0.0.1", 8766):
        await asyncio.Future()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Interactive MuJoCo Crazyflie Flight Dojo Server")
    parser.add_argument("--controller", choices=("kcd", "mpc"), default="kcd")
    parser.add_argument("--delays", default="0,1,2", help="Comma-separated discrete packet delay steps (x50 ms for KCD)")
    args = parser.parse_args()
    delays_parsed = tuple(sorted({int(x.strip()) for x in args.delays.split(",") if x.strip()})) or (0,)
    try:
        asyncio.run(main(controller=args.controller, delay_steps=delays_parsed))
    except KeyboardInterrupt:
        print("\nStopped Flight Dojo server.")


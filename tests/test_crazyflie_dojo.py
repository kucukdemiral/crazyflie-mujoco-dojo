"""Automated physics, LiDAR/depth mapping, dynamic crate replanning, and Koopman Conformal Delay (KCD) verification tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_VENV_DIR = ROOT / ".venv"
_VENV_PY = _VENV_DIR / "bin" / "python"
if (
    _VENV_PY.exists()
    and Path(sys.prefix).resolve() != _VENV_DIR.resolve()
    and os.environ.get("_BITCRAZE_VENV_REEXEC") != "1"
):
    os.environ["_BITCRAZE_VENV_REEXEC"] = "1"
    os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crazyflie_mpc.params import CrazyflieParams
from crazyflie_dojo.koopman_conformal import KoopmanConformalController, identify_and_synthesize_kcd
from run_dojo_simulation import run_dojo


def test_kcd_synthesis_and_controller() -> None:
    params = CrazyflieParams()
    bundle = identify_and_synthesize_kcd(
        asset_dir=ROOT / "crazyflie_dojo" / "assets",
        params=params,
        dt_ctrl=0.05,
        delays=(0, 1, 2),
    )
    assert bundle.rho < 1.0, f"Switched-Lyapunov contraction rho={bundle.rho} must be < 1.0"
    assert bundle.heldout_coverage >= 0.90, f"Held-out conformal coverage {bundle.heldout_coverage:.3f} < 0.90"
    assert bundle.q_tube > 0.0 and bundle.q_omega_step > 0.0

    ctrl = KoopmanConformalController(bundle, params=params, initial_yaw=0.38)
    x_est = np.array([-1.5, -0.5, 0.4, 0.2, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    mppi_pos = np.linspace([-1.5, -0.5, 0.4], [-0.5, 0.0, 0.48], 10)
    mppi_vel = np.tile([0.8, 0.3, 0.05], (10, 1))
    u = ctrl.solve_step(0.0, x_est, mppi_pos, mppi_vel, np.array([1.85, 0.72, 0.48]))

    assert u.shape == (3,) and np.all(np.isfinite(u))
    assert ctrl.last_pred_pos.shape == (bundle.horizon_steps + 1, 3)
    assert ctrl.last_tube_hw.shape == (bundle.horizon_steps + 1, 3)
    assert np.all(ctrl.last_tube_hw > 0.0)
    assert ctrl.last_solve_ms < 5.0
    print(
        f"KCD bundle check PASSED (rho={bundle.rho:.4f}, cov={bundle.heldout_coverage:.3f}, "
        f"solve={ctrl.last_solve_ms:.3f} ms)"
    )


def test_dojo_autonomy_stack() -> None:
    metrics = run_dojo(render_video=False, duration_s=9.0, controller="kcd", delay_steps=(0, 1, 2))

    assert metrics["crate_drop_t"] > 2.0, "Surprise crate should be triggered mid-flight"
    assert metrics["crate_replan_t"] > metrics["crate_drop_t"], "Sensor suite must detect dropped crate"
    assert (metrics["crate_replan_t"] - metrics["crate_drop_t"]) < 0.35, "Crate detection latency must be < 350 ms"
    assert metrics["crate_replan_ms"] < 30.0, f"A* replan took {metrics['crate_replan_ms']:.2f} ms (expected < 30 ms)"
    assert metrics["mean_mpc_ms"] < 3.0, f"20 Hz KCD LMI took {metrics['mean_mpc_ms']:.2f} ms (expected < 3 ms)"
    assert metrics["min_obs_clr_cm"] > 12.0, f"Obstacle clearance {metrics['min_obs_clr_cm']:.1f} cm too small!"
    assert metrics["final_goal_err_cm"] < 8.0, f"Goal hover error {metrics['final_goal_err_cm']:.2f} cm too large!"
    assert metrics["known_4cm_cells"] > 6000, "4 cm grid mapper should discover > 6,000 cells"
    assert metrics["certified_rho"] < 1.0
    assert metrics["heldout_coverage"] >= 0.90
    assert metrics["mean_delay_ms"] > 0.0, "Expected non-zero random packet delays during flight"
    assert 0.65 <= metrics["mean_q_aci"] <= 2.30
    print("All Crazyflie 2.1+ MuJoCo Flight Dojo (KCD LMI + ACI) autonomy assertions PASSED!")


def test_dojo_mpc_baseline_mode() -> None:
    metrics = run_dojo(render_video=False, duration_s=4.0, controller="mpc", delay_steps=(0,))
    assert metrics["min_obs_clr_cm"] > 12.0, f"MPC baseline clearance {metrics['min_obs_clr_cm']:.1f} cm too small!"
    assert metrics["mean_mpc_ms"] < 5.0
    print("Optional --controller mpc baseline smoke check PASSED!")


if __name__ == "__main__":
    test_kcd_synthesis_and_controller()
    test_dojo_autonomy_stack()
    test_dojo_mpc_baseline_mode()


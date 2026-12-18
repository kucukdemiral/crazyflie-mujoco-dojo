"""Multi-rate closed-loop flight simulator matching `stabilizer.c` in crazyflie-firmware.

Executes:
- 1000 Hz (`RATE_MAIN_LOOP`): Truth 6-DOF RK4 physics, brushed motor lag, LiPo sag, EKF noise
- 500 Hz  (`ATTITUDE_RATE`):  Onboard body-rate damping + `powerDistributionForceTorque` +
                              `motorsCompensateBatteryVoltage` + `powerDistributionCap`
- 50/100 Hz (`POSITION_RATE`): CasADi Multiple-Shooting Nonlinear MPC + Disturbance Observer
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .dynamics import CrazyfliePlant, quat_to_euler_rpy
from .geometric_baseline import FirmwareGeometricController
from .nmpc_controller import CrazyflieNMPC, NMPCConfig, NMPCSolution
from .params import CrazyflieParams
from .trajectories import SphereObstacle


@dataclass
class SimulationLog:
    mission_name: str
    controller_name: str
    t: np.ndarray                # [K] time [s]
    pos: np.ndarray              # [K, 3] actual position [m]
    vel: np.ndarray              # [K, 3] actual velocity [m/s]
    quat: np.ndarray             # [K, 4] actual quaternion [qw, qx, qy, qz]
    rpy_deg: np.ndarray          # [K, 3] roll, pitch, yaw [deg]
    omega: np.ndarray            # [K, 3] body angular velocity [rad/s]
    pos_ref: np.ndarray          # [K, 3] reference position [m]
    vel_ref: np.ndarray          # [K, 3] reference velocity [m/s]
    rpy_ref_deg: np.ndarray      # [K, 3] reference roll, pitch, yaw [deg]
    motor_thrusts: np.ndarray    # [K, 4] actual rotor thrusts [N]
    motor_pwm: np.ndarray        # [K, 4] 16-bit firmware PWM [0..65535]
    vbat: np.ndarray             # [K] LiPo battery voltage [V]
    wind_vel: np.ndarray         # [K, 3] world wind velocity [m/s]
    f_ext: np.ndarray            # [K, 3] external force impulse [N]
    f_dist_est: np.ndarray       # [K, 3] NMPC disturbance force estimate [N]
    solve_ms: np.ndarray         # [K] NMPC solve time [ms]
    mpc_horizons: np.ndarray     # [K, N+1, 3] predicted 3D positions along horizon
    obstacles: list[SphereObstacle]
    min_obs_clearance: float     # minimum surface-to-bounding-sphere clearance [m]
    pos_rmse: float              # 3D position RMSE [m]
    max_pos_err: float           # peak 3D position error [m]


def run_nmpc_mission(
    mission,
    params: CrazyflieParams | None = None,
    mpc_cfg: NMPCConfig | None = None,
    mpc_rate_hz: int = 50,
    log_rate_hz: int = 50,
    seed: int = 42,
) -> SimulationLog:
    """Run closed-loop multi-rate Crazyflie 2.1+ NMPC simulation."""
    p = params or CrazyflieParams()
    cfg = mpc_cfg or NMPCConfig()
    plant = CrazyfliePlant(params=p, seed=seed)
    nmpc = CrazyflieNMPC(params=p, config=cfg, obstacles=mission.obstacles)

    x_ref0, _ = mission.sample(0.0)
    plant.reset(pos=mission.initial_pos.copy(), vel=np.zeros(3), quat=x_ref0[6:10].copy())

    dt_sim = 1.0 / p.rate_main_loop
    n_steps = int(round(mission.duration * p.rate_main_loop))
    mpc_div = max(1, p.rate_main_loop // mpc_rate_hz)
    att_div = max(1, p.rate_main_loop // p.rate_attitude)
    log_div = max(1, p.rate_main_loop // log_rate_hz)

    mpc_sol: NMPCSolution | None = None
    thrust_cmd = p.hover_thrust_total
    torque_cmd = np.zeros(3, dtype=float)

    # Preallocate logging lists
    t_log, pos_log, vel_log, quat_log, rpy_log, omega_log = [], [], [], [], [], []
    pref_log, vref_log, rpyref_log = [], [], []
    fmot_log, pwm_log, vbat_log = [], [], []
    wind_log, fext_log, fdist_log, solvems_log, hor_log = [], [], [], [], []

    min_clearance = float("inf")

    for step_idx in range(n_steps + 1):
        t = step_idx * dt_sim
        x_est13 = plant.get_estimated_state13()

        # Outer/Full-State NMPC update at mpc_rate_hz (50-100 Hz)
        if step_idx % mpc_div == 0 or mpc_sol is None:
            x_refs, u_refs = mission.sample_horizon(t, cfg.dt_mpc, cfg.horizon_steps)
            mpc_sol = nmpc.solve(t, x_est13, x_refs, u_refs)

        # Inner high-rate gyro feedback at ATTITUDE_RATE (500 Hz)
        if step_idx % att_div == 0:
            thrust_cmd, torque_cmd = nmpc.compute_attitude_rate_wrench(mpc_sol, x_est13[10:13])

        wind_w, f_ext_w = mission.disturbance(t)

        # Record obstacle clearance against true position
        for obs in mission.obstacles:
            d_surf = float(np.linalg.norm(plant.state[0:3] - obs.center)) - (
                obs.radius + p.drone_bounding_radius
            )
            min_clearance = min(min_clearance, d_surf)

        if step_idx < n_steps:
            telem = plant.step(
                thrust_si=thrust_cmd,
                torque_body=torque_cmd,
                dt=dt_sim,
                wind_vel_world=wind_w,
                ext_force_world=f_ext_w,
            )
        else:
            _, telem = plant.apply_wrench_through_firmware(thrust_cmd, torque_cmd, dt_sim)

        if step_idx % log_div == 0:
            xref_now, _ = mission.sample(t)
            t_log.append(t)
            pos_log.append(plant.state[0:3].copy())
            vel_log.append(plant.state[3:6].copy())
            quat_log.append(plant.state[6:10].copy())
            rpy_log.append(np.rad2deg(quat_to_euler_rpy(plant.state[6:10])))
            omega_log.append(plant.state[10:13].copy())
            pref_log.append(xref_now[0:3].copy())
            vref_log.append(xref_now[3:6].copy())
            rpyref_log.append(np.rad2deg(quat_to_euler_rpy(xref_now[6:10])))
            fmot_log.append(telem.motor_thrusts.copy())
            pwm_log.append(telem.pwm.copy())
            vbat_log.append(telem.vbat)
            wind_log.append(wind_w.copy())
            fext_log.append(f_ext_w.copy())
            fdist_log.append(mpc_sol.f_dist_est.copy())
            solvems_log.append(mpc_sol.solve_time_ms)
            hor_log.append(mpc_sol.x_pred[:, 0:3].copy())

    pos_arr = np.array(pos_log)
    pref_arr = np.array(pref_log)
    err_3d = np.linalg.norm(pos_arr - pref_arr, axis=1)

    return SimulationLog(
        mission_name=mission.name,
        controller_name="Nonlinear MPC (CasADi + Disturbance Observer)",
        t=np.array(t_log),
        pos=pos_arr,
        vel=np.array(vel_log),
        quat=np.array(quat_log),
        rpy_deg=np.array(rpy_log),
        omega=np.array(omega_log),
        pos_ref=pref_arr,
        vel_ref=np.array(vref_log),
        rpy_ref_deg=np.array(rpyref_log),
        motor_thrusts=np.array(fmot_log),
        motor_pwm=np.array(pwm_log),
        vbat=np.array(vbat_log),
        wind_vel=np.array(wind_log),
        f_ext=np.array(fext_log),
        f_dist_est=np.array(fdist_log),
        solve_ms=np.array(solvems_log),
        mpc_horizons=np.array(hor_log),
        obstacles=list(mission.obstacles),
        min_obs_clearance=min_clearance if mission.obstacles else float("nan"),
        pos_rmse=float(np.sqrt(np.mean(err_3d ** 2))),
        max_pos_err=float(np.max(err_3d)),
    )


def run_firmware_geometric_mission(
    mission,
    params: CrazyflieParams | None = None,
    log_rate_hz: int = 50,
    seed: int = 42,
) -> SimulationLog:
    """Run stock Crazyflie firmware geometric controller (`controller_lee.c`) at 500 Hz."""
    p = params or CrazyflieParams()
    plant = CrazyfliePlant(params=p, seed=seed)
    ctrl = FirmwareGeometricController(params=p)

    x_ref0, _ = mission.sample(0.0)
    plant.reset(pos=mission.initial_pos.copy(), vel=np.zeros(3), quat=x_ref0[6:10].copy())

    dt_sim = 1.0 / p.rate_main_loop
    att_div = max(1, p.rate_main_loop // p.rate_attitude)
    dt_att = att_div * dt_sim
    log_div = max(1, p.rate_main_loop // log_rate_hz)
    n_steps = int(round(mission.duration * p.rate_main_loop))

    thrust_cmd = p.hover_thrust_total
    torque_cmd = np.zeros(3, dtype=float)

    t_log, pos_log, vel_log, quat_log, rpy_log, omega_log = [], [], [], [], [], []
    pref_log, vref_log, rpyref_log = [], [], []
    fmot_log, pwm_log, vbat_log = [], [], []
    wind_log, fext_log = [], []

    min_clearance = float("inf")
    eps = 2e-3

    for step_idx in range(n_steps + 1):
        t = step_idx * dt_sim
        x_est13 = plant.get_estimated_state13()

        if step_idx % att_div == 0:
            xref_now, _ = mission.sample(t)
            p_m1, y_m1 = mission._raw_pos_yaw(t - eps)
            p_0, y_0 = mission._raw_pos_yaw(t)
            p_p1, y_p1 = mission._raw_pos_yaw(t + eps)
            acc_ref = (p_p1 - 2.0 * p_0 + p_m1) / (eps * eps)
            jerk_ref = np.zeros(3, dtype=float)
            yaw_rate = float((y_p1 - y_m1) / (2.0 * eps))
            thrust_cmd, torque_cmd = ctrl.compute_control(
                x_est13, xref_now, acc_ref, jerk_ref, y_0, yaw_rate, dt_att
            )

        wind_w, f_ext_w = mission.disturbance(t)

        for obs in mission.obstacles:
            d_surf = float(np.linalg.norm(plant.state[0:3] - obs.center)) - (
                obs.radius + p.drone_bounding_radius
            )
            min_clearance = min(min_clearance, d_surf)

        if step_idx < n_steps:
            telem = plant.step(
                thrust_si=thrust_cmd,
                torque_body=torque_cmd,
                dt=dt_sim,
                wind_vel_world=wind_w,
                ext_force_world=f_ext_w,
            )
        else:
            _, telem = plant.apply_wrench_through_firmware(thrust_cmd, torque_cmd, dt_sim)

        if step_idx % log_div == 0:
            xref_now, _ = mission.sample(t)
            t_log.append(t)
            pos_log.append(plant.state[0:3].copy())
            vel_log.append(plant.state[3:6].copy())
            quat_log.append(plant.state[6:10].copy())
            rpy_log.append(np.rad2deg(quat_to_euler_rpy(plant.state[6:10])))
            omega_log.append(plant.state[10:13].copy())
            pref_log.append(xref_now[0:3].copy())
            vref_log.append(xref_now[3:6].copy())
            rpyref_log.append(np.rad2deg(quat_to_euler_rpy(xref_now[6:10])))
            fmot_log.append(telem.motor_thrusts.copy())
            pwm_log.append(telem.pwm.copy())
            vbat_log.append(telem.vbat)
            wind_log.append(wind_w.copy())
            fext_log.append(f_ext_w.copy())

    pos_arr = np.array(pos_log)
    pref_arr = np.array(pref_log)
    err_3d = np.linalg.norm(pos_arr - pref_arr, axis=1)
    K = len(t_log)

    return SimulationLog(
        mission_name=mission.name,
        controller_name="Stock Firmware Geometric SE(3) (controller_lee.c)",
        t=np.array(t_log),
        pos=pos_arr,
        vel=np.array(vel_log),
        quat=np.array(quat_log),
        rpy_deg=np.array(rpy_log),
        omega=np.array(omega_log),
        pos_ref=pref_arr,
        vel_ref=np.array(vref_log),
        rpy_ref_deg=np.array(rpyref_log),
        motor_thrusts=np.array(fmot_log),
        motor_pwm=np.array(pwm_log),
        vbat=np.array(vbat_log),
        wind_vel=np.array(wind_log),
        f_ext=np.array(fext_log),
        f_dist_est=np.zeros((K, 3)),
        solve_ms=np.zeros(K),
        mpc_horizons=np.zeros((K, 1, 3)),
        obstacles=list(mission.obstacles),
        min_obs_clearance=min_clearance if mission.obstacles else float("nan"),
        pos_rmse=float(np.sqrt(np.mean(err_3d ** 2))),
        max_pos_err=float(np.max(err_3d)),
    )


"""Differentially-flat 3D flight trajectories, obstacles, and wind disturbances.

Computes exact feedforward references [pos, vel, quat, omega, motor_thrusts]
using quadrotor differential flatness (Mellinger & Kumar, ICRA 2011) matched to
Crazyflie 2.1+ physical constants.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .dynamics import quat_normalize, rotmat_to_quat
from .params import CrazyflieParams


@dataclass(frozen=True)
class SphereObstacle:
    center: np.ndarray   # [x, y, z] in world ENU [m]
    radius: float        # physical obstacle sphere radius [m]
    label: str = "Obs"


def _quintic_blend(tau: float) -> tuple[float, float, float, float]:
    """Smooth [0,1] -> [0,1] quintic polynomial and its derivatives wrt tau."""
    u = float(np.clip(tau, 0.0, 1.0))
    if tau <= 0.0 or tau >= 1.0:
        s = 0.0 if tau <= 0.0 else 1.0
        return s, 0.0, 0.0, 0.0
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    s = 10.0 * u3 - 15.0 * u4 + 6.0 * u5
    ds = 30.0 * u2 - 60.0 * u3 + 30.0 * u4
    dds = 60.0 * u - 180.0 * u2 + 120.0 * u3
    ddds = 60.0 - 360.0 * u + 360.0 * u2
    return s, ds, dds, ddds


def flat_outputs_to_full_ref(
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    jerk: np.ndarray,
    yaw: float,
    yaw_rate: float,
    params: CrazyflieParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Map flat outputs (p, v, a, j, yaw, yaw_dot) -> (x_ref[13], u_ref[4]).

    Follows exact differential flatness in `controller_lee.c:139-236`.
    """
    # Compensate nominal linear rotor drag in feedforward force
    f_vec = params.mass * (acc + np.array([0.0, 0.0, params.gravity], dtype=float)) + np.array(
        [params.drag_coeff[0] * vel[0], params.drag_coeff[1] * vel[1], params.drag_coeff[2] * vel[2]],
        dtype=float,
    )
    thrust = float(np.linalg.norm(f_vec))
    if thrust < 1e-6:
        z_b = np.array([0.0, 0.0, 1.0], dtype=float)
        thrust = params.hover_thrust_total
    else:
        z_b = f_vec / thrust

    x_c = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=float)
    z_cross_x = np.cross(z_b, x_c)
    norm_zx = float(np.linalg.norm(z_cross_x))
    if norm_zx < 1e-6:
        y_b = np.array([-np.sin(yaw), np.cos(yaw), 0.0], dtype=float)
    else:
        y_b = z_cross_x / norm_zx
    x_b = np.cross(y_b, z_b)

    R_des = np.column_stack((x_b, y_b, z_b))
    q_ref = quat_normalize(rotmat_to_quat(R_des))

    # Feedforward body rates from jerk (`controller_lee.c:228-235`)
    h_w = (params.mass / max(thrust, 1e-3)) * (jerk - np.dot(z_b, jerk) * z_b)
    omega_x = -float(np.dot(h_w, y_b))
    omega_y = float(np.dot(h_w, x_b))
    omega_z = float(yaw_rate * z_b[2])
    omega_ref = np.array([omega_x, omega_y, omega_z], dtype=float)

    thrust_clamped = float(np.clip(thrust, 4.0 * params.thrust_min, 4.0 * params.thrust_max))
    u_ref = np.full(4, 0.25 * thrust_clamped, dtype=float)

    x_ref = np.concatenate([pos, vel, q_ref, omega_ref])
    return x_ref, u_ref


class LemniscateGustMission:
    """Aggressive 3D banked figure-8 trajectory with takeoff, wind gust, and landing."""

    name = "Aggressive 3D Figure-8 + Turbulent Crosswind"
    duration = 12.0

    def __init__(self, params: CrazyflieParams | None = None) -> None:
        self.p = params or CrazyflieParams()
        self.obstacles: list[SphereObstacle] = []
        self.initial_pos = np.array([0.0, 0.0, 0.04], dtype=float)

    def _raw_pos_yaw(self, t: float) -> tuple[np.ndarray, float]:
        t = float(np.clip(t, 0.0, self.duration))
        p0 = self.initial_pos
        hover_center = np.array([0.0, 0.0, 0.90], dtype=float)

        # Phase 1: Smooth takeoff (0.0 -> 1.8 s)
        if t < 1.8:
            s, _, _, _ = _quintic_blend(t / 1.8)
            pos = (1.0 - s) * p0 + s * hover_center
            return pos, 0.0

        # Phase 2: Aggressive 3D tilted lemniscate (1.8 -> 10.2 s, 8.4 s active)
        if t < 10.2:
            tau = t - 1.8
            T_loop = 8.4
            # Smooth amplitude envelope so entry/exit at (0,0,0.90) has C^2 continuity
            if tau < 1.2:
                env, _, _, _ = _quintic_blend(tau / 1.2)
            elif tau > T_loop - 1.2:
                env, _, _, _ = _quintic_blend((T_loop - tau) / 1.2)
            else:
                env = 1.0

            w = 2.0 * np.pi / 4.2  # 2 full figure-8 laps (4.2 s per lap -> ~2.1 m/s peak)
            phase = w * tau
            ax, ay, az = 1.05, 0.85, 0.28
            x = env * ax * np.sin(phase)
            y = env * ay * np.sin(phase) * np.cos(phase)
            z = 0.90 + env * az * np.sin(phase)

            # Smooth coordinated yaw oscillation tracking heading trend
            yaw = 0.45 * env * np.cos(phase)
            return np.array([x, y, z], dtype=float), float(yaw)

        # Phase 3: Smooth landing to pad (10.2 -> 12.0 s)
        s, _, _, _ = _quintic_blend((t - 10.2) / 1.8)
        p_land = np.array([0.0, 0.0, 0.08], dtype=float)
        pos = (1.0 - s) * hover_center + s * p_land
        return pos, 0.0

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact flat reference state x_ref[13] and u_ref[4] via central finite diff."""
        eps = 2e-3
        p_m2, y_m2 = self._raw_pos_yaw(t - 2.0 * eps)
        p_m1, y_m1 = self._raw_pos_yaw(t - eps)
        p_0, y_0 = self._raw_pos_yaw(t)
        p_p1, y_p1 = self._raw_pos_yaw(t + eps)
        p_p2, y_p2 = self._raw_pos_yaw(t + 2.0 * eps)

        vel = (p_p1 - p_m1) / (2.0 * eps)
        acc = (p_p1 - 2.0 * p_0 + p_m1) / (eps * eps)
        jerk = (p_p2 - 2.0 * p_p1 + 2.0 * p_m1 - p_m2) / (2.0 * eps ** 3)
        yaw_rate = float((y_p1 - y_m1) / (2.0 * eps))
        return flat_outputs_to_full_ref(p_0, vel, acc, jerk, y_0, yaw_rate, self.p)

    def sample_horizon(self, t0: float, dt: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        x_refs = np.zeros((n_steps + 1, 13), dtype=float)
        u_refs = np.zeros((n_steps, 4), dtype=float)
        for k in range(n_steps + 1):
            xk, uk = self.sample(t0 + k * dt)
            x_refs[k] = xk
            if k < n_steps:
                u_refs[k] = uk
        return x_refs, u_refs

    def disturbance(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (wind_vel_world [m/s], ext_force_world [N]) at time t."""
        wind = np.zeros(3, dtype=float)
        f_ext = np.zeros(3, dtype=float)
        # Sustained turbulent crosswind gust between t = 4.6 s and t = 7.4 s
        if 4.6 <= t <= 7.4:
            env = np.sin(np.pi * (t - 4.6) / 2.8) ** 2
            wind = env * np.array(
                [
                    -1.6 + 0.35 * np.sin(9.0 * t),
                    2.45 + 0.40 * np.cos(7.5 * t),
                    -0.45 * np.sin(5.0 * t),
                ],
                dtype=float,
            )
        # Sharp external downward/lateral impulse at t = 8.4 s (e.g. vortex wake)
        if 8.35 <= t <= 8.65:
            pulse = np.sin(np.pi * (t - 8.35) / 0.30)
            f_ext = pulse * np.array([0.038, -0.042, -0.055], dtype=float)
        return wind, f_ext


class ObstacleCorridorMission:
    """Fast 3D diagonal traversal where two spherical obstacles block the nominal path."""

    name = "3D Obstacle-Avoidance Corridor (NMPC vs Firmware Lee/Mellinger)"
    duration = 7.0

    def __init__(self, params: CrazyflieParams | None = None) -> None:
        self.p = params or CrazyflieParams()
        self.initial_pos = np.array([-1.25, -0.85, 0.40], dtype=float)
        self.goal_pos = np.array([+1.25, +0.85, 1.10], dtype=float)
        # Two 3D spherical obstacles placed right along/near the straight-line chord!
        self.obstacles = [
            SphereObstacle(
                center=np.array([-0.42, -0.26, 0.64], dtype=float),
                radius=0.22,
                label="Pillar A",
            ),
            SphereObstacle(
                center=np.array([+0.44, +0.32, 0.88], dtype=float),
                radius=0.23,
                label="Pillar B",
            ),
        ]

    def _raw_pos_yaw(self, t: float) -> tuple[np.ndarray, float]:
        t = float(np.clip(t, 0.0, self.duration))
        if t < 0.5:
            return self.initial_pos.copy(), 0.59
        if t < 5.0:
            s, _, _, _ = _quintic_blend((t - 0.5) / 4.5)
            pos = (1.0 - s) * self.initial_pos + s * self.goal_pos
            return pos, 0.59
        return self.goal_pos.copy(), 0.59

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        eps = 2e-3
        p_m2, y_m2 = self._raw_pos_yaw(t - 2.0 * eps)
        p_m1, y_m1 = self._raw_pos_yaw(t - eps)
        p_0, y_0 = self._raw_pos_yaw(t)
        p_p1, y_p1 = self._raw_pos_yaw(t + eps)
        p_p2, y_p2 = self._raw_pos_yaw(t + 2.0 * eps)

        vel = (p_p1 - p_m1) / (2.0 * eps)
        acc = (p_p1 - 2.0 * p_0 + p_m1) / (eps * eps)
        jerk = (p_p2 - 2.0 * p_p1 + 2.0 * p_m1 - p_m2) / (2.0 * eps ** 3)
        yaw_rate = float((y_p1 - y_m1) / (2.0 * eps))
        return flat_outputs_to_full_ref(p_0, vel, acc, jerk, y_0, yaw_rate, self.p)

    def sample_horizon(self, t0: float, dt: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        x_refs = np.zeros((n_steps + 1, 13), dtype=float)
        u_refs = np.zeros((n_steps, 4), dtype=float)
        for k in range(n_steps + 1):
            xk, uk = self.sample(t0 + k * dt)
            x_refs[k] = xk
            if k < n_steps:
                u_refs[k] = uk
        return x_refs, u_refs

    def disturbance(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        wind = np.zeros(3, dtype=float)
        f_ext = np.zeros(3, dtype=float)
        if 1.5 <= t <= 4.5:
            wind = np.array([0.0, -0.65 * np.sin(np.pi * (t - 1.5) / 3.0), 0.0], dtype=float)
        return wind, f_ext


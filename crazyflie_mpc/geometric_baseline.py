"""Stock Crazyflie Firmware Geometric SE(3) Controller (`controller_lee.c` / `controller_mellinger.c`).

Faithful Python port of `src/modules/src/controller/controller_lee.c` (lines 46-255)
using exact firmware default gains and `controlModeForceTorque` output so we can benchmark
Constrained Nonlinear MPC against the stock non-predictive Crazyflie firmware controller.
"""

from __future__ import annotations

import numpy as np

from .dynamics import quat_normalize, quat_to_rotmat
from .params import CrazyflieParams


class FirmwareGeometricController:
    """Port of Bitcraze `controller_lee.c` running at ATTITUDE_RATE (500 Hz)."""

    def __init__(self, params: CrazyflieParams | None = None) -> None:
        self.p = params or CrazyflieParams()
        # Exact gains from `controller_lee.c:55-67`
        self.kpos_p = np.array([7.0, 7.0, 7.0], dtype=float)
        self.kpos_d = np.array([4.0, 4.0, 4.0], dtype=float)
        self.kpos_i = np.array([0.8, 0.8, 1.2], dtype=float)
        self.kr = np.array([0.007, 0.007, 0.008], dtype=float)
        self.komega = np.array([0.00115, 0.00115, 0.002], dtype=float)
        self.ki_att = np.array([0.03, 0.03, 0.03], dtype=float)
        self.J = self.p.inertia_diag.copy()

        self.i_err_pos = np.zeros(3, dtype=float)
        self.i_err_att = np.zeros(3, dtype=float)

    def reset(self) -> None:
        self.i_err_pos[:] = 0.0
        self.i_err_att[:] = 0.0

    def compute_control(
        self,
        x_est13: np.ndarray,
        x_ref13: np.ndarray,
        acc_ref: np.ndarray,
        jerk_ref: np.ndarray,
        yaw_des: float,
        yaw_rate_des: float,
        dt: float,
    ) -> tuple[float, np.ndarray]:
        pos = x_est13[0:3]
        vel = x_est13[3:6]
        quat = quat_normalize(x_est13[6:10])
        omega = x_est13[10:13]

        pos_d = x_ref13[0:3]
        vel_d = x_ref13[3:6]
        acc_d = acc_ref + np.array([0.0, 0.0, self.p.gravity], dtype=float)

        pos_e = np.clip(pos_d - pos, -100.0, 100.0)
        vel_e = np.clip(vel_d - vel, -100.0, 100.0)
        self.i_err_pos = np.clip(self.i_err_pos + dt * pos_e, -0.6, 0.6)

        F_d = acc_d + self.kpos_d * vel_e + self.kpos_p * pos_e + self.kpos_i * self.i_err_pos

        R = quat_to_rotmat(quat)
        z_body_world = R[:, 2]
        thrust_si = float(self.p.mass * np.dot(F_d, z_body_world))
        if thrust_si < 0.01:
            self.reset()
            thrust_si = max(0.0, thrust_si)

        norm_fd = float(np.linalg.norm(F_d))
        z_des = (F_d / norm_fd) if norm_fd > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=float)
        x_cdes = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0], dtype=float)
        z_cross_x = np.cross(z_des, x_cdes)
        norm_zx = float(np.linalg.norm(z_cross_x))
        y_des = (z_cross_x / norm_zx) if norm_zx > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=float)
        x_des = np.cross(y_des, z_des)
        R_des = np.column_stack((x_des, y_des, z_des))

        # SO(3) vee-map attitude error (`controller_lee.c:210-212`)
        e_RM = R_des.T @ R - R.T @ R_des
        e_R = 0.5 * np.array([e_RM[2, 1], e_RM[0, 2], e_RM[1, 0]], dtype=float)

        hw = np.zeros(3, dtype=float)
        if thrust_si > 1e-3:
            tmp = jerk_ref - np.dot(z_des, jerk_ref) * z_des
            hw = (self.p.mass / thrust_si) * tmp
        omega_des = np.array([-np.dot(hw, y_des), np.dot(hw, x_des), yaw_rate_des * z_des[2]], dtype=float)
        omega_r = R.T @ R_des @ omega_des
        omega_err = omega - omega_r

        self.i_err_att = np.clip(self.i_err_att + dt * e_R, -0.15, 0.15)

        torque = (
            -self.kr * e_R
            - self.komega * omega_err
            - self.ki_att * self.i_err_att
            + np.cross(omega, self.J * omega)
        )
        return thrust_si, torque


"""High-fidelity 6-DOF Crazyflie 2.1+ truth plant & firmware actuator pipeline.

Reproduces:
1. `powerDistributionForceTorque` (`power_distribution_quadrotor.c:95-117`)
2. `motorsCompensateBatteryVoltage` (`motors.c:180-222`) using exact Cardano cubic inversion
3. `powerDistributionCap` (`power_distribution_quadrotor.c:160-190`) preserving differential torque
4. Physical LiPo voltage sag, 16-bit PWM quantization, cubic V_motor -> thrust curve,
   and first-order brushed rotor spin-up dynamics (`controller_indi.h:69`).
5. Full 6-DOF SE(3) quaternion dynamics with non-diagonal inertia (`controller_brescianini.c:45-48`)
   and body-frame aerodynamic drag at CoP (`kalman_core.c:526-541`), integrated via RK4 at 1 kHz.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .params import CrazyflieParams


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    q_out = q / norm
    # Canonical hemisphere (qw >= 0)
    if q_out[0] < 0.0:
        q_out = -q_out
    return q_out


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of scalar-first quaternions [qw, qx, qy, qz]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Body-to-world rotation matrix R(q) matching `kalman_core.c:737-747`."""
    qw, qx, qy, qz = q
    return np.array(
        [
            [qw * qw + qx * qx - qy * qy - qz * qz, 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), qw * qw - qx * qx + qy * qy - qz * qz, 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), qw * qw - qx * qx - qy * qy + qz * qz],
        ],
        dtype=float,
    )


def quat_to_euler_rpy(q: np.ndarray) -> np.ndarray:
    """Standard ZYX intrinsic Euler angles [roll, pitch, yaw] in radians (FLU/ENU)."""
    qw, qx, qy, qz = q
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=float)


def euler_rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=float,
        )
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to canonical scalar-first quaternion [qw, qx, qy, qz]."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S
    return quat_normalize(np.array([qw, qx, qy, qz], dtype=float))


@dataclass
class ActuatorTelemetry:
    pwm: np.ndarray            # uint16 [0..65535] per motor
    motor_thrusts: np.ndarray  # actual physical rotor thrusts [N]
    cmd_thrusts: np.ndarray    # commanded rotor thrusts before lag [N]
    vbat: float                # instantaneous battery voltage [V]
    is_capped: bool            # whether powerDistributionCap triggered


class CrazyfliePlant:
    """17-state truth simulator of Crazyflie 2.1+ running at 1000 Hz."""

    def __init__(self, params: CrazyflieParams | None = None, seed: int = 42) -> None:
        self.p = params or CrazyflieParams()
        self.rng = np.random.default_rng(seed)
        self._J = self.p.inertia_full
        self._J_inv = np.linalg.inv(self._J)
        self._B = self.p.allocation_matrix
        self._B_inv = self.p.mixer_matrix

        # State vector x = [pos(3), vel(3), quat(4), omega(3), f_motor(4)] -> dim 17
        self.state = np.zeros(17, dtype=float)
        self.vbat_open_circuit = self.p.vbat_initial
        self.vbat_filtered = self.p.vbat_initial
        self.vbat_actual = self.p.vbat_initial
        self.reset()

    def reset(
        self,
        pos: np.ndarray | None = None,
        vel: np.ndarray | None = None,
        quat: np.ndarray | None = None,
        omega: np.ndarray | None = None,
    ) -> np.ndarray:
        self.state[:] = 0.0
        if pos is not None:
            self.state[0:3] = pos
        if vel is not None:
            self.state[3:6] = vel
        self.state[6:10] = quat_normalize(
            quat if quat is not None else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        )
        if omega is not None:
            self.state[10:13] = omega
        self.state[13:17] = self.p.hover_thrust_per_motor
        self.vbat_open_circuit = self.p.vbat_initial
        self.vbat_filtered = self.p.vbat_initial
        self.vbat_actual = self.p.vbat_initial
        return self.state.copy()

    # ------------------------------------------------------------------
    # Exact Firmware Power Distribution & Battery Voltage Compensation
    # ------------------------------------------------------------------
    def _firmware_compensate_battery(self, i_thrust_uncapped: np.ndarray, supply_voltage: float) -> np.ndarray:
        """Exact port of `motorsCompensateBatteryVoltage` (`motors.c:180-222`)."""
        if supply_voltage < 2.0:
            return np.zeros(4, dtype=float)

        c0, c1, c2, c3 = self.p.vmotor2thrust
        p_const = -c2 / (3.0 * c3)
        r_const = c1 / (3.0 * c3)
        r_minus_p2_cubed = (r_const - p_const * p_const) ** 3

        out = np.zeros(4, dtype=float)
        for i in range(4):
            thrust = (i_thrust_uncapped[i] / 65535.0) * self.p.thrust_max
            if thrust < self.p.thrust_min:
                out[i] = 0.0
            else:
                q_val = (p_const ** 3) + (c2 * c1 - 3.0 * c3 * (c0 - thrust)) / (6.0 * c3 * c3)
                disc = max(0.0, q_val * q_val + r_minus_p2_cubed)
                qrp = np.sqrt(disc)
                v_motor = np.cbrt(q_val + qrp) + np.cbrt(q_val - qrp) + p_const
                ratio = v_motor / supply_voltage
                out[i] = 65535.0 * ratio
        return out

    def _firmware_power_distribution_cap(self, bat_comp_uncapped: np.ndarray) -> tuple[np.ndarray, bool]:
        """Exact port of `powerDistributionCap` (`power_distribution_quadrotor.c:160-190`).

        Shifts all four motors down uniformly when saturated so roll/pitch/yaw differential
        torques are preserved over raw vertical thrust.
        """
        uncapped_i32 = np.trunc(bat_comp_uncapped).astype(np.int64)
        highest = int(np.max(uncapped_i32))
        is_capped = highest > self.p.pwm_max
        reduction = (highest - self.p.pwm_max) if is_capped else 0
        pwm = np.clip(uncapped_i32 - reduction, 0, self.p.pwm_max).astype(np.int64)
        return pwm, is_capped

    def _motor_voltage_to_steady_thrust(self, v_motor: np.ndarray) -> np.ndarray:
        """Forward physical cubic thrust curve (`platform_defaults_cf2.h:59-62`)."""
        c0, c1, c2, c3 = self.p.vmotor2thrust
        f_ss = c0 + v_motor * (c1 + v_motor * (c2 + v_motor * c3))
        # Below idle/zero PWM, thrust is zero
        f_ss = np.where(v_motor <= 0.05, 0.0, np.maximum(0.0, f_ss))
        return f_ss

    def apply_wrench_through_firmware(
        self, thrust_si: float, torque_body: np.ndarray, dt: float
    ) -> tuple[np.ndarray, ActuatorTelemetry]:
        """Run `powerDistributionForceTorque` -> `batteryCompensation` -> `powerDistributionCap`."""
        wrench = np.array([thrust_si, torque_body[0], torque_body[1], torque_body[2]], dtype=float)
        motor_forces = np.maximum(0.0, self._B_inv @ wrench)
        i_uncapped = (motor_forces / self.p.thrust_max) * 65535.0

        # Firmware LPF on battery voltage (`stabilizer.c:211-213`, b = 0.01 at 1 kHz)
        self.vbat_filtered += 0.01 * (self.vbat_actual - self.vbat_filtered)

        bat_comp = self._firmware_compensate_battery(i_uncapped, self.vbat_filtered)
        pwm, is_capped = self._firmware_power_distribution_cap(bat_comp)

        # Simulate realistic 1S LiPo discharge + ohmic voltage sag under load
        total_current_est = 7.5 * np.sum(self.state[13:17])  # ~2.1 A at hover, ~3.6 A full throttle
        self.vbat_open_circuit = max(3.35, self.vbat_open_circuit - 0.0022 * total_current_est * dt)
        self.vbat_actual = max(3.05, self.vbat_open_circuit - self.p.vbat_internal_res * total_current_est)

        # Physical motor terminal voltage and steady-state thrust
        v_motor = self.vbat_actual * (pwm.astype(float) / 65535.0)
        f_steady = self._motor_voltage_to_steady_thrust(v_motor)

        telemetry = ActuatorTelemetry(
            pwm=pwm,
            motor_thrusts=self.state[13:17].copy(),
            cmd_thrusts=f_steady,
            vbat=self.vbat_actual,
            is_capped=is_capped,
        )
        return f_steady, telemetry

    # ------------------------------------------------------------------
    # Continuous-Time 6-DOF Rigid-Body + Motor Lag ODE & RK4 Stepper
    # ------------------------------------------------------------------
    def _ode_rhs(
        self,
        x: np.ndarray,
        f_steady: np.ndarray,
        wind_vel_world: np.ndarray,
        ext_force_world: np.ndarray,
        ext_torque_body: np.ndarray,
    ) -> np.ndarray:
        vel = x[3:6]
        quat = quat_normalize(x[6:10])
        omega = x[10:13]
        f_mot = x[13:17]

        R = quat_to_rotmat(quat)
        wrench = self._B @ f_mot
        total_thrust = wrench[0]
        tau_mot = wrench[1:4]

        # Body-frame relative air velocity at Center of Pressure (`kalman_core.c:526-541`)
        v_rel_body = R.T @ (vel - wind_vel_world) + np.cross(omega, self.p.cop_offset)
        f_drag_body = -self.p.drag_coeff * v_rel_body
        tau_drag_body = np.cross(self.p.cop_offset, f_drag_body)

        # Translational acceleration in ENU world frame
        acc_world = (
            np.array([0.0, 0.0, -self.p.gravity], dtype=float)
            + (R @ (np.array([0.0, 0.0, total_thrust], dtype=float) + f_drag_body) + ext_force_world) / self.p.mass
        )

        # Quaternion kinematics: q_dot = 0.5 * q (x) [0, omega_B]
        q_dot = 0.5 * quat_mul(quat, np.array([0.0, omega[0], omega[1], omega[2]], dtype=float))

        # Euler rotational dynamics with full 3x3 inertia matrix: J * w_dot = tau - w x (J w)
        omega_dot = self._J_inv @ (
            tau_mot + tau_drag_body + ext_torque_body - np.cross(omega, self._J @ omega)
        )

        # First-order brushed DC motor + propeller spin-up lag
        f_mot_dot = (f_steady - f_mot) / self.p.motor_tau

        dx = np.empty_like(x)
        dx[0:3] = vel
        dx[3:6] = acc_world
        dx[6:10] = q_dot
        dx[10:13] = omega_dot
        dx[13:17] = f_mot_dot
        return dx

    def step(
        self,
        thrust_si: float,
        torque_body: np.ndarray,
        dt: float | None = None,
        wind_vel_world: np.ndarray | None = None,
        ext_force_world: np.ndarray | None = None,
        ext_torque_body: np.ndarray | None = None,
    ) -> ActuatorTelemetry:
        """Advance truth physics by one step (default 1 ms = 1000 Hz) using RK4."""
        if dt is None:
            dt = 1.0 / self.p.rate_main_loop
        w_vel = np.zeros(3, dtype=float) if wind_vel_world is None else wind_vel_world
        f_ext = np.zeros(3, dtype=float) if ext_force_world is None else ext_force_world
        t_ext = np.zeros(3, dtype=float) if ext_torque_body is None else ext_torque_body

        f_steady, telemetry = self.apply_wrench_through_firmware(thrust_si, torque_body, dt)

        x = self.state
        k1 = self._ode_rhs(x, f_steady, w_vel, f_ext, t_ext)
        k2 = self._ode_rhs(x + 0.5 * dt * k1, f_steady, w_vel, f_ext, t_ext)
        k3 = self._ode_rhs(x + 0.5 * dt * k2, f_steady, w_vel, f_ext, t_ext)
        k4 = self._ode_rhs(x + dt * k3, f_steady, w_vel, f_ext, t_ext)

        x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x_next[6:10] = quat_normalize(x_next[6:10])
        x_next[13:17] = np.clip(x_next[13:17], 0.0, 1.25 * self.p.thrust_max)

        # Ground contact constraint (z >= 0)
        if x_next[2] < 0.0:
            x_next[2] = 0.0
            if x_next[5] < 0.0:
                x_next[5] = 0.0

        self.state = x_next
        telemetry.motor_thrusts = self.state[13:17].copy()
        return telemetry

    def get_estimated_state13(self) -> np.ndarray:
        """Return 13D state [pos(3), vel(3), quat(4), omega(3)] with EKF/IMU noise."""
        x13 = self.state[0:13].copy()
        if not self.p.enable_sensor_noise:
            return x13

        x13[0:3] += self.rng.normal(0.0, self.p.pos_est_std, size=3)
        x13[3:6] += self.rng.normal(0.0, self.p.vel_est_std, size=3)
        dtheta = self.rng.normal(0.0, self.p.att_est_std, size=3)
        dq = np.array([1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]], dtype=float)
        x13[6:10] = quat_normalize(quat_mul(x13[6:10], dq))
        x13[10:13] += self.rng.normal(0.0, self.p.gyro_noise_std, size=3)
        return x13


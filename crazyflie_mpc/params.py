"""Physical, aerodynamic, and actuator constants extracted from bitcraze/crazyflie-firmware.

Source references inside `crazyflie-firmware`:
- Mass, arm length, cubic voltage-to-thrust polynomial, THRUST_MIN/MAX, THRUST2TORQUE:
  `src/platform/interface/platform_defaults_cf2.h` (lines 47-76, CONFIG_CRAZYFLIE_21_PLUS)
  `src/platform/interface/platform_defaults.h` (lines 52-83)
- Gravity constant:
  `src/utils/interface/physicalConstants.h` (line 29)
- Full 3x3 inertia tensor (including off-diagonal products of inertia):
  `src/modules/src/controller/controller_brescianini.c` (lines 45-48)
  `src/modules/src/controller/controller_lee.c` (line 53, ETHZ J. Foerster sys-ID)
- X-configuration motor force-torque mixing & capping:
  `src/modules/src/power_distribution_quadrotor.c` (lines 95-190)
- Battery voltage compensation (exact Cardano cubic inverse):
  `src/drivers/src/motors.c` (lines 180-222)
- Actuator dynamics & loop rates:
  `src/modules/interface/controller/controller_indi.h` (lines 69-71)
  `src/modules/interface/stabilizer_types.h` (lines 364-375)
"""

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass(frozen=True)
class CrazyflieParams:
    """Authentic Crazyflie 2.1+ physical and firmware parameters."""

    # --- Airframe & Environment (platform_defaults_cf2.h, physicalConstants.h) ---
    mass: float = 0.029                     # CF_MASS [kg] (29.0 g)
    arm_length: float = 0.046               # ARM_LENGTH [m] (46 mm center-to-motor)
    gravity: float = 9.81                   # GRAVITY_MAGNITUDE [m/s^2]

    # --- Inertia Tensor [kg * m^2] ---
    # Diagonal principal moments used by nominal controller models (controller_lee.c:53)
    inertia_diag: np.ndarray = field(
        default_factory=lambda: np.array([16.571710e-6, 16.655602e-6, 29.261652e-6], dtype=float)
    )
    # Full 3x3 symmetric inertia matrix with off-diagonal coupling for plant truth
    # (controller_brescianini.c:45-48)
    inertia_full: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [16.571710e-6, 0.83e-6, 0.72e-6],
                [0.83e-6, 16.655602e-6, 1.80e-6],
                [0.72e-6, 1.80e-6, 29.261652e-6],
            ],
            dtype=float,
        )
    )

    # --- Rotor & Propeller Characteristics (platform_defaults_cf2.h:68-76, CF 2.1+) ---
    thrust_min: float = 0.012817578393224994  # Minimum invertible flight thrust per rotor [N]
    thrust_max: float = 0.12                  # Maximum thrust per rotor [N] (0.48 N total)
    thrust2torque: float = 0.006992894899247  # THRUST2TORQUEyaw drag moment arm kappa [m]
    prop_radius: float = 0.0225               # 45mm propeller radius [m]

    # Cubic motor voltage [V] -> steady-state rotor thrust [N] curve:
    # thrust = c0 + c1*V + c2*V^2 + c3*V^3  (platform_defaults_cf2.h:69-72)
    vmotor2thrust: tuple[float, float, float, float] = (
        -0.02476537915958403,
        0.06523793527519485,
        -0.026792504967750107,
        0.006776789303971145,
    )

    # --- Brushed Coreless DC Motor & LiPo Battery Dynamics ---
    # First-order motor/rotor spin-up time constant (controller_indi.h:69 & Foerster ETHZ)
    motor_tau: float = 0.030                  # ~30 ms rotor spin-up lag [s]
    vbat_initial: float = 4.12                # Charged 1S 250mAh LiPo voltage [V]
    vbat_low_warn: float = 3.20               # DEFAULT_BAT_LOW_VOLTAGE [V]
    vbat_internal_res: float = 0.14           # Effective 1S LiPo + connector resistance [Ohm]
    pwm_max: int = 65535                      # UINT16_MAX

    # --- Body-Frame Aerodynamic Rotor Drag (kalman_core.c:526-541 & Foerster ETHZ) ---
    # Linear drag force in body frame: f_drag_B = -diag(drag_coeff) * v_rel_B [N]
    drag_coeff: np.ndarray = field(
        default_factory=lambda: np.array([0.0105, 0.0105, 0.0210], dtype=float)
    )
    cop_offset: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.004], dtype=float)
    )

    # --- Firmware Multi-Rate Stabilizer Loop Frequencies (stabilizer_types.h:364-375) ---
    rate_main_loop: int = 1000                # RATE_MAIN_LOOP (1 kHz physics & sensors)
    rate_attitude: int = 500                  # ATTITUDE_RATE (500 Hz body-rate damper & mixer)
    rate_mpc: int = 100                       # POSITION_RATE (100 Hz NMPC trajectory optimizer)

    # --- Realistic EKF State Estimation Noise (kalman_core_params_defaults.h) ---
    enable_sensor_noise: bool = True
    pos_est_std: float = 0.0025               # Lighthouse / Mocap EKF position std [m]
    vel_est_std: float = 0.008                # EKF velocity std [m/s]
    att_est_std: float = 0.002                # EKF roll/pitch/yaw std [rad]
    gyro_noise_std: float = 0.012             # BMI088 filtered gyro std [rad/s]

    @property
    def arm_xy(self) -> float:
        """X-configuration moment arm d = L / sqrt(2) (power_distribution_quadrotor.c:98)."""
        return 0.7071067811865475 * self.arm_length

    @property
    def hover_thrust_total(self) -> float:
        """Total hover thrust m * g [N]."""
        return self.mass * self.gravity

    @property
    def hover_thrust_per_motor(self) -> float:
        """Hover thrust per motor m * g / 4 [N]."""
        return 0.25 * self.hover_thrust_total

    @property
    def max_thrust_total(self) -> float:
        """Total maximum thrust 4 * THRUST_MAX [N] (powerDistributionGetMaxThrust)."""
        return 4.0 * self.thrust_max

    @property
    def allocation_matrix(self) -> np.ndarray:
        """4x4 Wrench allocation matrix B mapping [f1, f2, f3, f4]^T -> [T, tx, ty, tz]^T.

        Matches `powerDistributionForceTorque` in `power_distribution_quadrotor.c`:
          M1 (idx 0): Front-Right (+d, -d), CCW -> (-roll, -pitch, -yaw)
          M2 (idx 1): Back-Right  (-d, -d), CW  -> (-roll, +pitch, +yaw)
          M3 (idx 2): Back-Left   (-d, +d), CCW -> (+roll, +pitch, -yaw)
          M4 (idx 3): Front-Left  (+d, +d), CW  -> (+roll, -pitch, +yaw)
        """
        d = self.arm_xy
        k = self.thrust2torque
        return np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [-d, -d, +d, +d],
                [-d, +d, +d, -d],
                [-k, +k, -k, +k],
            ],
            dtype=float,
        )

    @property
    def mixer_matrix(self) -> np.ndarray:
        """Inverse allocation matrix B^{-1} mapping [T, tx, ty, tz]^T -> [f1, f2, f3, f4]^T.

        Identical to lines 99-107 of `power_distribution_quadrotor.c`.
        """
        d = self.arm_xy
        k = self.thrust2torque
        return 0.25 * np.array(
            [
                [1.0, -1.0 / d, -1.0 / d, -1.0 / k],
                [1.0, -1.0 / d, +1.0 / d, +1.0 / k],
                [1.0, +1.0 / d, +1.0 / d, -1.0 / k],
                [1.0, +1.0 / d, -1.0 / d, +1.0 / k],
            ],
            dtype=float,
        )

    @property
    def motor_positions_body(self) -> np.ndarray:
        """4x3 motor coordinates in FLU body frame (+X front, +Y left, +Z up) [m]."""
        d = self.arm_xy
        return np.array(
            [
                [+d, -d, 0.0],  # M1: Front-Right (CCW)
                [-d, -d, 0.0],  # M2: Back-Right  (CW)
                [-d, +d, 0.0],  # M3: Back-Left   (CCW)
                [+d, +d, 0.0],  # M4: Front-Left  (CW)
            ],
            dtype=float,
        )

    @property
    def drone_bounding_radius(self) -> float:
        """Bounding sphere radius of airframe + propellers [m]."""
        return math.hypot(self.arm_length, 0.01) + self.prop_radius


"""MuJoCo 3.10 Crazyflie 2.1+ Warehouse Arena, Firmware Actuators, LiDAR & Dual Depth Sensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import mujoco
import numpy as np

from crazyflie_mpc.dynamics import CrazyfliePlant, quat_normalize, quat_to_rotmat
from crazyflie_mpc.params import CrazyflieParams
from .textures import generate_dojo_textures


@dataclass
class SensorScan:
    sensor_pos: np.ndarray        # [3] world position of sensor origin [m]
    hit_points: np.ndarray        # [M, 3] world hit coordinates [m]
    ray_dirs_hit: np.ndarray      # [M, 3] unit directions of hits
    ray_dists_hit: np.ndarray     # [M] distances of hits [m]
    miss_endpoints: np.ndarray    # [K, 3] world endpoints of max-range free rays [m]
    front_beam_hits: np.ndarray   # [B, 3] subset of front camera/LiDAR hits for glowing beam viz


def build_dojo_mjcf(asset_dir: Path, params: CrazyflieParams) -> str:
    """Build MuJoCo XML with 'REALITY' warehouse (group 0), Crazyflie 2.1+ (group 1), and tactical grid (group 2)."""
    tex = generate_dojo_textures(asset_dir)
    d_phys = params.arm_xy          # 0.032527 m exact physical rotor arm
    kappa = params.thrust2torque    # 0.0069929 m exact yaw drag-to-thrust ratio
    ixx, iyy, izz = params.inertia_diag

    # Visual airframe scale (massless group=1 visual geoms so 9cm nano-drone is clearly visible in 5m yard)
    vis_scale = 2.35
    dv = d_phys * vis_scale

    return f"""
<mujoco model="crazyflie_21_dojo">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.001" gravity="0 0 -{params.gravity}" integrator="RK4" density="1.225" viscosity="1.8e-5"/>

  <visual>
    <global offwidth="960" offheight="720" fovy="46"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.34 0.35 0.38" diffuse="0.42 0.41 0.38" specular="0.18 0.18 0.18"/>
    <map znear="0.03" zfar="28.0" haze="0.18"/>
    <rgba haze="0.72 0.77 0.82 1"/>
  </visual>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.62 0.73 0.84" rgb2="0.22 0.28 0.36" width="256" height="256"/>
    <texture name="ground_tex" type="2d" file="{tex['ground']}"/>
    <texture name="container_tex" type="cube" file="{tex['container']}"/>
    <texture name="crate_tex" type="cube" file="{tex['crate']}"/>
    <texture name="tactical_tex" type="2d" file="{tex['tactical_grid']}"/>

    <material name="mat_ground" texture="ground_tex" texrepeat="5 4" reflectance="0.06" shininess="0.18" specular="0.15"/>
    <material name="mat_container" texture="container_tex" reflectance="0.08" shininess="0.35" specular="0.28"/>
    <material name="mat_crate" texture="crate_tex" reflectance="0.03" shininess="0.15" specular="0.12"/>
    <material name="mat_rock" rgba="0.46 0.40 0.34 1" reflectance="0.02" shininess="0.10" specular="0.08"/>
    <material name="mat_rock_dark" rgba="0.35 0.31 0.27 1" reflectance="0.02" shininess="0.08" specular="0.06"/>
    <material name="mat_concrete" rgba="0.58 0.59 0.58 1" reflectance="0.04" shininess="0.12" specular="0.10"/>
    <material name="mat_tactical" texture="tactical_tex" texrepeat="10 8" reflectance="0.0" shininess="0.0" specular="0.0"/>
  </asset>

  <worldbody>
    <!-- Sun & fill lights -->
    <light name="sun" directional="true" castshadow="true" pos="-1.0 -2.5 5.5" dir="0.22 0.38 -0.89"
           diffuse="0.86 0.82 0.75" specular="0.28 0.26 0.24" ambient="0.12 0.13 0.15"/>
    <light name="sky_fill" directional="true" castshadow="false" pos="1.5 2.0 4.0" dir="-0.25 -0.35 -0.90"
           diffuse="0.22 0.28 0.36" specular="0.05 0.05 0.06"/>

    <!-- ==================== GROUP 0: PHYSICAL 'REALITY' WORLD ==================== -->
    <geom name="yard_floor" type="plane" size="4.0 3.2 0.1" material="mat_ground" group="0" condim="3" friction="0.9 0.01 0.001"/>

    <!-- Takeoff & Goal Pads (subtle physical markers, group 0) -->
    <geom name="pad_start" type="cylinder" pos="-1.85 -0.78 0.006" size="0.22 0.006" rgba="0.20 0.55 0.72 0.85" group="0"/>
    <geom name="pad_goal" type="cylinder" pos="1.85 0.72 0.006" size="0.24 0.006" rgba="0.18 0.78 0.45 0.85" group="0"/>

    <!-- Green Corrugated Shipping Container Wall along North edge -->
    <geom name="shipping_container" type="box" pos="0.0 1.78 0.82" size="2.95 0.18 0.82" material="mat_container" group="0"/>
    <geom name="yard_curb_west" type="box" pos="-2.75 0.0 0.22" size="0.10 1.85 0.22" material="mat_concrete" group="0"/>

    <!-- Uneven low rocky terrain slabs & gravel mounds (scanned into 4cm elevation map!) -->
    <geom name="rock_slab_1" type="box" pos="-1.25 -0.30 0.045" euler="0.03 -0.02 0.35" size="0.34 0.26 0.045" material="mat_rock" group="0"/>
    <geom name="rock_slab_2" type="box" pos="-0.25 0.48 0.06" euler="-0.02 0.04 -0.28" size="0.42 0.30 0.06" material="mat_rock_dark" group="0"/>
    <geom name="rock_slab_3" type="box" pos="0.85 -0.42 0.055" euler="0.02 0.03 0.52" size="0.38 0.28 0.055" material="mat_rock" group="0"/>
    <geom name="rock_slab_4" type="box" pos="1.32 0.18 0.05" euler="-0.03 0.02 -0.40" size="0.30 0.24 0.05" material="mat_rock_dark" group="0"/>

    <!-- Tall Obstacle Cluster 1: Rocky Outcrop & Crate at (-0.98, -0.52) -->
    <geom name="boulder_1a" type="box" pos="-0.98 -0.52 0.44" euler="0 0 0.22" size="0.24 0.22 0.44" material="mat_crate" group="0"/>
    <geom name="boulder_1b" type="box" pos="-0.76 -0.76 0.27" euler="0.04 -0.03 0.55" size="0.17 0.15 0.27" material="mat_rock_dark" group="0"/>

    <!-- Tall Obstacle Cluster 2: South Concrete Barrier (0.15, -1.36) -->
    <geom name="barrier_south" type="box" pos="0.15 -1.36 0.48" euler="0 0 -0.12" size="0.30 0.20 0.48" material="mat_concrete" group="0"/>

    <!-- Tall Obstacle Cluster 3: North-East Crate Stack (+1.18, +1.18) -->
    <geom name="crate_ne_base" type="box" pos="1.18 1.18 0.46" euler="0 0 -0.18" size="0.26 0.25 0.46" material="mat_crate" group="0"/>
    <geom name="rock_ne_side" type="box" pos="0.92 1.38 0.26" euler="0 0 0.42" size="0.18 0.15 0.26" material="mat_rock" group="0"/>

    <!-- Dynamic Surprise Shipping Crate (drops onto active route!) -->
    <body name="surprise_crate" pos="0.34 0.16 9.0">
      <freejoint name="crate_joint"/>
      <inertial pos="0 0 0" mass="4.5" diaginertia="0.35 0.35 0.30"/>
      <geom name="surprise_crate_geom" type="box" size="0.25 0.26 0.46" material="mat_crate" group="0" condim="3" friction="0.95 0.02 0.002"/>
    </body>

    <!-- ==================== GROUP 2: TACTICAL FLOOR ('WHAT THE DRONE KNOWS') ==================== -->
    <geom name="tactical_floor" type="plane" pos="0 0 -0.002" size="4.0 3.2 0.1" material="mat_tactical"
          group="2" contype="0" conaffinity="0"/>

    <!-- ==================== GROUP 1: BITCRAZE CRAZYFLIE 2.1+ ==================== -->
    <body name="cf2" pos="-1.85 -0.78 0.055">
      <freejoint name="cf2_root"/>
      <!-- Exact Crazyflie 2.1+ physical mass & principal inertia (platform_defaults_cf2.h & controller_lee.c) -->
      <inertial pos="0 0 0" mass="{params.mass}" diaginertia="{ixx} {iyy} {izz}"/>

      <!-- Physical collision shell (only collides with group 0 physical ground/obstacles) -->
      <geom name="cf2_col" type="sphere" size="0.052" pos="0 0 0" rgba="0 0 0 0" group="4" contype="1" conaffinity="1"/>

      <!-- Exact Physical Rotor Force/Torque Sites at +/- 32.53 mm -->
      <site name="m1_site" pos="{d_phys} -{d_phys} 0" size="0.004" group="4"/>
      <site name="m2_site" pos="-{d_phys} -{d_phys} 0" size="0.004" group="4"/>
      <site name="m3_site" pos="-{d_phys} {d_phys} 0" size="0.004" group="4"/>
      <site name="m4_site" pos="{d_phys} {d_phys} 0" size="0.004" group="4"/>

      <!-- Crisp Visual Airframe (group 1, zero mass/collision, visible in both Reality & Brain views) -->
      <geom type="box" pos="0 0 0" size="{0.024*vis_scale} {0.018*vis_scale} 0.008" rgba="0.14 0.16 0.19 1" group="1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 0.013" size="{0.016*vis_scale} {0.012*vis_scale} 0.007" rgba="0.68 0.72 0.76 1" group="1" contype="0" conaffinity="0"/>
      <!-- Multi-ranger + AI-Deck LiDAR/Depth Turret -->
      <geom type="cylinder" pos="0 0 0.026" size="{0.011*vis_scale} 0.009" rgba="0.10 0.12 0.15 1" group="1" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0 0 0.035" size="{0.009*vis_scale}" rgba="0.16 0.62 0.85 1" group="1" contype="0" conaffinity="0"/>
      <!-- Front camera lens indicator (+X) -->
      <geom type="box" pos="{0.024*vis_scale} 0 0.006" size="0.006 0.012 0.006" rgba="0.12 0.88 0.55 1" group="1" contype="0" conaffinity="0"/>

      <!-- X-configuration carbon arms -->
      <geom type="capsule" fromto="{dv} -{dv} 0 -{dv} {dv} 0" size="0.0045" rgba="0.20 0.22 0.25 1" group="1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="-{dv} -{dv} 0 {dv} {dv} 0" size="0.0045" rgba="0.20 0.22 0.25 1" group="1" contype="0" conaffinity="0"/>

      <!-- 4 Brushed Coreless Motor Cans & Translucent Rotor Discs -->
      <geom type="cylinder" pos="{dv} -{dv} 0.004" size="0.0085 0.011" rgba="0.76 0.78 0.82 1" group="1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="-{dv} -{dv} 0.004" size="0.0085 0.011" rgba="0.76 0.78 0.82 1" group="1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="-{dv} {dv} 0.004" size="0.0085 0.011" rgba="0.76 0.78 0.82 1" group="1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{dv} {dv} 0.004" size="0.0085 0.011" rgba="0.76 0.78 0.82 1" group="1" contype="0" conaffinity="0"/>

      <geom name="prop_1" type="cylinder" pos="{dv} -{dv} 0.016" size="{0.0225*vis_scale} 0.0018" rgba="0.20 0.82 0.96 0.42" group="1" contype="0" conaffinity="0"/>
      <geom name="prop_2" type="cylinder" pos="-{dv} -{dv} 0.016" size="{0.0225*vis_scale} 0.0018" rgba="0.96 0.62 0.24 0.42" group="1" contype="0" conaffinity="0"/>
      <geom name="prop_3" type="cylinder" pos="-{dv} {dv} 0.016" size="{0.0225*vis_scale} 0.0018" rgba="0.20 0.82 0.96 0.42" group="1" contype="0" conaffinity="0"/>
      <geom name="prop_4" type="cylinder" pos="{dv} {dv} 0.016" size="{0.0225*vis_scale} 0.0018" rgba="0.96 0.62 0.24 0.42" group="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <!-- Exact Crazyflie 2.1+ X-Configuration Rotor Actuators (power_distribution_quadrotor.c) -->
  <actuator>
    <!-- M1 Front-Right CCW -> +Fz, -Tz -->
    <general name="m1" site="m1_site" gear="0 0 1 0 0 -{kappa}" ctrllimited="true" ctrlrange="0 {params.thrust_max}"/>
    <!-- M2 Back-Right CW   -> +Fz, +Tz -->
    <general name="m2" site="m2_site" gear="0 0 1 0 0 {kappa}" ctrllimited="true" ctrlrange="0 {params.thrust_max}"/>
    <!-- M3 Back-Left CCW   -> +Fz, -Tz -->
    <general name="m3" site="m3_site" gear="0 0 1 0 0 -{kappa}" ctrllimited="true" ctrlrange="0 {params.thrust_max}"/>
    <!-- M4 Front-Left CW   -> +Fz, +Tz -->
    <general name="m4" site="m4_site" gear="0 0 1 0 0 {kappa}" ctrllimited="true" ctrlrange="0 {params.thrust_max}"/>
  </actuator>
</mujoco>
"""


class CrazyflieMuJoCoDojo:
    """High-fidelity MuJoCo 3.10 Crazyflie 2.1+ World + Firmware Actuators + LiDAR/Depth Suite."""

    def __init__(
        self,
        asset_dir: Path,
        params: CrazyflieParams | None = None,
        seed: int = 42,
        delay_steps: tuple[int, ...] = (0,),
        delay_switch_prob: float = 0.25,
        dt_outer_ms: float = 50.0,
    ) -> None:
        self.p = params or CrazyflieParams()
        self.rng = np.random.default_rng(seed)
        self.delay_steps = tuple(sorted({int(d) for d in delay_steps})) or (0,)
        self.delay_max = max(self.delay_steps)
        self.delay_switch_prob = float(delay_switch_prob)
        self.dt_outer_ms = float(dt_outer_ms)
        self._cmd_ring: list[np.ndarray] = []
        self.current_delay_steps: int = self.delay_steps[0]
        self.current_delay_ms: float = self.current_delay_steps * self.dt_outer_ms
        xml_str = build_dojo_mjcf(asset_dir, self.p)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)

        self.cf2_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cf2")
        self.crate_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "surprise_crate")

        cf2_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cf2_root")
        crate_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "crate_joint")
        self.cf2_qpos_adr = self.model.jnt_qposadr[cf2_jnt]
        self.cf2_dof_adr = self.model.jnt_dofadr[cf2_jnt]
        self.crate_qpos_adr = self.model.jnt_qposadr[crate_jnt]
        self.crate_dof_adr = self.model.jnt_dofadr[crate_jnt]

        # Firmware actuator & battery pipeline helper (reusing exact Cardano cubic inverse + motor lag)
        self._fw_helper = CrazyfliePlant(params=self.p, seed=seed)
        self.motor_thrusts = np.full(4, self.p.hover_thrust_per_motor, dtype=float)
        self.motor_pwm = np.zeros(4, dtype=np.int64)
        self.vbat = self.p.vbat_initial
        self.crate_dropped = False

        # Precompute local ray directions for:
        # 1) 360-deg 3D LiDAR dome (Livox MID-360 style)
        # 2) Front Depth Camera (+X) and Rear Depth Camera (-X)
        self._lidar_local_dirs = self._build_lidar_dome_dirs()
        self._front_cam_dirs = self._build_depth_frustum_dirs(forward_sign=+1.0, pitch_deg=-15.0)
        self._rear_cam_dirs = self._build_depth_frustum_dirs(forward_sign=-1.0, pitch_deg=-15.0)
        self._ray_geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # Hit ONLY group 0 ('REALITY')
        self._scan_phase = 0.0

        self.reset()

    @staticmethod
    def _build_lidar_dome_dirs() -> np.ndarray:
        az = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
        el = np.deg2rad(np.array([-34.0, -22.0, -12.0, -4.0, 4.0, 12.0, 22.0]))
        dirs = []
        for e in el:
            ce, se = np.cos(e), np.sin(e)
            for a in az:
                dirs.append([ce * np.cos(a), ce * np.sin(a), se])
        return np.array(dirs, dtype=np.float64)

    @staticmethod
    def _build_depth_frustum_dirs(forward_sign: float, pitch_deg: float) -> np.ndarray:
        # 16 x 11 stereo depth grid (72 deg HFOV x 50 deg VFOV)
        u_tan = np.linspace(-np.tan(np.deg2rad(36.0)), np.tan(np.deg2rad(36.0)), 16)
        v_tan = np.linspace(-np.tan(np.deg2rad(25.0)), np.tan(np.deg2rad(25.0)), 11)
        cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
        R_pitch = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=float)
        dirs = []
        for vt in v_tan:
            for ut in u_tan:
                raw = np.array([1.0, ut, vt], dtype=float)
                raw /= np.linalg.norm(raw)
                pitched = R_pitch @ raw
                if forward_sign < 0.0:
                    pitched[0] = -pitched[0]
                    pitched[1] = -pitched[1]
                dirs.append(pitched)
        return np.array(dirs, dtype=np.float64)

    def reset(self, start_pos: np.ndarray | None = None, start_yaw: float = 0.40) -> None:
        mujoco.mj_resetData(self.model, self.data)
        p0 = start_pos if start_pos is not None else np.array([-1.85, -0.78, 0.055], dtype=float)
        q0 = np.array([np.cos(0.5 * start_yaw), 0.0, 0.0, np.sin(0.5 * start_yaw)], dtype=float)
        self.data.qpos[self.cf2_qpos_adr : self.cf2_qpos_adr + 3] = p0
        self.data.qpos[self.cf2_qpos_adr + 3 : self.cf2_qpos_adr + 7] = q0

        # Park surprise crate high out-of-range until drop trigger
        self.data.qpos[self.crate_qpos_adr : self.crate_qpos_adr + 3] = [0.34, 0.16, 12.0]
        self.data.qpos[self.crate_qpos_adr + 3 : self.crate_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.crate_dropped = False

        self._fw_helper.reset(pos=p0, quat=q0)
        self.motor_thrusts[:] = self.p.hover_thrust_per_motor
        self.vbat = self.p.vbat_initial
        self._cmd_ring = [np.zeros(3, dtype=float) for _ in range(max(1, self.delay_max) + 2)]
        self.current_delay_steps = self.delay_steps[0]
        self.current_delay_ms = self.current_delay_steps * self.dt_outer_ms
        mujoco.mj_forward(self.model, self.data)

    def push_and_sample_delayed_cmd(self, acc_cmd: np.ndarray) -> tuple[np.ndarray, int]:
        """Queue an outer acceleration packet and return the delayed packet received by the drone."""
        self._cmd_ring.append(np.asarray(acc_cmd, dtype=float).copy())
        if len(self._cmd_ring) > max(8, self.delay_max + 4):
            self._cmd_ring.pop(0)
        if len(self.delay_steps) > 1 and self.rng.random() < self.delay_switch_prob:
            self.current_delay_steps = int(self.rng.choice(self.delay_steps))
        self.current_delay_ms = self.current_delay_steps * self.dt_outer_ms
        return self._cmd_ring[-1 - self.current_delay_steps].copy(), self.current_delay_steps

    def trigger_crate_drop(self, drop_xy: tuple[float, float] = (0.30, 0.14)) -> None:
        """Drop a physical 4.5 kg wooden crate onto the active flight corridor."""
        if self.crate_dropped:
            return
        self.crate_dropped = True
        yaw = 0.18
        self.data.qpos[self.crate_qpos_adr : self.crate_qpos_adr + 3] = [drop_xy[0], drop_xy[1], 1.15]
        self.data.qpos[self.crate_qpos_adr + 3 : self.crate_qpos_adr + 7] = [
            np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)
        ]
        self.data.qvel[self.crate_dof_adr : self.crate_dof_adr + 6] = [0.0, 0.0, -2.6, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

    def hold_crate_parked(self) -> None:
        if not self.crate_dropped:
            self.data.qpos[self.crate_qpos_adr : self.crate_qpos_adr + 3] = [0.34, 0.16, 12.0]
            self.data.qvel[self.crate_dof_adr : self.crate_dof_adr + 6] = 0.0

    def get_true_state13(self) -> np.ndarray:
        """Return [pos(3), vel_world(3), quat_wxyz(4), omega_body(3)]."""
        pos = self.data.qpos[self.cf2_qpos_adr : self.cf2_qpos_adr + 3].copy()
        quat = quat_normalize(self.data.qpos[self.cf2_qpos_adr + 3 : self.cf2_qpos_adr + 7].copy())
        # For a MuJoCo freejoint, qvel[0:3] is linear velocity in WORLD frame, qvel[3:6] is angular vel in BODY frame
        vel_w = self.data.qvel[self.cf2_dof_adr : self.cf2_dof_adr + 3].copy()
        omega_b = self.data.qvel[self.cf2_dof_adr + 3 : self.cf2_dof_adr + 6].copy()
        return np.concatenate([pos, vel_w, quat, omega_b])

    def get_estimated_state13(self) -> np.ndarray:
        x = self.get_true_state13()
        if not self.p.enable_sensor_noise:
            return x
        x[0:3] += self.rng.normal(0.0, self.p.pos_est_std, 3)
        x[3:6] += self.rng.normal(0.0, self.p.vel_est_std, 3)
        x[10:13] += self.rng.normal(0.0, self.p.gyro_noise_std, 3)
        return x

    def step_physics_1khz(
        self,
        thrust_si: float,
        torque_body: np.ndarray,
        wind_world: np.ndarray | None = None,
    ) -> None:
        """Execute 1 ms firmware actuator mixing + Cardano V_bat comp + 30ms motor lag + MuJoCo RK4 step."""
        dt = self.model.opt.timestep
        self.hold_crate_parked()

        # Sync firmware helper motor state and run exact Bitcraze firmware mixer + Cardano V_bat + PWM cap
        self._fw_helper.state[13:17] = self.motor_thrusts
        f_steady, telem = self._fw_helper.apply_wrench_through_firmware(thrust_si, torque_body, dt)
        self.motor_pwm = telem.pwm
        self.vbat = telem.vbat

        # First-order coreless brushed DC motor lag (tau_m = 30 ms, controller_indi.h:69)
        alpha = dt / self.p.motor_tau
        self.motor_thrusts = np.clip(
            self.motor_thrusts + alpha * (f_steady - self.motor_thrusts),
            0.0,
            self.p.thrust_max,
        )
        self.data.ctrl[0:4] = self.motor_thrusts

        # Body-frame linear rotor aerodynamic drag + external crosswind (kalman_core.c:526-541)
        x = self.get_true_state13()
        R = quat_to_rotmat(x[6:10])
        v_wind = wind_world if wind_world is not None else np.zeros(3)
        v_rel_b = R.T @ (x[3:6] - v_wind)
        f_drag_w = R @ (-self.p.drag_coeff * v_rel_b)
        self.data.xfrc_applied[self.cf2_body_id, 0:3] = f_drag_w
        self.data.xfrc_applied[self.cf2_body_id, 3:6] = 0.0

        mujoco.mj_step(self.model, self.data)
        self.hold_crate_parked()

    def scan_lidar_and_depth(self) -> SensorScan:
        """Cast 360-deg 3D LiDAR + Front & Rear Depth Cameras via MuJoCo C BVH (`mj_multiRay`)."""
        x = self.get_true_state13()
        R = quat_to_rotmat(x[6:10])
        sensor_origin = x[0:3] + R @ np.array([0.0, 0.0, 0.035], dtype=float)

        # Non-repetitive azimuth rotation for 360 LiDAR (Livox rosette effect -> dense 4cm fill)
        self._scan_phase = (self._scan_phase + 0.037) % (2.0 * np.pi)
        ca_p, sa_p = np.cos(self._scan_phase), np.sin(self._scan_phase)
        R_spin = np.array([[ca_p, -sa_p, 0.0], [sa_p, ca_p, 0.0], [0.0, 0.0, 1.0]], dtype=float)

        lidar_w = (R @ R_spin @ self._lidar_local_dirs.T).T
        front_w = (R @ self._front_cam_dirs.T).T
        rear_w = (R @ self._rear_cam_dirs.T).T

        all_dirs = np.vstack([front_w, rear_w, lidar_w])
        n_front = len(front_w)
        n_total = len(all_dirs)
        cutoff = 2.55

        geomid = np.full(n_total, -1, dtype=np.int32)
        dist = np.full(n_total, -1.0, dtype=np.float64)
        mujoco.mj_multiRay(
            self.model,
            self.data,
            sensor_origin.astype(np.float64),
            all_dirs.flatten(),
            self._ray_geomgroup,
            True,
            self.cf2_body_id,
            geomid,
            dist,
            None,
            n_total,
            cutoff,
        )

        hit_mask = (geomid >= 0) & (dist > 0.06) & (dist < cutoff)
        miss_mask = ~hit_mask

        # Add realistic millimeter ToF / stereo depth range noise on hits
        noisy_dist = dist[hit_mask] + self.rng.normal(0.0, 0.007, int(np.sum(hit_mask)))
        noisy_dist = np.clip(noisy_dist, 0.06, cutoff)
        hit_dirs = all_dirs[hit_mask]
        hit_pts = sensor_origin[None, :] + noisy_dist[:, None] * hit_dirs

        # Subsample miss rays for fast free-space ray clearing
        miss_dirs = all_dirs[miss_mask][::2]
        miss_pts = sensor_origin[None, :] + (cutoff * 0.92) * miss_dirs

        # Select ~28 front depth / forward LiDAR hit points for the glowing scan-fan visualization
        front_hits_mask = hit_mask[:n_front]
        if np.any(front_hits_mask):
            fh_dirs = front_w[front_hits_mask]
            fh_dist = dist[:n_front][front_hits_mask]
            fh_pts = sensor_origin[None, :] + fh_dist[:, None] * fh_dirs
            stride = max(1, len(fh_pts) // 28)
            viz_beams = fh_pts[::stride]
        else:
            viz_beams = np.empty((0, 3), dtype=float)

        return SensorScan(
            sensor_pos=sensor_origin,
            hit_points=hit_pts,
            ray_dirs_hit=hit_dirs,
            ray_dists_hit=noisy_dist,
            miss_endpoints=miss_pts,
            front_beam_hits=viz_beams,
        )

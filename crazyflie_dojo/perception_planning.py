"""Real-time 4 cm Voxel/Elevation Mapper, Dynamic A* Replanner, MPPI Rollouts & 100 Hz OSQP Convex MPC."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import time
import numpy as np
import osqp
from scipy import sparse
from scipy.ndimage import distance_transform_edt

from crazyflie_mpc.dynamics import quat_normalize, quat_to_rotmat
from crazyflie_mpc.params import CrazyflieParams
from .mujoco_world import SensorScan


@dataclass
class ReplanEvent:
    t: float
    reason: str
    solve_ms: float
    n_waypoints: int


class VoxelElevationGrid4cm:
    """4 cm resolution 2.5D/3D occupancy & terrain elevation grid ('WHAT THE CRAZYFLIE KNOWS')."""

    def __init__(
        self,
        xlim: tuple[float, float] = (-2.60, 2.60),
        ylim: tuple[float, float] = (-1.84, 1.84),
        res: float = 0.04,
    ) -> None:
        self.xmin, self.xmax = xlim
        self.ymin, self.ymax = ylim
        self.res = res
        self.nx = int(round((self.xmax - self.xmin) / res))
        self.ny = int(round((self.ymax - self.ymin) / res))

        self.known = np.zeros((self.nx, self.ny), dtype=bool)
        self.log_odds = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.elev_ground = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.obs_top = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.dist_to_obs = np.full((self.nx, self.ny), 9.9, dtype=np.float32)

        # Cell centers [nx, ny, 2]
        xs = self.xmin + (np.arange(self.nx) + 0.5) * res
        ys = self.ymin + (np.arange(self.ny) + 0.5) * res
        self.cell_x = xs
        self.cell_y = ys

    def world_to_ij(self, xy: np.ndarray) -> np.ndarray:
        ix = np.floor((xy[..., 0] - self.xmin) / self.res).astype(np.int32)
        iy = np.floor((xy[..., 1] - self.ymin) / self.res).astype(np.int32)
        return np.stack([ix, iy], axis=-1)

    def in_bounds(self, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        return (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

    def seed_launch_pad(self, start_xy: np.ndarray, radius: float = 0.34) -> None:
        xx, yy = np.meshgrid(self.cell_x, self.cell_y, indexing="ij")
        mask = (xx - start_xy[0]) ** 2 + (yy - start_xy[1]) ** 2 <= radius * radius
        self.known[mask] = True
        self.log_odds[mask] = -2.0
        self.update_distance_field()

    def integrate_scan(self, scan: SensorScan) -> None:
        """Fuse 360 LiDAR + Front/Rear Depth hits & free-space rays into the 4 cm grid."""
        origin = scan.sensor_pos

        # 1. Ray-marching free space along hit & miss rays (vectorized 14 samples along each ray)
        if len(scan.hit_points) > 0 or len(scan.miss_endpoints) > 0:
            endpoints = (
                np.vstack([scan.hit_points, scan.miss_endpoints])
                if len(scan.hit_points) > 0 and len(scan.miss_endpoints) > 0
                else (scan.hit_points if len(scan.hit_points) > 0 else scan.miss_endpoints)
            )
            # Sample interior points (up to 90% of ray length so we don't clear the hit surface itself)
            fracs = np.linspace(0.10, 0.88, 13, dtype=np.float32)
            pts_ray = origin[None, None, :] + fracs[None, :, None] * (endpoints[:, None, :] - origin[None, None, :])
            pts_flat = pts_ray.reshape(-1, 3)

            # Rays passing above ground (> 0.03 m) and below ceiling (< 1.25 m) reveal known space
            valid_z = (pts_flat[:, 2] > 0.03) & (pts_flat[:, 2] < 1.25)
            pts_v = pts_flat[valid_z]
            ij = self.world_to_ij(pts_v[:, :2])
            ib = self.in_bounds(ij[:, 0], ij[:, 1])
            ix_f, iy_f = ij[ib, 0], ij[ib, 1]
            z_f = pts_v[ib, 2]

            self.known[ix_f, iy_f] = True
            # Rays passing through flight altitude band [0.24, 0.78] clear occupancy log-odds
            flight_band = (z_f >= 0.24) & (z_f <= 0.78)
            if np.any(flight_band):
                np.add.at(self.log_odds, (ix_f[flight_band], iy_f[flight_band]), -0.22)

        # 2. Endpoint surface hits: separate traversable rocky ground (z <= 0.19 m) vs tall obstacles (z > 0.19 m)
        if len(scan.hit_points) > 0:
            hp = scan.hit_points
            ij_h = self.world_to_ij(hp[:, :2])
            ib_h = self.in_bounds(ij_h[:, 0], ij_h[:, 1])
            hp = hp[ib_h]
            ix_h, iy_h = ij_h[ib_h, 0], ij_h[ib_h, 1]

            self.known[ix_h, iy_h] = True

            ground_mask = hp[:, 2] <= 0.19
            if np.any(ground_mask):
                gx, gy, gz = ix_h[ground_mask], iy_h[ground_mask], np.maximum(0.0, hp[ground_mask, 2])
                np.maximum.at(self.elev_ground, (gx, gy), gz.astype(np.float32))

            obs_mask = (hp[:, 2] > 0.19) & (hp[:, 2] < 1.65)
            if np.any(obs_mask):
                ox, oy, oz = ix_h[obs_mask], iy_h[obs_mask], hp[obs_mask, 2]
                np.add.at(self.log_odds, (ox, oy), 1.75)
                np.maximum.at(self.obs_top, (ox, oy), oz.astype(np.float32))

        np.clip(self.log_odds, -4.0, 6.5, out=self.log_odds)
        # Clear obstacle top where log_odds decayed back below occupied threshold
        cleared = self.log_odds < 0.55
        self.obs_top[cleared] = 0.0
        self.update_distance_field()

    @property
    def occupied_mask(self) -> np.ndarray:
        return self.log_odds >= 0.85

    def update_distance_field(self) -> None:
        occ = self.occupied_mask
        if np.any(occ):
            self.dist_to_obs = (distance_transform_edt(~occ) * self.res).astype(np.float32)
        else:
            self.dist_to_obs.fill(9.9)

    def query_clearance(self, xy: np.ndarray) -> np.ndarray:
        """Query obstacle clearance distance [m] for array of [..., 2] XY points."""
        ij = self.world_to_ij(xy)
        ix = np.clip(ij[..., 0], 0, self.nx - 1)
        iy = np.clip(ij[..., 1], 0, self.ny - 1)
        oob = ~self.in_bounds(ij[..., 0], ij[..., 1])
        return np.where(oob, np.float32(0.02), self.dist_to_obs[ix, iy])


class DynamicAStarPlanner:
    """Fast 8-connected Octile A* Planner on the 4 cm Grid with Line-of-Sight Smoothing."""

    def __init__(self, grid: VoxelElevationGrid4cm, safety_radius: float = 0.24, soft_radius: float = 0.46) -> None:
        self.grid = grid
        self.base_safety_radius = safety_radius
        self.base_soft_radius = soft_radius
        self.safety_radius = safety_radius
        self.soft_radius = soft_radius
        self.active_path_3d: np.ndarray = np.empty((0, 3), dtype=float)
        self.last_solve_ms: float = 0.0
        self.replan_events: list[ReplanEvent] = []

    def set_conformal_margin(self, margin_m: float) -> None:
        """Inflate obstacle clearance bounds gently by online ACI conformal tube slack."""
        m = float(np.clip(margin_m, 0.0, 0.07))
        self.safety_radius = self.base_safety_radius + 0.5 * m
        self.soft_radius = self.base_soft_radius + m

    def path_is_blocked(self, drone_xy: np.ndarray, lookahead_m: float = 1.85) -> bool:
        if len(self.active_path_3d) < 2:
            return True
        dists_from_drone = np.linalg.norm(self.active_path_3d[:, :2] - drone_xy[None, :], axis=1)
        nearest_idx = int(np.argmin(dists_from_drone))
        if dists_from_drone[nearest_idx] > 0.34:
            return True
        ahead_pts = self.active_path_3d[nearest_idx:, :2]
        rel_d = np.linalg.norm(ahead_pts - drone_xy[None, :], axis=1)
        check_pts = ahead_pts[rel_d <= lookahead_m]
        if len(check_pts) == 0:
            return False
        clearances = self.grid.query_clearance(check_pts)
        return bool(np.any(clearances < self.safety_radius - 0.015))

    def plan(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        sim_t: float,
        reason: str = "REPLAN",
        cruise_z: float = 0.52,
    ) -> np.ndarray:
        t0 = time.perf_counter()
        g = self.grid
        nx, ny = g.nx, g.ny

        s_ij = g.world_to_ij(start_xyz[:2])
        g_ij = g.world_to_ij(goal_xyz[:2])
        sx, sy = int(np.clip(s_ij[0], 1, nx - 2)), int(np.clip(s_ij[1], 1, ny - 2))
        gx, gy = int(np.clip(g_ij[0], 1, nx - 2)), int(np.clip(g_ij[1], 1, ny - 2))

        dist_field = g.dist_to_obs
        blocked = dist_field < self.safety_radius
        # Always allow escaping immediate start cell if marginally close
        blocked[max(0, sx - 2) : sx + 3, max(0, sy - 2) : sy + 3] = False
        blocked[max(0, gx - 1) : gx + 2, max(0, gy - 1) : gy + 2] = False

        # Traversal penalty per cell: smooth clearance buffer + mild unexplored-cell penalty
        prox = np.clip((self.soft_radius - dist_field) / max(1e-4, self.soft_radius - self.safety_radius), 0.0, 1.0)
        cell_penalty = 1.0 + 3.6 * (prox ** 2) + np.where(g.known, 0.0, 0.16)

        start_id = sx * ny + sy
        goal_id = gx * ny + gy
        inf = 1e12
        g_score = np.full(nx * ny, inf, dtype=np.float64)
        parent = np.full(nx * ny, -1, dtype=np.int32)
        g_score[start_id] = 0.0

        # 8-connected neighbors (dx, dy, step_len)
        nbrs = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356),
        ]
        blocked_flat = blocked.ravel()
        pen_flat = cell_penalty.ravel()

        open_heap: list[tuple[float, int]] = [(0.0, start_id)]
        found = False

        # Weighted A* (epsilon=1.18) on 4 cm grid -> <10 ms replan latency
        while open_heap:
            f_cur, cur = heapq.heappop(open_heap)
            if cur == goal_id:
                found = True
                break
            cx, cy = divmod(cur, ny)
            cur_g = g_score[cur]

            for dx, dy, step_cost in nbrs:
                nx_i = cx + dx
                ny_i = cy + dy
                if nx_i <= 0 or nx_i >= nx - 1 or ny_i <= 0 or ny_i >= ny - 1:
                    continue
                nid = nx_i * ny + ny_i
                if blocked_flat[nid]:
                    continue
                tentative = cur_g + step_cost * pen_flat[nid]
                if tentative < g_score[nid]:
                    g_score[nid] = tentative
                    parent[nid] = cur
                    adx = abs(gx - nx_i)
                    ady = abs(gy - ny_i)
                    h = (adx + ady) + (1.41421356 - 2.0) * min(adx, ady)
                    heapq.heappush(open_heap, (tentative + 1.18 * h, nid))

        if not found:
            # Fallback straight line if completely boxed in
            raw_xy = np.vstack([start_xyz[:2], goal_xyz[:2]])
        else:
            idx_chain = []
            c = goal_id
            while c != -1:
                ix_c, iy_c = divmod(c, ny)
                idx_chain.append([g.cell_x[ix_c], g.cell_y[iy_c]])
                c = int(parent[c])
            idx_chain.reverse()
            raw_xy = np.array(idx_chain, dtype=float)
            raw_xy[0] = start_xyz[:2]
            raw_xy[-1] = goal_xyz[:2]

        smooth_xy = self._shortcut_and_smooth(raw_xy)

        # Build terrain-aware 3D altitude profile along the smoothed 2D route
        seg_d = np.linalg.norm(np.diff(smooth_xy, axis=0), axis=1)
        arc_s = np.concatenate([[0.0], np.cumsum(seg_d)])
        total_len = max(1e-4, arc_s[-1])

        z_prof = np.full(len(smooth_xy), cruise_z, dtype=float)
        # Add terrain ground clearance over scanned rocky slabs
        ij_p = g.world_to_ij(smooth_xy)
        ix_p = np.clip(ij_p[:, 0], 0, nx - 1)
        iy_p = np.clip(ij_p[:, 1], 0, ny - 1)
        z_prof = np.maximum(z_prof, g.elev_ground[ix_p, iy_p] + 0.44)

        # Smooth blend from current drone z at s=0 and toward goal_xyz[2] at end
        z_start_blend = np.exp(-arc_s / 0.32)
        z_end_blend = np.exp(-(total_len - arc_s) / 0.35)
        z_prof = (
            z_start_blend * max(0.32, start_xyz[2])
            + (1.0 - z_start_blend) * ((1.0 - z_end_blend) * z_prof + z_end_blend * goal_xyz[2])
        )

        self.active_path_3d = np.column_stack([smooth_xy, z_prof])
        self.last_solve_ms = (time.perf_counter() - t0) * 1000.0
        self.replan_events.append(
            ReplanEvent(t=sim_t, reason=reason, solve_ms=self.last_solve_ms, n_waypoints=len(self.active_path_3d))
        )
        return self.active_path_3d

    def _line_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        dist = float(np.linalg.norm(b - a))
        n_samples = max(3, int(np.ceil(dist / 0.035)))
        u = np.linspace(0.0, 1.0, n_samples)[:, None]
        pts = a[None, :] + u * (b - a)[None, :]
        clr = self.grid.query_clearance(pts)
        return bool(np.all(clr >= self.safety_radius + 0.035))

    def _shortcut_and_smooth(self, raw_xy: np.ndarray) -> np.ndarray:
        if len(raw_xy) <= 2:
            u = np.linspace(0.0, 1.0, 25)[:, None]
            return raw_xy[0:1] + u * (raw_xy[-1:] - raw_xy[0:1])

        # Greedy line-of-sight string-pulling keeping generous obstacle buffer
        anchors = [raw_xy[0]]
        i = 0
        n = len(raw_xy)
        while i < n - 1:
            best_j = i + 1
            for j in range(min(n - 1, i + 26), i + 1, -1):
                if self._line_clear(raw_xy[i], raw_xy[j]):
                    best_j = j
                    break
            anchors.append(raw_xy[best_j])
            i = best_j
        anchors_arr = np.array(anchors, dtype=float)

        # Resample densely every 5 cm and apply moving-average corner rounding
        seg = np.linalg.norm(np.diff(anchors_arr, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        if total < 1e-4:
            return anchors_arr
        n_pts = max(12, int(np.ceil(total / 0.05)))
        s_grid = np.linspace(0.0, total, n_pts)
        xs = np.interp(s_grid, cum, anchors_arr[:, 0])
        ys = np.interp(s_grid, cum, anchors_arr[:, 1])
        dense = np.column_stack([xs, ys])

        # 3 passes of interior corner smoothing (preserving start & goal endpoints)
        for _ in range(4):
            if len(dense) > 4:
                cand = dense.copy()
                cand[1:-1] = 0.25 * dense[:-2] + 0.50 * dense[1:-1] + 0.25 * dense[2:]
                ok = self.grid.query_clearance(cand) >= self.safety_radius + 0.01
                dense = np.where(ok[:, None], cand, dense)
        return dense


class MPPILocalPlanner:
    """Sampling-based Model Predictive Path Integral (MPPI) local trajectory rollout generator."""

    def __init__(self, grid: VoxelElevationGrid4cm, n_rollouts: int = 24, horizon_steps: int = 12, dt: float = 0.08) -> None:
        self.grid = grid
        self.K = n_rollouts
        self.H = horizon_steps
        self.dt = dt
        self.rng = np.random.default_rng(101)
        self.last_rollouts: np.ndarray = np.zeros((self.K, self.H + 1, 3), dtype=float)
        self.best_traj_pos: np.ndarray = np.zeros((self.H + 1, 3), dtype=float)
        self.best_traj_vel: np.ndarray = np.zeros((self.H + 1, 3), dtype=float)

    def compute_local_reference(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        astar_path: np.ndarray,
        goal_xyz: np.ndarray,
        v_nominal: float = 0.96,
        conformal_margin: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample K kinodynamic 3D rollouts around A* route and return optimal MPPI reference."""
        H, K, dt = self.H, self.K, self.dt
        margin = float(np.clip(conformal_margin, 0.0, 0.07))

        # Extract moving reference points along A* path starting at closest point
        dists = np.linalg.norm(astar_path[:, :2] - pos[:2], axis=1)
        i0 = int(np.argmin(dists))
        rem_path = astar_path[i0:]
        if len(rem_path) >= 2:
            seg = np.linalg.norm(np.diff(rem_path, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
        else:
            rem_path = np.vstack([pos, goal_xyz])
            cum = np.array([0.0, float(np.linalg.norm(goal_xyz - pos))])

        dist_to_goal = float(np.linalg.norm(goal_xyz - pos))
        lead = 0.08 * float(np.clip(dist_to_goal / 0.35, 0.0, 1.0))
        s_targets = np.minimum(cum[-1], np.arange(H + 1) * v_nominal * dt + lead)
        ref_pts = np.column_stack([
            np.interp(s_targets, cum, rem_path[:, 0]),
            np.interp(s_targets, cum, rem_path[:, 1]),
            np.interp(s_targets, cum, rem_path[:, 2]),
        ])
        ref_vels = np.gradient(ref_pts, dt, axis=0)
        if dist_to_goal < 0.15:
            ref_vels *= dist_to_goal / 0.15

        # Generate K smooth correlated velocity/acceleration perturbations (0th rollout = zero noise)
        noise_acc = self.rng.normal(0.0, [1.45, 1.45, 0.50], size=(K, H, 3))
        noise_acc[0] = 0.0
        if dist_to_goal < 0.30:
            noise_acc *= dist_to_goal / 0.30
        # Temporal smoothing across horizon
        for h in range(1, H):
            noise_acc[:, h, :] = 0.62 * noise_acc[:, h - 1, :] + 0.38 * noise_acc[:, h, :]

        roll_pos = np.zeros((K, H + 1, 3), dtype=float)
        roll_vel = np.zeros((K, H + 1, 3), dtype=float)
        roll_pos[:, 0, :] = pos
        roll_vel[:, 0, :] = vel

        kp_nom = 7.6
        kd_nom = 4.9
        for h in range(H):
            acc_nom = kp_nom * (ref_pts[h + 1] - roll_pos[:, h, :]) + kd_nom * (ref_vels[h + 1] - roll_vel[:, h, :])
            acc_tot = np.clip(acc_nom + noise_acc[:, h, :], [-3.8, -3.8, -2.5], [3.8, 3.8, 3.0])
            v_next = roll_vel[:, h, :] + dt * acc_tot
            spd_xy = np.linalg.norm(v_next[:, :2], axis=1, keepdims=True)
            scale_xy = np.minimum(1.0, 1.05 / np.maximum(1e-6, spd_xy))
            v_next[:, :2] *= scale_xy
            roll_vel[:, h + 1, :] = v_next
            roll_pos[:, h + 1, :] = roll_pos[:, h, :] + dt * v_next
            roll_pos[:, h + 1, 2] = np.clip(roll_pos[:, h + 1, 2], 0.16, 1.05)

        # Vectorized cost evaluation across all K x (H+1) states (inflated by conformal safety margin)
        track_err = np.sum((roll_pos - ref_pts[None, :, :]) ** 2 * np.array([14.0, 14.0, 20.0]), axis=-1)
        clr = self.grid.query_clearance(roll_pos[:, 1:, :2])  # [K, H]
        hard_r = 0.21 + 0.5 * margin
        soft_r = 0.42 + margin
        collision_cost = np.where(clr < hard_r, 900.0 + 2500.0 * (hard_r - clr), 0.0)
        buffer_cost = np.where(clr < soft_r, 28.0 * ((soft_r - clr) / max(0.21, hard_r)) ** 2, 0.0)
        ctrl_cost = 0.08 * np.sum(noise_acc ** 2, axis=-1)

        total_cost = (
            np.sum(track_err[:, 1:] + collision_cost + buffer_cost + ctrl_cost, axis=1)
            + 2.5 * track_err[:, -1]
        )

        # Exponentially weighted MPPI combination
        lam = 4.5
        shifted = total_cost - np.min(total_cost)
        weights = np.exp(-shifted / lam)
        weights /= np.sum(weights) + 1e-12

        opt_pos = np.tensordot(weights, roll_pos, axes=(0, 0))
        opt_vel = np.tensordot(weights, roll_vel, axes=(0, 0))

        self.last_rollouts = roll_pos
        self.best_traj_pos = opt_pos
        self.best_traj_vel = opt_vel
        return opt_pos, opt_vel, roll_pos


class SO3AttitudeInnerLoop:
    """Shared 500 Hz Bitcraze firmware SO(3) attitude & gyro controller (`controller_lee.c:160-250`)."""

    def __init__(self, params: CrazyflieParams | None = None, initial_yaw: float = 0.40) -> None:
        self.p = params or CrazyflieParams()
        self._i_err_att = np.zeros(3, dtype=float)
        self.kr = np.array([0.007, 0.007, 0.008], dtype=float)
        self.komega = np.array([0.00115, 0.00115, 0.002], dtype=float)
        self.ki_att = np.array([0.03, 0.03, 0.03], dtype=float)
        self._last_thrust = self.p.hover_thrust_total
        self.yaw_des = float(initial_yaw)

    def reset(self, yaw_des: float = 0.40) -> None:
        self._i_err_att[:] = 0.0
        self._last_thrust = self.p.hover_thrust_total
        self.yaw_des = float(yaw_des)

    def update_yaw_target(
        self, pos_xy: np.ndarray, look_xy: np.ndarray, goal_xy: np.ndarray, max_step_rad: float = 0.045
    ) -> None:
        look_vec = look_xy - pos_xy
        if np.linalg.norm(look_vec) < 0.12:
            look_vec = goal_xy - pos_xy
        if np.linalg.norm(look_vec) > 0.06:
            target_yaw = float(np.arctan2(look_vec[1], look_vec[0]))
            dyaw = (target_yaw - self.yaw_des + np.pi) % (2.0 * np.pi) - np.pi
            self.yaw_des = float(self.yaw_des + np.clip(dyaw, -max_step_rad, max_step_rad))

    def compute_wrench(
        self, acc_cmd: np.ndarray, x_est13: np.ndarray, dt_att: float = 0.002
    ) -> tuple[float, np.ndarray]:
        quat = quat_normalize(x_est13[6:10])
        omega = x_est13[10:13]
        R = quat_to_rotmat(quat)

        f_vec = self.p.mass * (acc_cmd + np.array([0.0, 0.0, self.p.gravity]))
        thrust_si = float(np.clip(np.dot(f_vec, R[:, 2]), 4.0 * self.p.thrust_min, 4.0 * self.p.thrust_max))
        self._last_thrust = thrust_si

        fnorm = float(np.linalg.norm(f_vec))
        z_des = (f_vec / fnorm) if fnorm > 1e-6 else np.array([0.0, 0.0, 1.0])
        x_c = np.array([np.cos(self.yaw_des), np.sin(self.yaw_des), 0.0])
        zx = np.cross(z_des, x_c)
        nzx = float(np.linalg.norm(zx))
        y_des = (zx / nzx) if nzx > 1e-6 else np.array([-np.sin(self.yaw_des), np.cos(self.yaw_des), 0.0])
        x_des = np.cross(y_des, z_des)
        R_des = np.column_stack([x_des, y_des, z_des])

        e_RM = R_des.T @ R - R.T @ R_des
        e_R = 0.5 * np.array([e_RM[2, 1], e_RM[0, 2], e_RM[1, 0]])
        self._i_err_att = np.clip(self._i_err_att + dt_att * e_R, -0.12, 0.12)

        J_d = self.p.inertia_diag
        torque = (
            -self.kr * e_R
            - self.komega * omega
            - self.ki_att * self._i_err_att
            + np.cross(omega, J_d * omega)
        )
        return thrust_si, torque


class ConvexMPC100Hz:
    """100 Hz OSQP Convex MPC + Momentum Disturbance Observer + 500 Hz Firmware Attitude/Rate Loop."""

    def __init__(self, params: CrazyflieParams | None = None, horizon_steps: int = 16, dt: float = 0.04) -> None:
        self.p = params or CrazyflieParams()
        self.N = horizon_steps
        self.dt = dt
        self.nx = 6
        self.nu = 3

        # Momentum disturbance observer state (airborne z > 0.12 m)
        self.f_dist_est = np.zeros(3, dtype=float)
        self._p_hat_mom: np.ndarray | None = None
        self._prev_t: float | None = None

        self._so3 = SO3AttitudeInnerLoop(self.p, initial_yaw=0.40)
        self._i_err_att = self._so3._i_err_att
        self.kr = self._so3.kr
        self.komega = self._so3.komega
        self.ki_att = self._so3.ki_att
        self._last_thrust = self._so3._last_thrust

        self.last_solve_ms = 0.0
        self.last_pred_pos = np.zeros((self.N + 1, 3), dtype=float)
        self.last_acc_opt = np.zeros(3, dtype=float)

        self._setup_osqp()

    @property
    def yaw_des(self) -> float:
        return self._so3.yaw_des

    @yaw_des.setter
    def yaw_des(self, val: float) -> None:
        self._so3.yaw_des = float(val)

    def _setup_osqp(self) -> None:
        N, nx, nu, dt = self.N, self.nx, self.nu, self.dt
        drag_m = self.p.drag_coeff / self.p.mass

        # Discrete linear dynamics x_{k+1} = A_d x_k + B_d u_k + d_k
        A_d = np.eye(nx)
        A_d[0, 3] = dt
        A_d[1, 4] = dt
        A_d[2, 5] = dt
        A_d[3, 3] = 1.0 - drag_m[0] * dt
        A_d[4, 4] = 1.0 - drag_m[1] * dt
        A_d[5, 5] = 1.0 - drag_m[2] * dt

        B_d = np.zeros((nx, nu))
        B_d[0, 0] = 0.5 * dt * dt
        B_d[1, 1] = 0.5 * dt * dt
        B_d[2, 2] = 0.5 * dt * dt
        B_d[3, 0] = dt
        B_d[4, 1] = dt
        B_d[5, 2] = dt
        self._A_d = A_d
        self._B_d = B_d

        # Decision vector z = [x_0..x_N, u_0..u_{N-1}] of dim (N+1)*6 + N*3
        n_x_vars = (N + 1) * nx
        n_u_vars = N * nu
        n_vars = n_x_vars + n_u_vars
        self._n_x_vars = n_x_vars
        self._n_vars = n_vars

        Q_diag = np.array([165.0, 165.0, 210.0, 22.0, 22.0, 28.0])
        Qf_diag = 3.2 * Q_diag
        R_diag = np.array([2.2, 2.2, 2.8])
        R_du = np.array([8.5, 8.5, 10.0])
        self._Q_diag = Q_diag
        self._Qf_diag = Qf_diag

        P_rows, P_cols, P_vals = [], [], []
        for k in range(N + 1):
            qd = Qf_diag if k == N else Q_diag
            base = k * nx
            for i in range(nx):
                P_rows.append(base + i)
                P_cols.append(base + i)
                P_vals.append(qd[i])

        for k in range(N):
            ubase = n_x_vars + k * nu
            for i in range(nu):
                diag_v = R_diag[i] + (R_du[i] if k == 0 else 0.0) + (R_du[i] if k < N - 1 else 0.0)
                if k > 0:
                    diag_v = R_diag[i] + R_du[i] + (R_du[i] if k < N - 1 else 0.0)
                P_rows.append(ubase + i)
                P_cols.append(ubase + i)
                P_vals.append(diag_v)
            if k < N - 1:
                unext = n_x_vars + (k + 1) * nu
                for i in range(nu):
                    P_rows.extend([ubase + i, unext + i])
                    P_cols.extend([unext + i, ubase + i])
                    P_vals.extend([-R_du[i], -R_du[i]])

        P = sparse.csc_matrix((P_vals, (P_rows, P_cols)), shape=(n_vars, n_vars))

        # Constraints:
        # 1) Equality dynamics: x_0 = x_init,  x_{k+1} - A_d x_k - B_d u_k = d_dist (dim (N+1)*nx)
        # 2) Input box bounds: u_min <= u_k <= u_max (dim N*nu)
        A_eq_blocks = []
        # k = 0: I * x_0 = x_init
        row0 = sparse.hstack([
            sparse.eye(nx, format="csc"),
            sparse.csc_matrix((nx, n_vars - nx)),
        ])
        A_eq_blocks.append(row0)
        for k in range(N):
            # -A_d x_k + I x_{k+1} - B_d u_k = d_k
            cols = []
            if k > 0:
                cols.append(sparse.csc_matrix((nx, k * nx)))
            cols.append(sparse.csc_matrix(-A_d))
            cols.append(sparse.eye(nx, format="csc"))
            rem_x = (N - 1 - k) * nx
            if rem_x > 0:
                cols.append(sparse.csc_matrix((nx, rem_x)))
            if k > 0:
                cols.append(sparse.csc_matrix((nx, k * nu)))
            cols.append(sparse.csc_matrix(-B_d))
            rem_u = (N - 1 - k) * nu
            if rem_u > 0:
                cols.append(sparse.csc_matrix((nx, rem_u)))
            A_eq_blocks.append(sparse.hstack(cols))

        A_eq = sparse.vstack(A_eq_blocks, format="csc")
        A_u = sparse.hstack([
            sparse.csc_matrix((n_u_vars, n_x_vars)),
            sparse.eye(n_u_vars, format="csc"),
        ])
        A_full = sparse.vstack([A_eq, A_u], format="csc")

        self._l_vec = np.zeros(n_x_vars + n_u_vars, dtype=float)
        self._u_vec = np.zeros(n_x_vars + n_u_vars, dtype=float)
        u_min_tile = np.tile(np.array([-4.0, -4.0, -4.2]), N)
        u_max_tile = np.tile(np.array([+4.0, +4.0, +5.8]), N)
        self._l_vec[n_x_vars:] = u_min_tile
        self._u_vec[n_x_vars:] = u_max_tile

        q_zero = np.zeros(n_vars, dtype=float)
        self.prob = osqp.OSQP()
        self.prob.setup(
            P=P,
            q=q_zero,
            A=A_full,
            l=self._l_vec,
            u=self._u_vec,
            warm_start=True,
            verbose=False,
            eps_abs=1e-3,
            eps_rel=1e-3,
            max_iter=200,
        )

    def _update_disturbance_observer(self, t: float, x_est13: np.ndarray) -> None:
        if x_est13[2] < 0.12:
            self._prev_t = t
            self._p_hat_mom = self.p.mass * x_est13[3:6]
            self.f_dist_est *= 0.90
            return
        if self._prev_t is None or self._p_hat_mom is None:
            self._prev_t = t
            self._p_hat_mom = self.p.mass * x_est13[3:6]
            return
        dt_obs = t - self._prev_t
        if dt_obs <= 1e-5:
            return
        R = quat_to_rotmat(quat_normalize(x_est13[6:10]))
        v_b = R.T @ x_est13[3:6]
        f_drag_b = -self.p.drag_coeff * v_b
        f_nom_w = np.array([0.0, 0.0, -self.p.mass * self.p.gravity]) + R @ (
            np.array([0.0, 0.0, self._last_thrust]) + f_drag_b
        )
        p_meas = self.p.mass * x_est13[3:6]
        self._p_hat_mom = self._p_hat_mom + dt_obs * (f_nom_w + self.f_dist_est)
        self.f_dist_est = np.clip(5.0 * (p_meas - self._p_hat_mom), -0.10, 0.10)
        self._prev_t = t

    def solve_100hz(
        self,
        t: float,
        x_est13: np.ndarray,
        mppi_pos: np.ndarray,
        mppi_vel: np.ndarray,
        goal_xyz: np.ndarray,
    ) -> np.ndarray:
        """Solve 100 Hz OSQP Convex MPC (~0.5 ms) and update optimal acceleration & heading."""
        t0 = time.perf_counter()
        self._update_disturbance_observer(t, x_est13)

        N, nx, dt = self.N, self.nx, self.dt
        x0 = x_est13[0:6].copy()

        # Interpolate MPPI trajectory onto the 16-step MPC horizon
        t_mppi = np.arange(len(mppi_pos)) * 0.08
        t_mpc = np.arange(N + 1) * dt
        xref = np.zeros((N + 1, nx), dtype=float)
        for d_i in range(3):
            xref[:, d_i] = np.interp(t_mpc, t_mppi, mppi_pos[:, d_i])
            xref[:, 3 + d_i] = np.interp(t_mpc, t_mppi, mppi_vel[:, d_i])

        q_vec = np.zeros(self._n_vars, dtype=float)
        for k in range(N + 1):
            qd = self._Qf_diag if k == N else self._Q_diag
            q_vec[k * nx : (k + 1) * nx] = -qd * xref[k]

        # Equality RHS with online estimated disturbance acceleration
        d_acc = self.f_dist_est / self.p.mass
        d_step = np.array([
            0.5 * dt * dt * d_acc[0],
            0.5 * dt * dt * d_acc[1],
            0.5 * dt * dt * d_acc[2],
            dt * d_acc[0],
            dt * d_acc[1],
            dt * d_acc[2],
        ])
        self._l_vec[0:nx] = x0
        self._u_vec[0:nx] = x0
        for k in range(N):
            idx0 = (k + 1) * nx
            self._l_vec[idx0 : idx0 + nx] = d_step
            self._u_vec[idx0 : idx0 + nx] = d_step

        self.prob.update(q=q_vec, l=self._l_vec, u=self._u_vec)
        res = self.prob.solve()

        if res.info.status_val in (1, 2) and res.x is not None:
            sol = res.x
            x_pred = sol[: self._n_x_vars].reshape(N + 1, nx)
            u_opt = sol[self._n_x_vars : self._n_x_vars + 3].copy()
            self.last_pred_pos = x_pred[:, 0:3].copy()
            self.last_acc_opt = u_opt
        else:
            self.last_acc_opt = 3.5 * (xref[1, 0:3] - x0[0:3]) + 2.2 * (xref[1, 3:6] - x0[3:6])
            self.last_pred_pos = xref[:, 0:3].copy()

        # Smooth coordinated heading so front depth camera looks along travel / goal direction
        look_vec = xref[min(5, N), 0:2] - x0[0:2]
        if np.linalg.norm(look_vec) < 0.12:
            look_vec = goal_xyz[0:2] - x0[0:2]
        if np.linalg.norm(look_vec) > 0.06:
            target_yaw = float(np.arctan2(look_vec[1], look_vec[0]))
            dyaw = (target_yaw - self.yaw_des + np.pi) % (2.0 * np.pi) - np.pi
            self.yaw_des = float(self.yaw_des + np.clip(dyaw, -0.045, 0.045))

        self.last_solve_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_acc_opt

    def compute_500hz_attitude_wrench(self, x_est13: np.ndarray, dt_att: float = 0.002) -> tuple[float, np.ndarray]:
        """500 Hz Bitcraze firmware SO(3) attitude & gyro controller (`controller_lee.c:160-250`)."""
        thrust_si, torque = self._so3.compute_wrench(self.last_acc_opt, x_est13, dt_att=dt_att)
        self._last_thrust = thrust_si
        return thrust_si, torque

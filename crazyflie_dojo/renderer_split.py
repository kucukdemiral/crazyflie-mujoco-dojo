"""Split-Screen MuJoCo 3.10 OpenGL Renderer: 'REALITY' (Left) vs 'WHAT THE CRAZYFLIE KNOWS' (Right)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .perception_planning import VoxelElevationGrid4cm


class SplitScreenDojoRenderer:
    """Hardware-accelerated dual-pass OpenGL renderer synchronized to a single MjvCamera."""

    def __init__(self, model: mujoco.MjModel, panel_size: int = 680) -> None:
        self.model = model
        self.W = panel_size
        self.H = panel_size
        self.renderer = mujoco.Renderer(model, height=self.H, width=self.W, max_geom=9500)

        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [-0.9, -0.2, 0.32]
        self.cam.distance = 2.75
        self.cam.azimuth = 42.0
        self.cam.elevation = -26.5

        # Scene option for LEFT ('REALITY'): show group 0 (warehouse/crates) + group 1 (Crazyflie)
        self.opt_reality = mujoco.MjvOption()
        self.opt_reality.geomgroup[:] = [1, 1, 0, 0, 0, 0]

        # Scene option for RIGHT ('WHAT THE DRONE KNOWS'): hide group 0, show group 1 + group 2 tactical grid
        self.opt_brain = mujoco.MjvOption()
        self.opt_brain.geomgroup[:] = [0, 1, 1, 0, 0, 0]

        self._ident_mat = np.eye(3, dtype=np.float64).flatten()
        self._cam_lookat_smooth: np.ndarray | None = None
        self._font_title = self._load_font(19, bold=True)
        self._font_sub = self._load_font(13, bold=False)
        self._font_mono = self._load_font(13, mono=True)
        self._font_alert = self._load_font(15, bold=True)

    @staticmethod
    def _load_font(size: int, bold: bool = False, mono: bool = False):
        candidates = []
        if mono:
            candidates = [
                "/System/Library/Fonts/SFNSMono.ttf",
                "/System/Library/Fonts/Menlo.ttc",
                "/Library/Fonts/Courier New.ttf",
            ]
        elif bold:
            candidates = [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        else:
            candidates = [
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        for p in candidates:
            if Path(p).exists():
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
        return ImageFont.load_default()

    def update_chase_camera(self, drone_pos: np.ndarray, t: float) -> None:
        """Smooth elevated quarter-chase camera framing drone in lower-left and route ahead in upper-right."""
        target = np.array([
            drone_pos[0] + 0.58,
            drone_pos[1] + 0.22,
            0.34,
        ], dtype=float)
        # Clamp lookat softly inside arena so borders remain nicely framed
        target[0] = float(np.clip(target[0], -1.35, 1.35))
        target[1] = float(np.clip(target[1], -0.45, 0.55))

        if self._cam_lookat_smooth is None:
            self._cam_lookat_smooth = target.copy()
        else:
            self._cam_lookat_smooth = 0.88 * self._cam_lookat_smooth + 0.12 * target

        self.cam.lookat[:] = self._cam_lookat_smooth
        self.cam.distance = 2.68
        self.cam.azimuth = 44.0 + 4.0 * np.sin(0.25 * t)
        self.cam.elevation = -26.5

    def _add_capsule(self, p1: np.ndarray, p2: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
        scn = self.renderer.scene
        if scn.ngeom >= scn.maxgeom - 2:
            return
        if float(np.linalg.norm(p2 - p1)) < 1e-4:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            self._ident_mat,
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            radius,
            p1.astype(np.float64),
            p2.astype(np.float64),
        )
        g.emission = 0.55
        scn.ngeom += 1

    def _add_box(self, size_xyz: np.ndarray, pos_xyz: np.ndarray, rgba: np.ndarray, emission: float = 0.22) -> None:
        scn = self.renderer.scene
        if scn.ngeom >= scn.maxgeom - 2:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_BOX,
            size_xyz.astype(np.float64),
            pos_xyz.astype(np.float64),
            self._ident_mat,
            rgba.astype(np.float32),
        )
        g.emission = emission
        scn.ngeom += 1

    def _inject_sensor_rays(self, sensor_origin: np.ndarray, beam_hits: np.ndarray, alpha: float = 0.62) -> None:
        scn = self.renderer.scene
        for hp in beam_hits:
            if scn.ngeom >= scn.maxgeom - 2:
                break
            if float(np.linalg.norm(hp - sensor_origin)) < 1e-4:
                continue
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_LINE,
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                self._ident_mat,
                np.array([0.84, 0.99, 0.94, alpha], dtype=np.float32),
            )
            mujoco.mjv_connector(
                g,
                mujoco.mjtGeom.mjGEOM_LINE,
                2.1,
                sensor_origin.astype(np.float64),
                hp.astype(np.float64),
            )
            g.emission = 0.85
            scn.ngeom += 1

    def _inject_route_ribbon(self, path_3d: np.ndarray, rgba: tuple[float, float, float, float], radius: float = 0.013, as_line: bool = False) -> None:
        if len(path_3d) < 2:
            return
        pts = path_3d[::2]
        if not np.allclose(pts[-1], path_3d[-1]):
            pts = np.vstack([pts, path_3d[-1]])
        scn = self.renderer.scene
        for i in range(len(pts) - 1):
            if as_line:
                if scn.ngeom >= scn.maxgeom - 2:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), self._ident_mat, np.array(rgba, dtype=np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 4.0, pts[i].astype(np.float64), pts[i + 1].astype(np.float64))
                g.emission = 0.8
                scn.ngeom += 1
            else:
                self._add_capsule(pts[i], pts[i + 1], radius, rgba)

    def _inject_grid_map(self, grid: VoxelElevationGrid4cm) -> None:
        """Render discovered 4 cm traversable aqua elevation carpet + coral/crimson obstacle columns."""
        occ = grid.occupied_mask
        free_known = grid.known & (~occ)

        # 1. Traversable scanned ground carpet (8cm pooled tiles with crisp grid gaps & rich deep-aqua shading)
        nx2, ny2 = grid.nx // 2, grid.ny // 2
        fk_2 = free_known[: 2 * nx2, : 2 * ny2].reshape(nx2, 2, ny2, 2).any(axis=(1, 3))
        elev_2 = grid.elev_ground[: 2 * nx2, : 2 * ny2].reshape(nx2, 2, ny2, 2).max(axis=(1, 3))

        ix2, iy2 = np.nonzero(fk_2)
        half_tile = grid.res * 0.87
        for i, j in zip(ix2, iy2):
            cx = grid.xmin + (2 * i + 1.0) * grid.res
            cy = grid.ymin + (2 * j + 1.0) * grid.res
            ez = float(elev_2[i, j])
            h_half = max(0.004, 0.5 * (ez + 0.010))
            t_col = float(np.clip(ez / 0.07, 0.0, 1.0))
            rgba = np.array([
                0.14 + 0.19 * t_col,
                0.38 + 0.21 * t_col,
                0.45 + 0.19 * t_col,
                0.94,
            ], dtype=np.float32)
            self._add_box(
                np.array([half_tile, half_tile, h_half]),
                np.array([cx, cy, h_half]),
                rgba,
                emission=0.06,
            )

        # 2. Full 4 cm resolution vertical 3D obstacle columns
        ox, oy = np.nonzero(occ)
        half_c = grid.res * 0.45
        for i, j in zip(ox, oy):
            cx = float(grid.cell_x[i])
            cy = float(grid.cell_y[j])
            z_top = float(max(0.24, grid.obs_top[i, j]))
            # Render outer shipping-container boundary as compact slate-teal perimeter curb so interior crates pop!
            if cy > 1.50 or cx < -2.55:
                h_b = 0.16
                rgba_b = np.array([0.20, 0.34, 0.46, 0.90], dtype=np.float32)
                self._add_box(np.array([half_c, half_c, h_b]), np.array([cx, cy, h_b]), rgba_b, emission=0.05)
                continue
            h_half = 0.5 * z_top
            h_norm = float(np.clip((z_top - 0.22) / 0.72, 0.0, 1.0))
            rgba = np.array([
                0.76 + 0.14 * h_norm,
                0.36 - 0.18 * h_norm,
                0.24 - 0.09 * h_norm,
                0.96,
            ], dtype=np.float32)
            self._add_box(
                np.array([half_c, half_c, h_half]),
                np.array([cx, cy, h_half]),
                rgba,
                emission=0.10,
            )

    def _inject_conformal_tube(self, pred_pos: np.ndarray, tube_hw: np.ndarray | None) -> None:
        """Render translucent 3D Switched-Lyapunov + ACI conformal safety tube around predicted horizon."""
        if tube_hw is None or len(pred_pos) < 2 or len(tube_hw) != len(pred_pos):
            return
        scn = self.renderer.scene
        idxs = list(range(0, len(pred_pos), 2))
        if idxs[-1] != len(pred_pos) - 1:
            idxs.append(len(pred_pos) - 1)
        for idx in idxs:
            c = pred_pos[idx]
            hw = np.clip(tube_hw[idx], 0.025, 0.30)
            # Translucent safety envelope volume
            self._add_box(hw, c, np.array([0.98, 0.78, 0.22, 0.15], dtype=np.float32), emission=0.45)
            # Crisp glowing conformal wireframe ring in horizontal cross-section
            corners = np.array(
                [
                    [c[0] - hw[0], c[1] - hw[1], c[2]],
                    [c[0] + hw[0], c[1] - hw[1], c[2]],
                    [c[0] + hw[0], c[1] + hw[1], c[2]],
                    [c[0] - hw[0], c[1] + hw[1], c[2]],
                ],
                dtype=np.float64,
            )
            for k in range(4):
                if scn.ngeom >= scn.maxgeom - 2:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g,
                    mujoco.mjtGeom.mjGEOM_LINE,
                    np.zeros(3, dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                    self._ident_mat,
                    np.array([1.0, 0.86, 0.32, 0.72], dtype=np.float32),
                )
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 2.0, corners[k], corners[(k + 1) % 4])
                g.emission = 0.85
                scn.ngeom += 1

    def render_split_frame(
        self,
        data: mujoco.MjData,
        drone_pos: np.ndarray,
        t: float,
        sensor_origin: np.ndarray,
        front_beams: np.ndarray,
        grid: VoxelElevationGrid4cm,
        astar_path: np.ndarray,
        mppi_rollouts: np.ndarray,
        mpc_pred: np.ndarray,
        goal_xyz: np.ndarray,
        hud_info: dict,
        tube_hw: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render synchronized (H, 2*W + 4, 3) uint8 RGB split-screen frame."""
        self.update_chase_camera(drone_pos, t)

        # --- LEFT VIEWPORT: 'REALITY' ---
        self.renderer.update_scene(data, camera=self.cam, scene_option=self.opt_reality)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
        self._inject_sensor_rays(sensor_origin, front_beams, alpha=0.52)
        self._inject_route_ribbon(astar_path, rgba=(0.72, 0.90, 1.0, 0.85), radius=0.011, as_line=True)
        rgb_left = self.renderer.render().copy()

        # --- RIGHT VIEWPORT: 'WHAT THE CRAZYFLIE KNOWS' ---
        self.renderer.update_scene(data, camera=self.cam, scene_option=self.opt_brain)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 0
        self._inject_grid_map(grid)
        self._inject_sensor_rays(sensor_origin, front_beams, alpha=0.65)

        # MPPI local candidate rollout fan (every 3rd rollout)
        for r_idx in range(0, len(mppi_rollouts), 3):
            traj = mppi_rollouts[r_idx]
            for s_i in range(0, len(traj) - 2, 2):
                self._add_capsule(traj[s_i], traj[s_i + 2], 0.0038, (0.35, 0.78, 0.98, 0.28))

        # A* Global Route Ribbon (crisp ice-blue/white like screenshot)
        self._inject_route_ribbon(astar_path, rgba=(0.82, 0.94, 1.0, 0.95), radius=0.014)

        # Predicted Horizon (vivid emerald) + 3D Conformal Reachable Safety Tube
        self._inject_route_ribbon(mpc_pred, rgba=(0.20, 0.98, 0.56, 0.96), radius=0.016)
        self._inject_conformal_tube(mpc_pred, tube_hw)

        # Goal beacon ring in brain view
        self._add_box(
            np.array([0.05, 0.05, 0.24]),
            np.array([goal_xyz[0], goal_xyz[1], 0.24]),
            np.array([0.22, 0.96, 0.58, 0.80], dtype=np.float32),
            emission=0.6,
        )
        rgb_right = self.renderer.render().copy()

        # Combine side-by-side with crisp 4 px divider & HUD overlay
        total_w = 2 * self.W + 4
        canvas = np.zeros((self.H, total_w, 3), dtype=np.uint8)
        canvas[:, : self.W] = rgb_left
        canvas[:, self.W : self.W + 4] = np.array([28, 44, 62], dtype=np.uint8)
        canvas[:, self.W + 4 :] = rgb_right

        img = Image.fromarray(canvas).convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Top header badges matching the screenshot aesthetic
        draw.rounded_rectangle([16, 14, 415, 66], radius=8, fill=(10, 16, 26, 178), outline=(70, 95, 120, 150))
        draw.text((28, 19), "REALITY", fill=(242, 246, 250, 255), font=self._font_title)
        draw.text(
            (28, 43),
            "MuJoCo 3.10 · 1000 Hz Physics + Firmware Cardano Mixer",
            fill=(176, 194, 212, 240),
            font=self._font_sub,
        )

        ctrl_tag = hud_info.get("ctrl_label", "100 Hz MPC")
        delay_ms = hud_info.get("delay_ms")
        q_aci = hud_info.get("q_aci")
        subtitle_right = (
            f"360° LiDAR + Dual Depth → 4 cm Grid · A* ({hud_info['replan_ms']:.1f} ms) + MPPI + {ctrl_tag}"
        )
        rx0 = self.W + 20
        draw.rounded_rectangle([rx0, 14, rx0 + 540, 66], radius=8, fill=(9, 18, 30, 205), outline=(56, 189, 248, 155))
        draw.text((rx0 + 12, 19), "WHAT THE CRAZYFLIE KNOWS", fill=(125, 226, 252, 255), font=self._font_title)
        draw.text(
            (rx0 + 12, 43),
            subtitle_right,
            fill=(182, 214, 234, 245),
            font=self._font_sub,
        )

        # Dynamic event banner when surprise crate drops & triggers A* replanning!
        if hud_info.get("crate_banner"):
            bx0 = self.W + 20
            draw.rounded_rectangle(
                [bx0, 76, bx0 + 462, 108],
                radius=7,
                fill=(153, 27, 27, 218),
                outline=(252, 165, 165, 230),
            )
            draw.text(
                (bx0 + 12, 83),
                hud_info["crate_banner"],
                fill=(254, 242, 242, 255),
                font=self._font_alert,
            )

        # Bottom telemetry bar spanning both panels (fits cleanly within each 640px half)
        draw.rectangle([0, self.H - 34, total_w, self.H], fill=(8, 13, 22, 218))
        telem_left = (
            f"t={t:4.2f}s | Pos ({drone_pos[0]:+5.2f},{drone_pos[1]:+5.2f},{drone_pos[2]:4.2f})m | "
            f"M:{hud_info['m_str']}mN | {hud_info['vbat']:.2f}V"
        )
        if delay_ms is not None and q_aci is not None:
            telem_right = (
                f"4cm: {hud_info['known_cells']:,} | d_k:{int(delay_ms):3d}ms | ACI q:{q_aci:.2f} | "
                f"{ctrl_tag}: {hud_info['mpc_ms']:.2f} ms"
            )
        else:
            telem_right = (
                f"Scanned 4cm: {hud_info['known_cells']:,}  |  Obstacles: {hud_info['occ_cells']}  |  "
                f"{ctrl_tag}: {hud_info['mpc_ms']:.2f} ms"
            )
        draw.text((14, self.H - 25), telem_left, fill=(226, 232, 240, 250), font=self._font_mono)
        draw.text((rx0 - 4, self.H - 25), telem_right, fill=(125, 226, 252, 250), font=self._font_mono)

        out = Image.alpha_composite(img, overlay).convert("RGB")
        return np.asarray(out, dtype=np.uint8)

    def close(self) -> None:
        self.renderer.close()


def encode_mp4_and_gif(frames: list[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 25) -> None:
    """Encode RGB frame list into H.264 MP4 (via ffmpeg) and optimized palette GIF."""
    if not frames:
        return
    h, w, _ = frames[0].shape
    mp4_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "/usr/local/bin/ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "19",
        "-preset", "fast",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr is not None else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', errors='ignore')}")

    # Downscale slightly to 1080px width for crisp, fast-loading GIF artifact
    gif_frames = []
    target_w = 1040
    target_h = int(round(h * (target_w / w)))
    for f in frames[::2]:  # 12.5 fps GIF so file size stays nimble
        im = Image.fromarray(f).resize((target_w, target_h), Image.Resampling.LANCZOS)
        gif_frames.append(im)
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(round(2000 / fps)),
        loop=0,
        optimize=True,
    )

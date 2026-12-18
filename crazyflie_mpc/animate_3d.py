"""3D Flight Animation (MP4 / GIF) and Diagnostic Telemetry Plots for Crazyflie 2.1+ NMPC."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
import numpy as np

from .dynamics import quat_to_rotmat
from .params import CrazyflieParams
from .simulator import SimulationLog


def _draw_sphere_wireframe(ax, center: np.ndarray, radius: float, color: str, alpha: float = 0.28) -> None:
    u = np.linspace(0.0, 2.0 * np.pi, 22)
    v = np.linspace(0.0, np.pi, 14)
    xs = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    ys = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    zs = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color=color, alpha=alpha, linewidth=0.3, edgecolor=color, shade=True)


def render_3d_animation(
    sim_log: SimulationLog,
    params: CrazyflieParams,
    mp4_path: Path,
    gif_path: Path | None = None,
    comparison_log: SimulationLog | None = None,
    fps: int = 25,
    frame_stride: int = 2,
) -> None:
    """Render synchronized 3D Crazyflie flight arena + live NMPC telemetry video."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#f8fafc",
            "grid.color": "#1e293b",
        }
    )

    fig = plt.figure(figsize=(14.5, 8.2), dpi=120)
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[1.45, 1.0],
        height_ratios=[1.0, 1.0, 1.0],
        wspace=0.22,
        hspace=0.38,
        left=0.04,
        right=0.97,
        top=0.91,
        bottom=0.07,
    )

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_pos = fig.add_subplot(gs[0, 1])
    ax_mot = fig.add_subplot(gs[1, 1])
    ax_att = fig.add_subplot(gs[2, 1])

    fig.suptitle(
        f"Bitcraze Crazyflie 2.1+ Nonlinear MPC  |  {sim_log.mission_name}",
        fontsize=13.5,
        fontweight="bold",
        color="#f8fafc",
        y=0.965,
    )

    # Configure 3D Arena bounds
    all_pts = np.vstack([sim_log.pos, sim_log.pos_ref])
    pad = 0.30
    xmin, xmax = float(np.min(all_pts[:, 0]) - pad), float(np.max(all_pts[:, 0]) + pad)
    ymin, ymax = float(np.min(all_pts[:, 1]) - pad), float(np.max(all_pts[:, 1]) + pad)
    zmin, zmax = 0.0, max(1.35, float(np.max(all_pts[:, 2]) + 0.25))

    half_span = 0.5 * max(xmax - xmin, ymax - ymin, 1.8)
    xmid, ymid = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    ax3d.set_xlim(xmid - half_span, xmid + half_span)
    ax3d.set_ylim(ymid - half_span, ymid + half_span)
    ax3d.set_zlim(zmin, zmax)
    ax3d.set_box_aspect((1.0, 1.0, (zmax - zmin) / (2.0 * half_span)))

    ax3d.set_facecolor("#0b1120")
    for pane in (ax3d.xaxis.pane, ax3d.yaxis.pane, ax3d.zaxis.pane):
        pane.set_facecolor((0.08, 0.12, 0.20, 0.55))
        pane.set_edgecolor("#1e293b")
    ax3d.set_xlabel("X [m]", labelpad=6)
    ax3d.set_ylabel("Y [m]", labelpad=6)
    ax3d.set_zlabel("Z [m]", labelpad=6)

    # Reference trajectory & ground projection
    ax3d.plot(
        sim_log.pos_ref[:, 0],
        sim_log.pos_ref[:, 1],
        sim_log.pos_ref[:, 2],
        "--",
        color="#64748b",
        lw=1.4,
        alpha=0.85,
        label="Reference Trajectory",
    )
    ax3d.plot(
        sim_log.pos_ref[:, 0],
        sim_log.pos_ref[:, 1],
        np.zeros_like(sim_log.pos_ref[:, 2]),
        ":",
        color="#334155",
        lw=0.9,
        alpha=0.6,
    )

    if comparison_log is not None:
        ax3d.plot(
            comparison_log.pos[:, 0],
            comparison_log.pos[:, 1],
            comparison_log.pos[:, 2],
            "-.",
            color="#f43f5e",
            lw=1.6,
            alpha=0.75,
            label="Firmware Lee/Mellinger (Collision!)",
        )

    # Render 3D obstacles + safety shells
    for obs in sim_log.obstacles:
        _draw_sphere_wireframe(ax3d, obs.center, obs.radius, color="#ef4444", alpha=0.38)
        _draw_sphere_wireframe(
            ax3d,
            obs.center,
            obs.radius + params.drone_bounding_radius,
            color="#f59e0b",
            alpha=0.10,
        )

    # Dynamic 3D artists for Crazyflie airframe (visually scaled 3.2x so 92mm nano-quad is crisp)
    vis_scale = 3.2
    d_vis = params.arm_xy * vis_scale
    r_prop_vis = params.prop_radius * vis_scale
    theta_ring = np.linspace(0.0, 2.0 * np.pi, 20)
    motor_local = np.array(
        [
            [+d_vis, -d_vis, 0.0],  # M1 Front-Right
            [-d_vis, -d_vis, 0.0],  # M2 Back-Right
            [-d_vis, +d_vis, 0.0],  # M3 Back-Left
            [+d_vis, +d_vis, 0.0],  # M4 Front-Left
        ]
    )

    (trail_line,) = ax3d.plot([], [], [], color="#38bdf8", lw=2.3, label="Crazyflie NMPC Path")
    (shadow_line,) = ax3d.plot([], [], [], color="#0284c7", lw=1.0, alpha=0.35)
    (horizon_line,) = ax3d.plot(
        [], [], [], "-o", color="#a3e635", lw=2.0, markersize=2.8, alpha=0.92, label="NMPC 0.5s Horizon"
    )
    (arm_13_line,) = ax3d.plot([], [], [], color="#e2e8f0", lw=2.8)
    (arm_24_line,) = ax3d.plot([], [], [], color="#e2e8f0", lw=2.8)
    (nose_line,) = ax3d.plot([], [], [], color="#facc15", lw=2.5)
    rotor_lines = [
        ax3d.plot([], [], [], color=("#22d3ee" if i in (0, 3) else "#fb7185"), lw=1.8)[0]
        for i in range(4)
    ]
    thrust_lines = [ax3d.plot([], [], [], color="#f97316", lw=2.2, alpha=0.9)[0] for _ in range(4)]
    (wind_line,) = ax3d.plot([], [], [], color="#c084fc", lw=2.4, alpha=0.9, label="Wind Gust Vector")

    hud_text = ax3d.text2D(
        0.02,
        0.95,
        "",
        transform=ax3d.transAxes,
        fontsize=9.5,
        family="monospace",
        color="#e2e8f0",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#334155", alpha=0.88),
    )
    ax3d.legend(loc="lower left", fontsize=8.2, facecolor="#0f172a", edgecolor="#334155")

    # --- Right-hand Telemetry Panels ---
    t_arr = sim_log.t
    err_cm = 100.0 * np.linalg.norm(sim_log.pos - sim_log.pos_ref, axis=1)

    # Panel 1: 3D Position Tracking Error [cm]
    ax_pos.plot(t_arr, err_cm, color="#38bdf8", lw=1.2, alpha=0.35)
    if comparison_log is not None:
        err_comp_cm = 100.0 * np.linalg.norm(comparison_log.pos - comparison_log.pos_ref, axis=1)
        ax_pos.plot(comparison_log.t, err_comp_cm, "--", color="#f43f5e", lw=1.2, alpha=0.6, label="Lee/Mellinger")
    (pos_live_line,) = ax_pos.plot([], [], color="#38bdf8", lw=2.1, label="NMPC ||e_p|| [cm]")
    pos_cursor = ax_pos.axvline(0.0, color="#facc15", lw=1.1, ls="--")
    ax_pos.set_xlim(t_arr[0], t_arr[-1])
    ax_pos.set_ylim(0.0, max(12.0, float(np.max(err_cm)) * 1.18))
    ax_pos.set_ylabel("Pos Error [cm]", fontsize=9)
    ax_pos.set_title("3D Trajectory Tracking Error", fontsize=10, fontweight="bold")
    ax_pos.grid(True, alpha=0.45)
    ax_pos.legend(loc="upper right", fontsize=7.8, facecolor="#0f172a")

    # Panel 2: Per-Motor Rotor Thrusts M1..M4 [N]
    mot_colors = ["#22d3ee", "#f472b6", "#fb923c", "#a3e635"]
    mot_live_lines = []
    for m_idx in range(4):
        ax_mot.plot(t_arr, sim_log.motor_thrusts[:, m_idx], color=mot_colors[m_idx], lw=0.9, alpha=0.22)
        (ml,) = ax_mot.plot([], [], color=mot_colors[m_idx], lw=1.7, label=f"M{m_idx + 1}")
        mot_live_lines.append(ml)
    ax_mot.axhline(params.thrust_max, color="#ef4444", ls="--", lw=1.1, label="THRUST_MAX (0.12N)")
    ax_mot.axhline(params.thrust_min, color="#64748b", ls=":", lw=1.0)
    mot_cursor = ax_mot.axvline(0.0, color="#facc15", lw=1.1, ls="--")
    ax_mot.set_xlim(t_arr[0], t_arr[-1])
    ax_mot.set_ylim(0.0, 0.135)
    ax_mot.set_ylabel("Thrust [N]", fontsize=9)
    ax_mot.set_title("Individual Rotor Thrusts (CF 2.1+ Limits)", fontsize=10, fontweight="bold")
    ax_mot.grid(True, alpha=0.45)
    ax_mot.legend(loc="upper right", ncol=3, fontsize=7.2, facecolor="#0f172a")

    # Panel 3: Roll / Pitch / Yaw Attitude [deg]
    att_colors = ["#38bdf8", "#fb7185", "#c084fc"]
    att_labels = ["Roll", "Pitch", "Yaw"]
    att_live_lines = []
    for a_idx in range(3):
        ax_att.plot(t_arr, sim_log.rpy_deg[:, a_idx], color=att_colors[a_idx], lw=0.9, alpha=0.22)
        (al,) = ax_att.plot([], [], color=att_colors[a_idx], lw=1.8, label=att_labels[a_idx])
        att_live_lines.append(al)
    att_cursor = ax_att.axvline(0.0, color="#facc15", lw=1.1, ls="--")
    ax_att.set_xlim(t_arr[0], t_arr[-1])
    max_ang = max(30.0, float(np.max(np.abs(sim_log.rpy_deg))) * 1.15)
    ax_att.set_ylim(-max_ang, max_ang)
    ax_att.set_xlabel("Time [s]", fontsize=9)
    ax_att.set_ylabel("Angle [deg]", fontsize=9)
    ax_att.set_title("6-DOF Attitude (Roll / Pitch / Yaw)", fontsize=10, fontweight="bold")
    ax_att.grid(True, alpha=0.45)
    ax_att.legend(loc="upper right", ncol=3, fontsize=7.8, facecolor="#0f172a")

    frame_indices = np.arange(0, len(t_arr), frame_stride)

    def update(frame_num: int):
        idx = int(frame_indices[frame_num])
        t_now = t_arr[idx]
        p_now = sim_log.pos[idx]
        q_now = sim_log.quat[idx]
        R_now = quat_to_rotmat(q_now)
        f_now = sim_log.motor_thrusts[idx]

        # Slowly orbit camera azimuth for rich 3D depth perception
        ax3d.view_init(elev=25.0, azim=-58.0 + 28.0 * (frame_num / max(1, len(frame_indices) - 1)))

        # Trail & ground shadow
        trail_line.set_data(sim_log.pos[: idx + 1, 0], sim_log.pos[: idx + 1, 1])
        trail_line.set_3d_properties(sim_log.pos[: idx + 1, 2])
        shadow_line.set_data(sim_log.pos[: idx + 1, 0], sim_log.pos[: idx + 1, 1])
        shadow_line.set_3d_properties(np.zeros(idx + 1))

        # NMPC predicted horizon ribbon
        hor = sim_log.mpc_horizons[idx]
        horizon_line.set_data(hor[:, 0], hor[:, 1])
        horizon_line.set_3d_properties(hor[:, 2])

        # Transform Crazyflie motor mounts & propellers into world frame
        motors_w = p_now + (R_now @ motor_local.T).T
        arm_13_line.set_data([motors_w[0, 0], motors_w[2, 0]], [motors_w[0, 1], motors_w[2, 1]])
        arm_13_line.set_3d_properties([motors_w[0, 2], motors_w[2, 2]])
        arm_24_line.set_data([motors_w[1, 0], motors_w[3, 0]], [motors_w[1, 1], motors_w[3, 1]])
        arm_24_line.set_3d_properties([motors_w[1, 2], motors_w[3, 2]])

        nose_tip = p_now + R_now @ np.array([1.35 * d_vis, 0.0, 0.02])
        nose_line.set_data([p_now[0], nose_tip[0]], [p_now[1], nose_tip[1]])
        nose_line.set_3d_properties([p_now[2], nose_tip[2]])

        z_body_w = R_now[:, 2]
        for i in range(4):
            ring_b = np.column_stack(
                [r_prop_vis * np.cos(theta_ring), r_prop_vis * np.sin(theta_ring), np.zeros_like(theta_ring)]
            )
            ring_w = motors_w[i] + (R_now @ ring_b.T).T
            rotor_lines[i].set_data(ring_w[:, 0], ring_w[:, 1])
            rotor_lines[i].set_3d_properties(ring_w[:, 2])

            plume_len = 2.2 * (f_now[i] / params.thrust_max) * (params.arm_length * vis_scale)
            tip_w = motors_w[i] + plume_len * z_body_w
            thrust_lines[i].set_data([motors_w[i, 0], tip_w[0]], [motors_w[i, 1], tip_w[1]])
            thrust_lines[i].set_3d_properties([motors_w[i, 2], tip_w[2]])

        # Wind vector indicator anchored near drone when active
        w_vec = sim_log.wind_vel[idx]
        if np.linalg.norm(w_vec) > 0.05:
            w_end = p_now + 0.16 * w_vec
            wind_line.set_data([p_now[0], w_end[0]], [p_now[1], w_end[1]])
            wind_line.set_3d_properties([p_now[2] + 0.12, w_end[2] + 0.12])
        else:
            wind_line.set_data([], [])
            wind_line.set_3d_properties([])

        spd = float(np.linalg.norm(sim_log.vel[idx]))
        hud_text.set_text(
            f"t = {t_now:5.2f} s   |v| = {spd:4.2f} m/s   V_bat = {sim_log.vbat[idx]:4.2f} V\n"
            f"Pos Err = {err_cm[idx]:4.1f} cm   NMPC = {sim_log.solve_ms[idx]:4.1f} ms   "
            f"PWM_avg = {int(np.mean(sim_log.motor_pwm[idx])):5d}"
        )

        # Update 2D telemetry traces
        pos_live_line.set_data(t_arr[: idx + 1], err_cm[: idx + 1])
        pos_cursor.set_xdata([t_now, t_now])

        for m_idx in range(4):
            mot_live_lines[m_idx].set_data(t_arr[: idx + 1], sim_log.motor_thrusts[: idx + 1, m_idx])
        mot_cursor.set_xdata([t_now, t_now])

        for a_idx in range(3):
            att_live_lines[a_idx].set_data(t_arr[: idx + 1], sim_log.rpy_deg[: idx + 1, a_idx])
        att_cursor.set_xdata([t_now, t_now])

        return [
            trail_line,
            shadow_line,
            horizon_line,
            arm_13_line,
            arm_24_line,
            nose_line,
            wind_line,
            hud_text,
            pos_live_line,
            pos_cursor,
            mot_cursor,
            att_cursor,
            *rotor_lines,
            *thrust_lines,
            *mot_live_lines,
            *att_live_lines,
        ]

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000.0 / fps, blit=False)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    writer_mp4 = FFMpegWriter(fps=fps, bitrate=2600, extra_args=["-pix_fmt", "yuv420p"])
    anim.save(str(mp4_path), writer=writer_mp4)

    if gif_path is not None:
        writer_gif = PillowWriter(fps=min(fps, 20))
        anim.save(str(gif_path), writer=writer_gif)

    plt.close(fig)


def save_summary_plots(
    fig8_log: SimulationLog,
    obs_nmpc_log: SimulationLog,
    obs_lee_log: SimulationLog,
    params: CrazyflieParams,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate high-DPI static telemetry and obstacle-avoidance comparison figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#f8fafc",
            "grid.color": "#1e293b",
        }
    )

    # 1. Comprehensive Telemetry Plot for Mission 1 (Figure-8 + Turbulent Wind)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), dpi=140)
    fig.suptitle(
        "Crazyflie 2.1+ Nonlinear MPC Telemetry — Aggressive 3D Figure-8 & Wind Gust Rejection",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    t = fig8_log.t

    # (0,0) X/Y/Z tracking
    ax = axes[0, 0]
    for i, (lbl, col) in enumerate(zip(["X", "Y", "Z"], ["#38bdf8", "#a3e635", "#fb923c"])):
        ax.plot(t, fig8_log.pos_ref[:, i], "--", color=col, alpha=0.55, lw=1.2)
        ax.plot(t, fig8_log.pos[:, i], "-", color=col, lw=1.8, label=f"{lbl} (actual vs ref)")
    ax.axvspan(4.6, 7.4, color="#c084fc", alpha=0.12, label="Wind Gust")
    ax.set_title("3D Position Tracking [m]")
    ax.set_ylabel("Position [m]")
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=7.5, loc="lower left", facecolor="#0f172a")

    # (0,1) Attitude Roll/Pitch/Yaw
    ax = axes[0, 1]
    for i, (lbl, col) in enumerate(zip(["Roll", "Pitch", "Yaw"], ["#38bdf8", "#fb7185", "#c084fc"])):
        ax.plot(t, fig8_log.rpy_deg[:, i], color=col, lw=1.7, label=lbl)
    ax.axvspan(4.6, 7.4, color="#c084fc", alpha=0.12)
    ax.set_title("Attitude Euler Angles [deg]")
    ax.set_ylabel("Angle [deg]")
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=8, facecolor="#0f172a")

    # (0,2) Per-Motor Thrusts [N]
    ax = axes[0, 2]
    for m_idx, col in enumerate(["#22d3ee", "#f472b6", "#fb923c", "#a3e635"]):
        ax.plot(t, fig8_log.motor_thrusts[:, m_idx], color=col, lw=1.4, label=f"M{m_idx + 1}")
    ax.axhline(params.thrust_max, color="#ef4444", ls="--", lw=1.2, label="THRUST_MAX (0.12N)")
    ax.axhline(params.thrust_min, color="#64748b", ls=":", lw=1.0, label="THRUST_MIN")
    ax.set_title("Per-Rotor Physical Thrusts [N]")
    ax.set_ylabel("Thrust [N]")
    ax.set_ylim(0.0, 0.132)
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=7.5, ncol=2, facecolor="#0f172a")

    # (1,0) Firmware 16-bit Battery-Compensated PWM & LiPo Sag
    ax = axes[1, 0]
    ax.plot(t, np.mean(fig8_log.motor_pwm, axis=1), color="#38bdf8", lw=1.7, label="Mean Motor PWM")
    ax.fill_between(
        t,
        np.min(fig8_log.motor_pwm, axis=1),
        np.max(fig8_log.motor_pwm, axis=1),
        color="#38bdf8",
        alpha=0.2,
        label="Min-Max PWM Spread",
    )
    ax.set_ylabel("16-bit PWM [0..65535]", color="#38bdf8")
    ax.set_xlabel("Time [s]")
    ax.set_ylim(0, 68000)
    ax.grid(True, alpha=0.45)
    ax2 = ax.twinx()
    ax2.plot(t, fig8_log.vbat, color="#facc15", lw=1.8, label="LiPo V_bat [V]")
    ax2.set_ylabel("Battery Voltage [V]", color="#facc15")
    ax2.set_ylim(3.4, 4.25)
    ax.set_title("Firmware Battery Compensation & Sag")

    # (1,1) Disturbance Observer Force Estimate vs Gust Window
    ax = axes[1, 1]
    for i, (lbl, col) in enumerate(zip(["d_x", "d_y", "d_z"], ["#38bdf8", "#a3e635", "#fb923c"])):
        ax.plot(t, 1000.0 * fig8_log.f_dist_est[:, i], color=col, lw=1.7, label=f"Est {lbl} [mN]")
    ax.axvspan(4.6, 7.4, color="#c084fc", alpha=0.12, label="Turbulent Wind")
    ax.axvspan(8.35, 8.65, color="#f43f5e", alpha=0.22, label="Wake Impulse")
    ax.set_title("Online Disturbance Force Observer [mN]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Estimated Force [mN]")
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=7.5, ncol=2, facecolor="#0f172a")

    # (1,2) NMPC Computation Time [ms]
    ax = axes[1, 2]
    ax.plot(t, fig8_log.solve_ms, color="#a3e635", lw=1.5)
    ax.axhline(np.mean(fig8_log.solve_ms), color="#facc15", ls="--", lw=1.2, label=f"Mean = {np.mean(fig8_log.solve_ms):.2f} ms")
    ax.set_title("CasADi Multiple-Shooting Solve Time [ms]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Solve Time [ms]")
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=8, facecolor="#0f172a")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p1 = out_dir / "nmpc_telemetry_summary.png"
    fig.savefig(p1)
    plt.close(fig)

    # 2. Obstacle Avoidance Benchmark: NMPC vs Stock Firmware Geometric Controller
    fig = plt.figure(figsize=(14.5, 6.2), dpi=140)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.22)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax_clr = fig.add_subplot(gs[0, 1])

    ax3d.set_facecolor("#0b1120")
    for pane in (ax3d.xaxis.pane, ax3d.yaxis.pane, ax3d.zaxis.pane):
        pane.set_facecolor((0.08, 0.12, 0.20, 0.55))
        pane.set_edgecolor("#1e293b")

    ax3d.plot(
        obs_nmpc_log.pos_ref[:, 0],
        obs_nmpc_log.pos_ref[:, 1],
        obs_nmpc_log.pos_ref[:, 2],
        "--",
        color="#94a3b8",
        lw=1.4,
        label="Nominal Straight Reference",
    )
    ax3d.plot(
        obs_lee_log.pos[:, 0],
        obs_lee_log.pos[:, 1],
        obs_lee_log.pos[:, 2],
        "-.",
        color="#f43f5e",
        lw=2.2,
        label="Firmware Geometric (Collides!)",
    )
    ax3d.plot(
        obs_nmpc_log.pos[:, 0],
        obs_nmpc_log.pos[:, 1],
        obs_nmpc_log.pos[:, 2],
        "-",
        color="#38bdf8",
        lw=2.6,
        label="Constrained NMPC (Collision-Free)",
    )
    for obs in obs_nmpc_log.obstacles:
        _draw_sphere_wireframe(ax3d, obs.center, obs.radius, color="#ef4444", alpha=0.42)
        _draw_sphere_wireframe(
            ax3d, obs.center, obs.radius + params.drone_bounding_radius, color="#f59e0b", alpha=0.12
        )
    ax3d.view_init(elev=26, azim=-52)
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.set_title("3D Obstacle Corridor: NMPC vs Stock Firmware Controller", fontweight="bold")
    ax3d.legend(loc="upper left", fontsize=8.2, facecolor="#0f172a")

    # Surface clearance over time
    def min_dist_series(log: SimulationLog) -> np.ndarray:
        dists = []
        for obs in log.obstacles:
            d = np.linalg.norm(log.pos - obs.center, axis=1) - (obs.radius + params.drone_bounding_radius)
            dists.append(d)
        return 100.0 * np.min(np.vstack(dists), axis=0)

    clr_nmpc = min_dist_series(obs_nmpc_log)
    clr_lee = min_dist_series(obs_lee_log)
    ax_clr.plot(obs_nmpc_log.t, clr_nmpc, color="#38bdf8", lw=2.3, label="Constrained NMPC Clearance")
    ax_clr.plot(obs_lee_log.t, clr_lee, "-.", color="#f43f5e", lw=2.1, label="Firmware Lee/Mellinger Clearance")
    ax_clr.axhline(0.0, color="#ef4444", ls="--", lw=1.4, label="Collision Boundary (0 cm)")
    ax_clr.fill_between(obs_lee_log.t, -30.0, 0.0, color="#ef4444", alpha=0.14)
    ax_clr.set_xlim(obs_nmpc_log.t[0], obs_nmpc_log.t[-1])
    ax_clr.set_ylim(min(-26.0, float(np.min(clr_lee)) - 3.0), max(60.0, float(np.max(clr_nmpc)) * 0.8))
    ax_clr.set_xlabel("Time [s]")
    ax_clr.set_ylabel("Closest Surface Clearance [cm]")
    ax_clr.set_title("Minimum Obstacle Clearance (Airframe + Propellers)", fontweight="bold")
    ax_clr.grid(True, alpha=0.45)
    ax_clr.legend(loc="upper right", fontsize=8.5, facecolor="#0f172a")

    fig.subplots_adjust(left=0.04, right=0.97, top=0.91, bottom=0.11, wspace=0.22)
    p2 = out_dir / "nmpc_vs_firmware_obstacles.png"
    fig.savefig(p2)
    plt.close(fig)
    return p1, p2


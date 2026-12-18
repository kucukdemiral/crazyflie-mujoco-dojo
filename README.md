# Crazyflie MuJoCo Dojo & Firmware-Grounded NMPC

**Closed-loop autonomous 3D obstacle flight, online LiDAR/depth mapping, dynamic replanning, and real-time NMPC / Convex MPC for the Bitcraze Crazyflie 2.1+ nano-quadrotor.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo 3.x](https://img.shields.io/badge/Physics-MuJoCo%201%20kHz-00599C)](https://mujoco.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](./LICENSE)

---

## Live Flight Animations

### 1. MuJoCo Split-Screen Autonomy Dojo — *Reality vs. What the Crazyflie Knows*
Left: `1000 Hz` MuJoCo 3D warehouse with a mid-flight unexpected `4.5 kg` crate drop. Right: live zero-prior `4 cm` 3D occupancy map built purely from simulated 360° LiDAR & stereo depth rays, triggering `< 10 ms` Weighted Octile A\* replanning, 24-rollout MPPI guidance, and `100 Hz` OSQP Convex MPC (`~0.3 ms/solve`).

![Crazyflie MuJoCo Dojo Reality vs Brain](assets/dojo_reality_vs_brain.gif)

| Initial Scanning | Mid-Flight Crate Drop & Replan | Autonomous Goal Arrival |
| :---: | :---: | :---: |
| ![Scanning](assets/dojo_snap_1_scanning.png) | ![Crate Replan](assets/dojo_snap_2_crate_replan.png) | ![Goal](assets/dojo_snap_3_goal.png) |

---

### 2. Firmware-Grounded SE(3) Quaternion NMPC vs. Stock Geometric Controller
Physical constants (`29.0 g` mass, `46 mm` arm length, cubic motor-voltage thrust curve, Cardano battery compensation, `30 ms` brushed motor lag, and torque-preserving `powerDistributionCap`) are ported directly from [`bitcraze/crazyflie-firmware`](https://github.com/bitcraze/crazyflie-firmware).

| 3D Obstacle Avoidance (CasADi/IPOPT NMPC) | Agile 3D Figure-8 Tracking |
| :---: | :---: |
| ![NMPC Obstacles 3D](assets/nmpc_obstacles_3d.gif) | ![NMPC Figure-8 3D](assets/nmpc_figure8_3d.gif) |

| Autonomy Dojo Telemetry Summary | NMPC vs. Stock Firmware Obstacle Benchmark |
| :---: | :---: |
| ![Dojo Summary](assets/crazyflie_dojo_autonomy_summary.png) | ![NMPC vs Firmware](assets/nmpc_vs_firmware_obstacles.png) |

---

## Architecture

- **`crazyflie_dojo/`** — `1000 Hz` MuJoCo world (`mujoco_world.py`), zero-prior `4 cm` 2.5D/3D occupancy mapper + A\* + MPPI + `100 Hz` OSQP MPC (`perception_planning.py`), Koopman-conformal uncertainty module (`koopman_conformal.py`), and dual-pass OpenGL split-screen renderer (`renderer_split.py`).
- **`crazyflie_mpc/`** — Firmware-grounded `1000 Hz` 17-state RK4 plant (`dynamics.py`, `params.py`), CasADi/IPOPT SE(3) quaternion NMPC (`nmpc_controller.py`), stock `controller_lee.c` baseline (`geometric_baseline.py`), and 3D flight animator (`animate_3d.py`).
- **`run_dojo_live_server.py`** — Interactive live WebSocket + browser streaming server with on-demand crate drops.
- **`tests/`** — Automated verification suites for both the NMPC stack (`test_crazyflie_mpc.py`) and the MuJoCo Flight Dojo (`test_crazyflie_dojo.py`).

---

## Quick Start

```bash
git clone https://github.com/kucukdemiral/crazyflie-mujoco-dojo.git
cd crazyflie-mujoco-dojo
pip install -r requirements.txt

# Run automated tests
pytest -v

# Run MuJoCo "Reality vs. What the Crazyflie Knows" simulation & split-screen renderer
python run_dojo_simulation.py

# Optional: Launch live interactive WebSocket MuJoCo Dojo server
python run_dojo_live_server.py

# Run CasADi SE(3) NMPC vs. stock firmware benchmarks
python run_simulation.py
```

---

## License

MIT License — see [LICENSE](./LICENSE). Physical parameters reference the open-source [`bitcraze/crazyflie-firmware`](https://github.com/bitcraze/crazyflie-firmware) repository.

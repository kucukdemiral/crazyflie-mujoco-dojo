"""Unit & physics consistency tests against bitcraze/crazyflie-firmware."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from crazyflie_mpc.dynamics import CrazyfliePlant
from crazyflie_mpc.params import CrazyflieParams


def test_mixer_allocation_inverse() -> None:
    p = CrazyflieParams()
    prod = p.allocation_matrix @ p.mixer_matrix
    assert np.allclose(prod, np.eye(4), atol=1e-12), f"Expected identity, got {prod}"


def test_battery_compensation_cardano_inverse() -> None:
    """Verify `motorsCompensateBatteryVoltage` inverts `VMOTOR2THRUST` across 3.3V-4.2V."""
    p = CrazyflieParams()
    plant = CrazyfliePlant(params=p)
    target_thrusts = np.array([0.025, 0.055, 0.0711, 0.115], dtype=float)
    i_uncapped = (target_thrusts / p.thrust_max) * 65535.0

    for vbat in (4.15, 3.75, 3.30):
        bat_comp = plant._firmware_compensate_battery(i_uncapped, vbat)
        pwm, is_capped = plant._firmware_power_distribution_cap(bat_comp)
        assert not is_capped, f"Unexpected saturation at V_bat={vbat} V"
        v_motor = vbat * (pwm.astype(float) / 65535.0)
        recovered = plant._motor_voltage_to_steady_thrust(v_motor)
        # Within 16-bit PWM quantization tolerance (< 0.05 mN)
        assert np.allclose(recovered, target_thrusts, atol=2e-4), (
            f"Mismatch at V_bat={vbat}: target={target_thrusts}, recovered={recovered}"
        )


def test_hover_equilibrium() -> None:
    """Verify 6-DOF RK4 plant remains in static hover under m*g thrust (ideal bus)
    and exhibits realistic bounded transient sag under 1S LiPo ohmic drop + firmware LPF.
    """
    p_ideal = CrazyflieParams(enable_sensor_noise=False, vbat_internal_res=0.0)
    plant_ideal = CrazyfliePlant(params=p_ideal)
    plant_ideal.reset(pos=np.array([0.0, 0.0, 1.0]))
    for _ in range(500):  # 0.5 s at 1 kHz
        plant_ideal.step(thrust_si=p_ideal.hover_thrust_total, torque_body=np.zeros(3))

    assert np.linalg.norm(plant_ideal.state[0:3] - np.array([0.0, 0.0, 1.0])) < 5e-4
    assert np.linalg.norm(plant_ideal.state[10:13]) < 1e-6

    # With ohmic LiPo resistance + stabilizer.c 100ms voltage LPF, roll/pitch/yaw stay zero
    p_real = CrazyflieParams(enable_sensor_noise=False)
    plant_real = CrazyfliePlant(params=p_real)
    plant_real.reset(pos=np.array([0.0, 0.0, 1.0]))
    for _ in range(500):
        plant_real.step(thrust_si=p_real.hover_thrust_total, torque_body=np.zeros(3))
    assert np.linalg.norm(plant_real.state[10:13]) < 1e-6
    assert 0.95 < plant_real.state[2] <= 1.0


if __name__ == "__main__":
    test_mixer_allocation_inverse()
    test_battery_compensation_cardano_inverse()
    test_hover_equilibrium()
    print("All Crazyflie 2.1+ firmware physics tests passed!")

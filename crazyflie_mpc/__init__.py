"""Crazyflie 2.1+ Nonlinear Model Predictive Control & 6-DOF Flight Simulator.

Grounded directly in physical constants, motor mixing, battery compensation,
and multi-rate control loops from bitcraze/crazyflie-firmware.
"""

from .params import CrazyflieParams
from .dynamics import CrazyfliePlant

__all__ = ["CrazyflieParams", "CrazyfliePlant"]


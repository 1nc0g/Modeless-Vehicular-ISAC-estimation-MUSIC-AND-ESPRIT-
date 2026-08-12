"""
steering.py
Uniform linear array (ULA) steering vectors, eq. (2) in the paper.
Half-wavelength spacing is assumed, so the array manifold depends
only on cos(theta).
"""
import numpy as np


def steering_vector(theta: float, N: int) -> np.ndarray:
    """
    Generic ULA steering vector of length N, angle theta in radians.
    Matches eq. (2): a(theta) = (1/sqrt(N)) [1, e^{-j*pi*cos(theta)}, ...]^T
    """
    n = np.arange(N)
    return (1.0 / np.sqrt(N)) * np.exp(-1j * np.pi * n * np.cos(theta))


def a_tx(theta: float, Nt: int) -> np.ndarray:
    """RSU transmit steering vector a(theta)."""
    return steering_vector(theta, Nt)


def b_rx(theta: float, Nr: int) -> np.ndarray:
    """RSU receive steering vector b(theta)."""
    return steering_vector(theta, Nr)


def v_vehicle(phi: float, Nv: int) -> np.ndarray:
    """Vehicle-side receive steering vector v(phi)."""
    return steering_vector(phi, Nv)

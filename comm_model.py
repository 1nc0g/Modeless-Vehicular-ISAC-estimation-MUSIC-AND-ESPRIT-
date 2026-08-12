"""
comm_model.py
Path loss, receive SNR, and achievable communication rate,
eq. (9)-(11).
"""
import numpy as np
from steering import a_tx, v_vehicle
from config import SystemConfig


def path_loss(d, cfg: SystemConfig):
    """alpha_n = alpha_ref * d^-1 * exp(j*2*pi*fc/c*d), eq. (9)."""
    phase = np.exp(1j * 2 * np.pi * cfg.fc / cfg.c * d)
    return cfg.alpha_ref * (d ** -1) * phase


def beamforming_gain(theta_true, theta_steer, phi_true, phi_hat, cfg: SystemConfig):
    """
    rho_n = w^H v(phi_n) a^H(theta_n) f_n, eq. (10) definition.
    f_n = a(theta_steer) (transmit beam toward predicted angle)
    w   = v(phi_hat)     (vehicle receive combiner from MUSIC)
    """
    a_true = a_tx(theta_true, cfg.Nt)
    f_n = a_tx(theta_steer, cfg.Nt)
    v_true = v_vehicle(phi_true, cfg.Nv)
    w = v_vehicle(phi_hat, cfg.Nv)

    array_term = np.vdot(a_true, f_n)          # a^H(theta_n) f_n
    spatial_term = np.vdot(w, v_true)           # w^H v(phi_n)
    return spatial_term * array_term


def achievable_rate(d_true, theta_true, theta_steer, phi_true, phi_hat, cfg: SystemConfig):
    """
    Computes h_n (eq. 10) and R_n = log2(1 + p*h_n) (eq. 11).
    """
    alpha_n = path_loss(d_true, cfg)
    rho_n = beamforming_gain(theta_true, theta_steer, phi_true, phi_hat, cfg)

    h_n = (cfg.kappa_C ** 2) * (np.abs(alpha_n) ** 2) * (np.abs(rho_n) ** 2) / cfg.sigma_C2
    rate = np.log2(1 + cfg.p_tx * h_n)
    return rate, h_n

"""
radar_model.py
Radar echo / matched-filter model and measurement noise covariance,
eq. (1), (4)-(7), (20).
"""
import numpy as np
from steering import a_tx, b_rx
from config import SystemConfig


def reflection_coeff(rcs: float, d: float) -> float:
    """beta_n = eps_n / (2*d_n), eq. (4)."""
    return rcs / (2.0 * d)


def matched_filter_gain(theta_true, theta_pred, Nt):
    """delta_n = a^H(theta_n) a(theta_hat[n|n-1]), used in eq. (7)."""
    a_true = a_tx(theta_true, Nt)
    a_pred = a_tx(theta_pred, Nt)
    return np.vdot(a_true, a_pred)  # complex inner product


def noise_variances(cfg: SystemConfig, beta_n, delta_n):
    """
    sigma_theta^2, sigma_tau^2 from eq. (7).
    """
    p, G = cfg.p_tx, cfg.G
    sigma_theta2 = (cfg.a2**2 * cfg.sigma_R2) / (G * p)
    sigma_tau2 = (cfg.a1**2 * cfg.sigma_R2) / (
        G * p * cfg.kappa_R**2 * np.abs(beta_n)**2 * np.abs(delta_n)**2
    )
    return sigma_theta2, sigma_tau2


def measurement_g(q, theta_pred, cfg: SystemConfig):
    """
    Implements g(q_n) from eq. (6) & (5), i.e. the noiseless part of
    r_n = [y_tilde_n ; tau_hat_n]. We simulate the Nr-length matched
    filter output vector plus the scalar delay estimate.

    q = (theta, d, beta)
    theta_pred = theta_hat[n|n-1]  (the predicted/steered angle, eq. 3)
    """
    theta, d, beta = q
    Nt, Nr, c = cfg.Nt, cfg.Nr, cfg.c

    a_true = a_tx(theta, Nt)
    a_pred = a_tx(theta_pred, Nt)
    b_true = b_rx(theta, Nr)

    delta_n = np.vdot(a_true, a_pred)  # beamforming gain
    y_tilde = (cfg.kappa_R * beta * np.sqrt(cfg.p_tx)
               * b_true * np.conj(delta_n))  # Nr-vector, eq. (6)

    # NOTE ON UNITS: eq. (5) defines tau_hat = 2d/c + z_tau (seconds).
    # Solving a linear system that mixes raw seconds (~1e-8) with
    # radians (~O(1)) and meters (~O(10)) is numerically catastrophic
    # (condition number blows up past double precision). Since
    # tau = 2d/c is an exact linear rescaling, we equivalently expose
    # a *distance* measurement d_meas = (c/2)*tau_hat = d + (c/2)*z_tau,
    # which is physically identical information but properly scaled.
    d_mean = d  # noiseless part of the (rescaled) delay measurement

    return y_tilde, d_mean, delta_n


def generate_measurement(q_true, theta_pred, cfg: SystemConfig, rng):
    """
    Simulates a noisy measurement r_n = g(q_n) + z_n, eq. (20),
    with covariance Q_n = diag(sigma_theta^2 * I_Nr, sigma_tau^2).
    Returns r_n (complex Nr+1 vector) and Q_n (real Nr+1 diag matrix).
    """
    theta, d, beta = q_true
    y_tilde_mean, d_mean, delta_n = measurement_g(q_true, theta_pred, cfg)

    sigma_theta2, sigma_tau2 = noise_variances(cfg, beta, delta_n)
    sigma_d2 = (cfg.c / 2) ** 2 * sigma_tau2  # rescaled to distance units

    noise_y = (rng.normal(0, np.sqrt(sigma_theta2 / 2), cfg.Nr)
               + 1j * rng.normal(0, np.sqrt(sigma_theta2 / 2), cfg.Nr))
    noise_d = rng.normal(0, np.sqrt(sigma_d2))

    y_tilde = y_tilde_mean + noise_y
    d_hat_meas = d_mean + noise_d

    r_n = np.concatenate([y_tilde, [d_hat_meas]])
    Q_n = np.diag(np.concatenate([np.full(cfg.Nr, sigma_theta2), [sigma_d2]]))
    return r_n, Q_n, delta_n

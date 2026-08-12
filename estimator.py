"""
estimator.py
First-order (EKF-style) linearization of the nonlinear measurement
function g(q_n) about the predicted state q_hat[n|n-1], followed by
the maximum-likelihood (weighted least-squares) estimator.
Implements eq. (21)-(25).
"""
import numpy as np
from radar_model import measurement_g


def numerical_jacobian(q_pred, theta_pred, cfg, rng, eps=1e-6):
    """
    Numerically evaluate G_n = dg/dq at q_n = q_hat[n|n-1], eq. (21).
    g(q) is complex (Nr entries) stacked with 1 real entry (tau),
    so we build a real-valued Jacobian by stacking real/imag parts.
    """
    theta0, d0, beta0 = q_pred

    def g_stacked(q):
        y_tilde, d_mean, _ = measurement_g(q, theta_pred, cfg)
        return np.concatenate([y_tilde.real, y_tilde.imag, [d_mean]])

    g0 = g_stacked(q_pred)
    n_out = g0.shape[0]
    G = np.zeros((n_out, 3))

    for i, delta in enumerate([eps, eps, eps * max(abs(beta0), 1e-3)]):
        q_perturbed = list(q_pred)
        q_perturbed[i] += delta
        g_pert = g_stacked(tuple(q_perturbed))
        G[:, i] = (g_pert - g0) / delta

    return G, g0


def ml_estimate(r_n, Q_n, q_pred, theta_pred, cfg, rng):
    """
    Weighted least-squares / ML estimate of q_n given noisy measurement
    r_n, following eq. (22)-(24).

    r_n is complex (Nr) + 1 real tau sample -> we stack real/imag/tau
    to keep everything real, and correspondingly expand Q_n.
    """
    Nr = cfg.Nr
    y_tilde_meas = r_n[:Nr]
    d_meas = r_n[Nr].real

    r_stacked = np.concatenate([y_tilde_meas.real, y_tilde_meas.imag, [d_meas]])

    # Expand covariance: sigma_theta^2 applies equally to real & imag parts
    sigma_theta2 = np.diag(Q_n)[:Nr]
    sigma_d2 = np.diag(Q_n)[Nr]
    Q_stacked = np.diag(np.concatenate([sigma_theta2 / 2, sigma_theta2 / 2, [sigma_d2]]))

    G_n, g0 = numerical_jacobian(q_pred, theta_pred, cfg, rng)

    # r_tilde_n = r_n - g(q_hat[n|n-1]) + G_n * q_hat[n|n-1]   (eq. 23)
    q_pred_vec = np.array(q_pred)
    r_tilde = r_stacked - g0 + G_n @ q_pred_vec

    # Whiten by Q^{-1/2} and solve via lstsq (pinv-based) rather than a
    # raw normal-equations inverse: G_n's columns span very different
    # physical units/scales, so explicitly forming (G^H Q^-1 G)^-1 can
    # be numerically unstable even at moderate condition numbers.
    Q_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(Q_stacked)))
    A_w = Q_inv_sqrt @ G_n
    b_w = Q_inv_sqrt @ r_tilde
    q_hat, *_ = np.linalg.lstsq(A_w, b_w, rcond=None)  # eq. (24), stably

    theta_hat, d_hat, beta_hat = q_hat

    # Sanity clamp using ABSOLUTE physical bounds, not a gate relative
    # to q_pred. A relative "how far from the prediction" gate creates
    # a self-sustaining lock-out: once the prediction itself drifts,
    # it starts rejecting perfectly good fresh measurements too.
    #
    # Root-cause note: analyzing the closed loop as a linear recursion
    # e_n = s*noise_n + (1-s)*(3 e_{n-1} - 3 e_{n-2} + e_{n-3}) shows
    # the cubic predictor's (3,-3,1) feedback has characteristic roots
    # AT/OUTSIDE the unit circle unless the raw (fresh) estimate is
    # trusted almost fully each epoch (s close to 1). Heavy smoothing
    # toward the prediction (small s) reintroduces unstable positive
    # feedback rather than damping it. So: trust the raw estimate,
    # and only clamp genuinely non-physical solver outliers.
    accepted = (d_hat > 1.0) and (d_hat < 500.0) and (-np.pi < theta_hat < np.pi)
    if not accepted:
        theta_p, d_p, beta_p = q_pred
        theta_hat, d_hat, beta_hat = theta_p, d_p, beta_p

    return theta_hat, d_hat, beta_hat, accepted

"""
music_aoa.py
Vehicle-side AoA estimation via MUSIC and receive-combiner design.
Implements eq. (26)-(31).
"""
import numpy as np
from steering import v_vehicle


def received_signal_snapshots(phi_true, cfg, rng, n_snapshots=64):
    """
    Simulate n_snapshots samples of the pre-combining received signal
    at the vehicle, eq. (27), to build the sample covariance matrix.
    Uses a simplified scalar effective-gain model since s_n(t), a(theta),
    f_n collapse into one complex amplitude alpha_n * kappa_C * delta_n.
    """
    Nv = cfg.Nv
    v_true = v_vehicle(phi_true, Nv)

    # effective complex gain (amplitude term in eq. 27); normalized here
    eff_gain = np.sqrt(cfg.p_tx) * cfg.kappa_C

    symbols = (rng.normal(0, 1, n_snapshots) + 1j * rng.normal(0, 1, n_snapshots)) / np.sqrt(2)
    noise = (rng.normal(0, np.sqrt(cfg.sigma_C2 / 2), (Nv, n_snapshots))
             + 1j * rng.normal(0, np.sqrt(cfg.sigma_C2 / 2), (Nv, n_snapshots)))

    Y = eff_gain * np.outer(v_true, symbols) + noise
    return Y  # Nv x n_snapshots


def music_spectrum(Y, Nv, n_signal=1, n_grid=720):
    """
    Compute R_y (eq. 28), eigendecompose (eq. 29), form the MUSIC
    spectrum (eq. 31) over a grid of candidate angles in (0, pi).
    """
    n_snap = Y.shape[1]
    Ry = (Y @ Y.conj().T) / n_snap  # sample covariance, eq. (28)

    eigvals, eigvecs = np.linalg.eigh(Ry)
    order = np.argsort(eigvals)[::-1]  # descending
    eigvecs = eigvecs[:, order]

    Un = eigvecs[:, n_signal:]  # noise subspace, eq. (29)-(30)

    phi_grid = np.linspace(1e-3, np.pi - 1e-3, n_grid)
    spectrum = np.zeros(n_grid)
    for i, phi in enumerate(phi_grid):
        v = v_vehicle(phi, Nv)
        denom = np.real(v.conj().T @ Un @ Un.conj().T @ v)
        spectrum[i] = 1.0 / max(denom, 1e-12)  # eq. (31)

    return phi_grid, spectrum


def estimate_aoa(phi_true, cfg, rng):
    """
    Full pipeline: generate snapshots -> MUSIC spectrum -> pick peak
    -> build receive combiner w = v(phi_hat), eq. (26).
    """
    if cfg.Nv < 2:
        # MUSIC needs a noise subspace (Nv - n_signal >= 1); for a
        # single-antenna vehicle there's nothing to estimate/combine.
        phi_hat = phi_true
        w = v_vehicle(phi_hat, cfg.Nv)
        return phi_hat, w

    Y = received_signal_snapshots(phi_true, cfg, rng)
    phi_grid, spectrum = music_spectrum(Y, cfg.Nv)
    phi_hat = phi_grid[np.argmax(spectrum)]
    w = v_vehicle(phi_hat, cfg.Nv)
    return phi_hat, w

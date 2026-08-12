"""
ESPRIT.py
Vehicle-side AoA estimation via ESPRIT (Estimation of Signal Parameters
via Rotational Invariance Techniques, Roy & Kailath 1989), as a
drop-in alternative to music_aoa.py's MUSIC-based estimate_aoa().

Same role as eq. (26)-(31) in the paper (vehicle-side AoA estimation
feeding the receive combiner w = v(phi_hat), eq. 26), but replaces the
MUSIC spectral search (eq. 31) with a closed-form eigenvalue solve —
no grid search needed.

Reuses music_aoa.received_signal_snapshots for the pre-combining
received-signal model (eq. 27) so both estimators see identical data
when compared head-to-head; only the AoA estimation step differs.
"""
import numpy as np
from steering import v_vehicle
from music_aoa import received_signal_snapshots


def esprit_spectrum(Y, Nv, n_signal=1):
    """
    Core ESPRIT estimation.

    ESPRIT exploits the ULA's shift-invariance: since
        v(phi) = (1/sqrt(Nv)) [1, e^{-j*pi*cos(phi)}, ..., e^{-j*pi*(Nv-1)*cos(phi)}]^T,
    two overlapping subarrays (elements 0..Nv-2 and 1..Nv-1) are related
    by a single rotation e^{-j*pi*cos(phi)} per source. Given that
    rotation as an eigenvalue, phi is recovered in closed form —
    no spectrum peak search (eq. 31) is needed.

    Steps:
      1. Sample covariance R_y (eq. 28) -> eigendecompose (eq. 29).
      2. Signal subspace Es = top n_signal eigenvectors.
      3. Split into overlapping subarrays Es1 = Es[:-1], Es2 = Es[1:].
      4. Solve the rotation operator Psi (LS-ESPRIT): Es2 = Es1 @ Psi.
      5. Eigenvalues of Psi are the per-source rotations e^{-j*pi*cos(phi)}.

    Returns the estimated phi(s) (array of length n_signal).
    """
    n_snap = Y.shape[1]
    Ry = (Y @ Y.conj().T) / n_snap  # sample covariance, eq. (28)

    eigvals, eigvecs = np.linalg.eigh(Ry)
    order = np.argsort(eigvals)[::-1]  # descending
    eigvecs = eigvecs[:, order]

    Es = eigvecs[:, :n_signal]  # signal subspace (cf. eq. 29's u_s)

    # Overlapping subarray selection (shift-invariance structure)
    Es1 = Es[:-1, :]
    Es2 = Es[1:, :]

    # LS-ESPRIT: Psi = pinv(Es1) @ Es2 solves Es2 ~= Es1 @ Psi.
    # (TLS-ESPRIT is a common refinement that also accounts for noise
    # in Es1, not just Es2; omitted here for simplicity.)
    Psi = np.linalg.pinv(Es1) @ Es2

    rotations = np.linalg.eigvals(Psi)  # e^{-j*pi*cos(phi_k)} per source

    # angle(rotation) = -pi*cos(phi) (mod 2*pi) -> cos(phi) = -angle/pi
    cos_phi = np.clip(-np.angle(rotations) / np.pi, -1.0, 1.0)
    phi_estimates = np.arccos(cos_phi)
    return phi_estimates


def estimate_aoa_esprit(phi_true, cfg, rng):
    """
    Full pipeline: generate snapshots -> ESPRIT -> build receive
    combiner w = v(phi_hat), eq. (26). Same signature as
    music_aoa.estimate_aoa so the two are interchangeable.
    """
    if cfg.Nv < 2:
        # ESPRIT needs at least 2 elements to form the two overlapping
        # 1-element subarrays; for a single-antenna vehicle there's
        # nothing to estimate/combine (same as the MUSIC fallback).
        phi_hat = phi_true
        w = v_vehicle(phi_hat, cfg.Nv)
        return phi_hat, w

    Y = received_signal_snapshots(phi_true, cfg, rng)
    phi_estimates = esprit_spectrum(Y, cfg.Nv, n_signal=1)
    phi_hat = phi_estimates[0]
    w = v_vehicle(phi_hat, cfg.Nv)
    return phi_hat, w

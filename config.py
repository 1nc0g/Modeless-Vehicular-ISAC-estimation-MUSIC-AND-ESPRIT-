"""
config.py
System-level parameters for the model-free radar-assisted
predictive beamforming simulation (Liu & Masouros, Part III).
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class SystemConfig:
    # Antenna array sizes
    Nt: int = 64          # RSU transmit antennas
    Nr: int = 64          # RSU receive antennas
    Nv: int = 8           # Vehicle antennas

    # RF / waveform parameters
    fc: float = 30e9       # carrier frequency (Hz)
    c: float = 3e8         # speed of light (m/s)
    dT: float = 0.01       # transmission epoch duration (s)
    G: int = 10            # matched-filter gain (pulse length)

    # Power / noise. p_tx is set relative to sigma_R2 to hit a target
    # transmit SNR (paper defines SNR = p_tx / sigma_R^2, Sec. IV).
    # The paper's own Fig. 4/5 show the 0dB regime is noticeably less
    # stable than 20dB; we default to 20dB so the closed-loop predictor
    # (which recursively amplifies per-epoch estimation noise via the
    # 3x_n - 3x_{n-1} + x_{n-2} extrapolation) stays well-behaved.
    sigma_R2: float = 1.0   # radar noise variance
    sigma_C2: float = 1.0   # communication noise variance
    snr_db: float = 20.0    # transmit SNR in dB -> sets p_tx

    @property
    def p_tx(self) -> float:
        return self.sigma_R2 * 10 ** (self.snr_db / 10)

    # Measurement-noise scaling factors (eq. 7)
    a1: float = 2.1e-7
    a2: float = 1.0

    # Reference path loss at 1 m (eq. 9)
    alpha_ref: float = 1.0

    @property
    def kappa_R(self) -> float:
        return np.sqrt(self.Nt * self.Nr)

    @property
    def kappa_C(self) -> float:
        return np.sqrt(self.Nt * self.Nv)

"""
predictor.py
Model-free predictive beamforming: predicts the vehicle's next
(x, y) position, then converts to polar (theta, d), then predicts
the reflection coefficient beta. Implements eq. (13)-(19).

State kept across calls:
    xy_hist   -> last 3 (x, y) points  [n-2, n-1, n]
    d_hist    -> last 2 distances      [n-1, n]
    beta_hist -> last 2 reflection coeffs [n-1, n]
"""
from collections import deque
import numpy as np


class TrajectoryPredictor:
    def __init__(self, xy_init, d_init, beta_init):
        """
        xy_init   : list/array of 3 (x, y) tuples, oldest first -> newest
        d_init    : list/array of 2 distances,   [n-1, n]
        beta_init : list/array of 2 reflection coeffs, [n-1, n]
        """
        assert len(xy_init) == 3, "need 3 seed trajectory points"
        assert len(d_init) == 2 and len(beta_init) == 2, \
            "need 2 seed (d, beta) pairs"

        self.xy_hist = deque(xy_init, maxlen=3)
        self.d_hist = deque(d_init, maxlen=2)
        self.beta_hist = deque(beta_init, maxlen=2)

    def predict(self):
        """
        Returns q_hat_next = (theta_hat, d_hat, beta_hat) predicted
        one epoch ahead, following eq. (13)-(18).
        """
        (x_n2, y_n2), (x_n1, y_n1), (x_n, y_n) = self.xy_hist

        # Step 1: predict next (x, y) -- eq. (13)-(14)
        x_next = 3 * x_n - 3 * x_n1 + x_n2
        y_next = 3 * y_n - 3 * y_n1 + y_n2

        # Step 2: polar conversion -- eq. (15). Use atan2 (not atan!)
        d_next = np.sqrt(x_next**2 + y_next**2)
        theta_next = np.arctan2(y_next, x_next)

        # Step 3: predict reflection coefficient -- eq. (16)-(18)
        beta_n1, beta_n = self.beta_hist
        d_n1, d_n = self.d_hist
        eps_next = beta_n * d_n + beta_n1 * d_n1
        beta_next = eps_next / (2.0 * d_next)

        return theta_next, d_next, beta_next, (x_next, y_next)

    def update(self, x_new, y_new, d_new, beta_new, predicted=None, smoothing=1.0):
        """
        Push the newly *estimated* (post ML-estimation) state into
        history. `predicted` is the (theta, d, beta, (x,y)) tuple this
        predictor produced for this epoch (i.e. the return value of
        the `predict()` call the caller already made). If given,
        `smoothing` blends the raw estimate with that prediction
        (complementary/alpha filtering):
            x_stored = smoothing*x_new + (1-smoothing)*x_predicted
        The cubic extrapolator's (3,-3,1) coefficients amplify any
        per-epoch estimation noise by a factor of sqrt(19)~=4.4; light
        smoothing here damps that amplification so noise doesn't
        compound epoch over epoch, at the cost of a small added lag.
        Set smoothing=1.0 (or predicted=None) to store raw estimates.
        """
        if predicted is not None and smoothing < 1.0:
            _, d_p, beta_p, (x_p, y_p) = predicted
            x_new = smoothing * x_new + (1 - smoothing) * x_p
            y_new = smoothing * y_new + (1 - smoothing) * y_p
            d_new = smoothing * d_new + (1 - smoothing) * d_p
            beta_new = smoothing * beta_new + (1 - smoothing) * beta_p

        self.xy_hist.append((x_new, y_new))
        self.d_hist.append(d_new)
        self.beta_hist.append(beta_new)

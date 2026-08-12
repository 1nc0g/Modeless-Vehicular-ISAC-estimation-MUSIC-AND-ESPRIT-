"""
trajectory.py
Generates a synthetic curved vehicle trajectory (RSU fixed at the
origin), reconstructed to match Fig. 2 in the paper.

Note on fidelity: Fig. 2 is a rasterized plot in the PDF, not a
formula the paper gives, so this is a reconstruction from its visible
features (confirmed against the actual figure) rather than a
pixel-exact digitization:
  - RSU marker at the origin.
  - The road is a "hook"/sideways-parabola shape: it sweeps in from
    the upper region (~x=45, y=+75), curves inward to its closest
    approach to the RSU (~x=13, y=0), then curves back out to the
    lower region (~x=45, y=-78). X is therefore NOT monotonic along
    the path -- it decreases then increases, unlike a straight
    highway. Y sweeps ~monotonically from +75 to -78.
"""
import numpy as np


def generate_trajectory(n_points=1350, x_min=13.0, x_end=45.0, y_span=(75.0, -78.0)):
    """
    Returns x(t), y(t) arrays of length n_points tracing the hook
    shape from Fig. 2: y sweeps ~linearly from y_span[0] to y_span[1],
    and x follows a sideways parabola x(y) = x_min + k*y^2 that is
    x_min at y=0 (closest approach to the RSU) and x_end at both
    y_span endpoints (matching the figure's near-symmetric top/bottom
    reach back out to x~45).
    """
    y = np.linspace(y_span[0], y_span[1], n_points)
    y_half_range = max(abs(y_span[0]), abs(y_span[1]))
    k = (x_end - x_min) / (y_half_range ** 2)
    x = x_min + k * y ** 2
    return x, y


def true_state(x, y, eps_rcs=1.0):
    """
    Given true Cartesian coordinates, returns true (theta, d, beta)
    and an assumed vehicle-side AoA phi. Geometrically phi is taken
    as pi - theta (line of sight looking back toward the RSU); this
    is a simplifying modeling choice since the paper does not fix an
    explicit theta/phi relationship (Sec. II notes phi_n != theta_n
    in general, but leaves the vehicle heading unspecified).
    """
    d = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    beta = eps_rcs / (2.0 * d)
    phi = np.pi* 4/9 - theta
    return theta, d, beta, phi

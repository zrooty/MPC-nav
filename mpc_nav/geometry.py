"""Geometry helpers: angle wrapping, circle path, orbit error metrics."""
from __future__ import annotations
import math
from typing import NamedTuple, Tuple
import numpy as np

from . import config


def wrap(a: float) -> float:
    """Wrap angle to (-π, π]."""
    return math.atan2(math.sin(a), math.cos(a))


class RadialKinematics(NamedTuple):
    """Groundspeed and radial-error quantities shared by the loiter laws."""
    vg: np.ndarray   # ground-velocity vector [N, E]
    Vg: float        # groundspeed magnitude (floored at 1.0)
    A: np.ndarray    # vector from circle centre to aircraft [N, E]
    r: float         # distance to centre (+1e-9 guard)
    Ahat: np.ndarray # radial unit vector
    e_r: float       # signed radial error rho - R (>0 outside)
    rdot: float      # radial velocity Ahat·vg (>0 moving outward)


def radial_kinematics(x: np.ndarray, wind: Tuple[float, float],
                      path: "CirclePath") -> RadialKinematics:
    """Common groundspeed + radial-error block used by L1/PI/PID loiter laws.

    Centralises the ``+1e-9`` distance guard and the ``max(1.0, …)``
    groundspeed floor so the three controllers stay consistent.
    Accepts both 7-state (2D) and 11-state (3D) state vectors.
    """
    n, e, chi, mu, p, V, thr = x[:7]
    Vh = V * math.cos(float(x[8])) if len(x) >= 9 else V
    wn, we = wind
    vg = np.array([Vh * math.cos(chi) + wn, Vh * math.sin(chi) + we])
    Vg = max(1.0, float(np.linalg.norm(vg)))
    A = np.array([n, e]) - np.asarray(path.C, dtype=float)
    r = float(np.linalg.norm(A)) + 1e-9
    Ahat = A / r
    return RadialKinematics(vg, Vg, A, r, Ahat, r - path.R, float(Ahat @ vg))


class CirclePath:
    def __init__(self, C: Tuple[float, float], R: float, cw: bool = True):
        self.C = tuple(C)
        self.R = float(R)
        self.cw = bool(cw)

    @property
    def dir_sign(self) -> int:
        """Standard NED orbit direction sign: +1 for CW (right bank), -1 for CCW."""
        return +1 if self.cw else -1

    def closest_angle(self, p: Tuple[float, float]) -> float:
        r = np.array(p, dtype=float) - np.asarray(self.C, dtype=float)
        return math.atan2(r[1], r[0])


def make_start_state(pos, heading_type, bank0, Va_init, thr_init,
                     h_init: float | None = None,
                     gamma_init: float = 0.0,
                     theta_init: float | None = None) -> np.ndarray:
    """Build the 11-state initial vector [n, e, chi, mu, p, V, thr, h, gamma, theta, q].

    Uses standard NED heading convention matching dynamics.py:
    chi = 0 is North (n_dot = V), chi = +pi/2 is East (e_dot = V).
    """
    from .dynamics import trim_alpha
    n0, e0 = pos
    if isinstance(heading_type, (int, float)):
        chi0 = float(heading_type)
    elif heading_type == "to_center":
        chi0 = math.atan2(config.circle_C[1] - e0, config.circle_C[0] - n0)
    elif heading_type == "north":
        chi0 = 0.0
    elif heading_type == "east":
        chi0 = math.pi / 2.0
    else:
        raise ValueError("Unknown start_heading_type")
    h0 = float(getattr(config, "start_alt", 50.0) if h_init is None else h_init)
    gam0 = float(gamma_init)
    th0 = float(gam0 + trim_alpha(float(Va_init), float(bank0)) if theta_init is None else theta_init)
    return np.array(
        [n0, e0, chi0, bank0, 0.0, float(Va_init), float(thr_init), h0, gam0, th0, 0.0],
        dtype=float,
    )


def crosstrack_series(path: CirclePath, n_series, e_series) -> np.ndarray:
    C = np.asarray(path.C)
    return np.array([np.linalg.norm(np.array([ni, ei]) - C) - path.R
                     for ni, ei in zip(n_series, e_series)])


def orbit_metrics(n, e, chi, C, R, ccw: bool = True):
    """Return (rho, |rho-R|, chi_tangent, echi) for a point relative to a circle.

    Uses standard NED angles (0 = North, +pi/2 = East, increasing CW):
    CW (ccw=False) tangent is theta + pi/2; CCW (ccw=True) tangent is theta - pi/2.
    """
    r = np.array([n, e]) - np.asarray(C, float)
    rho = float(np.linalg.norm(r)) + 1e-9
    theta = math.atan2(r[1], r[0])
    s = -1.0 if ccw else +1.0
    chi_tan = theta + s * (math.pi / 2.0)
    echi = wrap(chi_tan - chi)
    return rho, abs(rho - R), chi_tan, echi

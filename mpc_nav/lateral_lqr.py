"""6-state attitude LQR inner loop (roll + pitch channels) from Nugroho et al. (2022).

State  x = [phi, p, theta, q, psi, r]   (idx 0..5)
Input  u = [tau1, tau2, tau3]           (aileron, elevator, rudder torques)

Active channels:
- Roll  (idx 0, 1 -> tau1 -> aileron_cmd): ``phi_dot = p``, ``p_dot = a_p*p + b_p*aileron``
- Pitch (idx 2, 3 -> tau2 -> elevator_cmd): ``theta_dot = q``,
  ``q_dot = a_alpha*(alpha - alpha0) + a_q*q + b_q*elevator``
- Yaw   (idx 4, 5 -> tau3): coordinated-turn zero-trim dummy channel.

Because the roll, pitch, and yaw blocks are decoupled at trim (q_trim=r_trim=0),
activating the pitch channel leaves the roll gains ``K[0, :2]`` unchanged.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import solve_continuous_are

from . import config
from .dynamics import trim_alpha


# Inertia for ~1.2 kg UAV.
_IXX = 0.05   # [kg.m²] roll inertia
_IYY = 0.10   # [kg.m²] pitch inertia
_IZZ = 0.12   # [kg.m²] yaw inertia


def _build_AB() -> tuple[np.ndarray, np.ndarray]:
    """Linearised 6-state, 3-input attitude matrices at trim (q=r=0)."""
    r_trim = 0.0
    q_trim = 0.0
    a_q = float(getattr(config, "a_q", -3.5))
    a_alpha = float(getattr(config, "a_alpha", -12.0))

    A = np.array([
        [0, 1, 0, 0, 0, 0],
        [0, config.a_p, 0, (_IYY - _IZZ) * r_trim / _IXX, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, (_IZZ - _IXX) * r_trim / _IYY, a_alpha, a_q, 0, 0],
        [0, 0, 0, 0, 0, 1],
        [0, (_IXX - _IYY) * q_trim / _IZZ, 0, 0, 0, 0],
    ], dtype=float)

    B = np.zeros((6, 3))
    B[1, 0] = 1.0 / _IXX   # p_dot from tau1 (aileron)
    B[3, 1] = 1.0 / _IYY   # q_dot from tau2 (elevator)
    B[5, 2] = 1.0 / _IZZ   # r_dot from tau3 (rudder)
    return A, B


# Tuning:
# - Roll:  critically damped (poles ~ -6.3, -9.0 rad/s, 0% overshoot)
# - Pitch: well-damped short-period (poles ~ -6.15 +- 3.69j, zeta ~ 0.86)
_Q_LQR = np.diag([
    8.0,    # phi   – responsive tracking without immediate aileron saturation
    0.25,   # p     – critical roll-rate damping
    25.0,   # theta – crisp pitch tracking for TECS altitude/speed control
    0.60,   # q     – short-period pitch-rate damping
    10.0,   # psi
    4.0,    # r
])
_R_LQR = np.diag([
    1.0,    # tau1 (aileron)
    1.0,    # tau2 (elevator)
    1.0,    # tau3 (rudder)
])


class LateralLQR:
    def __init__(self):
        A, B = _build_AB()
        P = solve_continuous_are(A, B, _Q_LQR, _R_LQR)
        self.K = np.linalg.inv(_R_LQR) @ B.T @ P   # shape (3, 6)

        # Convert torques -> surface deflections (rad)
        self._aileron_scale = 1.0 / (config.b_p * _IXX)
        self._ail_lim = np.radians(config.aileron_limit_deg)

        b_q = float(getattr(config, "b_q", 18.0))
        self._elevator_scale = 1.0 / (b_q * _IYY)
        self._elev_lim = np.radians(float(getattr(config, "elevator_limit_deg", 25.0)))
        self._a_alpha_over_bq = float(getattr(config, "a_alpha", -12.0)) / b_q
        self._alpha0 = trim_alpha(config.Va_ref, mu=0.0)

        print(f"[LateralLQR] K (roll channel, state=[phi,p]): {self.K[0, :2]}")

    def step(self, mu_ref: float, mu: float, p: float) -> float:
        """Aileron command [rad] from roll-channel LQR feedback."""
        x_err = np.array([
            mu - mu_ref,   # phi error
            p,             # p (ref=0 at trim)
            0.0,           # theta
            0.0,           # q
            0.0,           # psi
            0.0,           # r
        ], dtype=float)
        tau1 = float(-self.K[0, :] @ x_err)
        aileron_cmd = tau1 * self._aileron_scale
        return float(np.clip(aileron_cmd, -self._ail_lim, self._ail_lim))

    def step_pitch(self, theta_ref: float, theta: float, q: float,
                   gamma: float = 0.0) -> float:
        """Elevator command [rad] (+ = pitch-up) from pitch-channel LQR + AoA trim FF."""
        x_err = np.array([
            0.0,
            0.0,
            theta - theta_ref,  # theta error
            q,                  # q (ref=0 at trim)
            0.0,
            0.0,
        ], dtype=float)
        tau2 = float(-self.K[1, :] @ x_err)
        alpha = float(theta) - float(gamma)
        elev_ff = -self._a_alpha_over_bq * (alpha - self._alpha0)
        elevator_cmd = elev_ff + tau2 * self._elevator_scale
        return float(np.clip(elevator_cmd, -self._elev_lim, self._elev_lim))

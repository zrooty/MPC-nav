"""Realistic sensor measurement noise model (GPS, Baro, IMU/AHRS, Pitot) for fixed-wing UAV."""
from __future__ import annotations
import math
from typing import NamedTuple
import numpy as np

from . import config
from .geometry import wrap

# Presets: (pos_m, chi_deg, mu_deg, p_dps, Va_mps, h_m, gam_deg, theta_deg, q_dps)
SENSOR_NOISE_PRESETS: dict[str, tuple[float, ...]] = {
    "none":      (0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0),
    "low":       (0.15, 0.50, 0.25, 1.00, 0.15, 0.15, 0.25, 0.25, 1.00),
    "realistic": (0.35, 1.00, 0.50, 2.00, 0.30, 0.35, 0.50, 0.50, 2.00),
}


class SensorNoiseSample(NamedTuple):
    """One outer-step measurement noise realisation applied to plant state."""
    dn: float           # [m]     North position error (correlated GPS/EKF)
    de: float           # [m]     East position error (correlated GPS/EKF)
    dchi: float         # [rad]   Heading / AHRS yaw error
    dmu: float          # [rad]   Roll angle / AHRS bank error
    dp: float           # [rad/s] Roll-rate gyro noise
    dV: float           # [m/s]   Pitot airspeed noise
    dh: float = 0.0     # [m]     Baro/EKF altitude error (correlated)
    dgamma: float = 0.0 # [rad]   Flight-path angle estimate error
    dtheta: float = 0.0 # [rad]   Pitch angle / AHRS error
    dq: float = 0.0     # [rad/s] Pitch-rate gyro noise


class SensorNoise:
    """Paired measurement-noise generator with AR(1) correlated GPS/baro error
    and white Gaussian AHRS / gyro / pitot noise.

    Using a single instance per simulation step exposes all controllers to
    the identical sensor-noise realisation for fair paired comparison.
    """

    def __init__(self, level: str = "none", gps_corr_tau: float = 1.0,
                 seed: int = 101) -> None:
        self.gps_corr_tau = max(0.0, float(gps_corr_tau))
        self.seed = int(seed)
        self.set_level(level)
        self.reset()

    @classmethod
    def from_config(cls) -> "SensorNoise":
        return cls(
            level=getattr(config, "sensor_noise_level", "none"),
            gps_corr_tau=getattr(config, "gps_corr_tau", 1.0),
            seed=getattr(config, "sensor_noise_seed", 101),
        )

    def set_level(self, level: str) -> None:
        lvl = str(level).lower()
        if lvl not in SENSOR_NOISE_PRESETS:
            raise ValueError(
                f"Unknown sensor noise level {level!r}; expected one of {tuple(SENSOR_NOISE_PRESETS)}"
            )
        self.level = lvl
        (pos_m, chi_deg, mu_deg, p_dps, va_mps,
         h_m, gam_deg, th_deg, q_dps) = SENSOR_NOISE_PRESETS[lvl]
        self.sigma_pos = float(pos_m)
        self.sigma_chi = math.radians(chi_deg)
        self.sigma_mu = math.radians(mu_deg)
        self.sigma_p = math.radians(p_dps)
        self.sigma_V = float(va_mps)
        self.sigma_h = float(h_m)
        self.sigma_gamma = math.radians(gam_deg)
        self.sigma_theta = math.radians(th_deg)
        self.sigma_q = math.radians(q_dps)
        self.enabled = (lvl != "none")

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._dn = 0.0
        self._de = 0.0
        self._dh = 0.0

    def step(self, dt: float) -> SensorNoiseSample:
        """Advance correlated GPS/baro error by ``dt`` and draw fresh IMU/pitot noise."""
        if not self.enabled or dt <= 0.0:
            self._dn = self._de = self._dh = 0.0
            return SensorNoiseSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        z = self._rng.standard_normal(10)
        if self.gps_corr_tau > 0.0:
            a = math.exp(-dt / self.gps_corr_tau)
            s_a = math.sqrt(max(0.0, 1.0 - a * a))
            self._dn = a * self._dn + self.sigma_pos * s_a * float(z[0])
            self._de = a * self._de + self.sigma_pos * s_a * float(z[1])
            self._dh = a * self._dh + self.sigma_h * s_a * float(z[6])
        else:
            self._dn = self.sigma_pos * float(z[0])
            self._de = self.sigma_pos * float(z[1])
            self._dh = self.sigma_h * float(z[6])

        return SensorNoiseSample(
            dn=self._dn,
            de=self._de,
            dchi=self.sigma_chi * float(z[2]),
            dmu=self.sigma_mu * float(z[3]),
            dp=self.sigma_p * float(z[4]),
            dV=self.sigma_V * float(z[5]),
            dh=self._dh,
            dgamma=self.sigma_gamma * float(z[7]),
            dtheta=self.sigma_theta * float(z[8]),
            dq=self.sigma_q * float(z[9]),
        )

    @staticmethod
    def corrupt(x: np.ndarray, sample: SensorNoiseSample) -> np.ndarray:
        """Return a measured copy of 7- or 11-state plant vector ``x``."""
        if not any(v != 0.0 for v in sample):
            return x
        xm = x.copy()
        xm[0] += sample.dn
        xm[1] += sample.de
        xm[2] = wrap(float(xm[2]) + sample.dchi)
        xm[3] += sample.dmu
        xm[4] += sample.dp
        xm[5] = max(1.0, float(xm[5]) + sample.dV)
        if len(xm) >= 11:
            xm[7] += sample.dh
            xm[8] += sample.dgamma
            xm[9] += sample.dtheta
            xm[10] += sample.dq
        return xm


def sensor_noise_str() -> str:
    """Human-readable label for the configured sensor noise level."""
    return str(getattr(config, "sensor_noise_level", "none"))


class StateFilter:
    """Lightweight kinematic complementary filter (EKF-lite) for MPC state & wind rate.

    Predicts horizontal position, heading, and bank angle forward by ``Ts``
    using the previous state estimate before fusing with noisy measurements,
    attenuating high-frequency GPS/AHRS/gyro jitter with minimal phase lag.
    Also estimates the horizontal wind rate ``(wdn, wde)`` for rotating/gusting
    wind propagation inside the MPC horizon.
    """

    def __init__(self, Ts: float | None = None,
                 alpha_pos: float = 0.55,
                 alpha_chi: float = 0.50,
                 alpha_mu: float = 0.55,
                 alpha_p: float = 0.40,
                 alpha_V: float = 0.45,
                 alpha_wdot: float = 0.25) -> None:
        self.Ts = float(config.Ts if Ts is None else Ts)
        self.alpha_pos = float(alpha_pos)
        self.alpha_chi = float(alpha_chi)
        self.alpha_mu = float(alpha_mu)
        self.alpha_p = float(alpha_p)
        self.alpha_V = float(alpha_V)
        self.alpha_wdot = float(alpha_wdot)
        self.reset()

    def reset(self) -> None:
        self._x_hat: np.ndarray | None = None
        self._w_prev: tuple[float, float] | None = None
        self._wdot: tuple[float, float] = (0.0, 0.0)

    def update(self, x_meas: np.ndarray,
               wind_est: tuple[float, float]) -> tuple[np.ndarray, tuple[float, float]]:
        """Fuse ``x_meas`` and ``wind_est``, returning ``(x_filtered, wind_dot_est)``."""
        xm = np.asarray(x_meas, dtype=float)
        wn, we = float(wind_est[0]), float(wind_est[1])

        if self._w_prev is None:
            self._w_prev = (wn, we)
            self._wdot = (0.0, 0.0)
        else:
            dt = max(1e-3, self.Ts)
            wdn_raw = float(np.clip((wn - self._w_prev[0]) / dt, -1.5, 1.5))
            wde_raw = float(np.clip((we - self._w_prev[1]) / dt, -1.5, 1.5))
            aw = self.alpha_wdot
            self._wdot = (
                (1.0 - aw) * self._wdot[0] + aw * wdn_raw,
                (1.0 - aw) * self._wdot[1] + aw * wde_raw,
            )
            self._w_prev = (wn, we)

        if self._x_hat is None or len(self._x_hat) != len(xm):
            self._x_hat = xm.copy()
            return self._x_hat.copy(), self._wdot

        # Kinematic one-step prediction (zero steady-state lag on curves)
        xh = self._x_hat
        V_eff = max(2.0, float(xh[5]))
        cos_g = math.cos(float(xh[8])) if len(xh) >= 9 else 1.0
        n_pred = xh[0] + (V_eff * cos_g * math.cos(xh[2]) + wn) * self.Ts
        e_pred = xh[1] + (V_eff * cos_g * math.sin(xh[2]) + we) * self.Ts
        chi_pred = wrap(xh[2] + (9.81 / V_eff) * math.tan(xh[3]) * self.Ts)
        mu_pred = xh[3] + xh[4] * self.Ts

        out = xm.copy()
        out[0] = n_pred + self.alpha_pos * (xm[0] - n_pred)
        out[1] = e_pred + self.alpha_pos * (xm[1] - e_pred)
        out[2] = wrap(chi_pred + self.alpha_chi * wrap(xm[2] - chi_pred))
        out[3] = mu_pred + self.alpha_mu * (xm[3] - mu_pred)
        out[4] = xh[4] + self.alpha_p * (xm[4] - xh[4])
        out[5] = max(1.0, xh[5] + self.alpha_V * (xm[5] - xh[5]))
        self._x_hat = out.copy()
        return out, self._wdot

"""Wind models and MIL-F-8785C Dryden atmospheric turbulence."""
from __future__ import annotations
import math
from typing import NamedTuple, Tuple
import numpy as np

from . import config

# Low-altitude (~50 m) Dryden turbulence RMS intensities [m/s]
# (Beard & McLain, Small Unmanned Aircraft, Table 4.1 / MIL-F-8785C).
DRYDEN_PRESETS: dict[str, tuple[float, float, float]] = {
    "none":     (0.0,  0.0,  0.0),
    "light":    (1.06, 1.06, 0.70),
    "moderate": (2.12, 2.12, 1.40),
    "severe":   (3.50, 3.50, 2.30),
}


class TurbulenceSample(NamedTuple):
    """One step of Dryden atmospheric turbulence (horizontal + vertical + roll)."""
    wn: float        # [m/s] North wind velocity gust
    we: float        # [m/s] East wind velocity gust
    p: float         # [rad/s] equivalent roll-rate gust p_turb
    wdn: float       # [m/s^2] d(wn_turb)/dt (couples into airspeed)
    wde: float       # [m/s^2] d(we_turb)/dt (couples into airspeed)
    wz: float = 0.0  # [m/s] vertical updraft(+)/downdraft(-) gust
    wdz: float = 0.0 # [m/s^2] d(wz_turb)/dt


class DrydenTurbulence:
    """Continuous-time Dryden turbulence model (MIL-F-8785C) discretised via
    exact variance-preserving Ornstein-Uhlenbeck transitions.

    Generates correlated horizontal wind gusts ``(wn, we)``, roll-rate gusts
    ``p`` (from the MIL-F-8785C ``H_p(s)`` filter), and gust time-derivatives
    ``(wdn, wde)`` for airspeed coupling ``V_dot -= w_dot . e_psi``.
    """

    def __init__(self, level: str = "none", altitude_m: float = 50.0,
                 wingspan_m: float = 1.4, seed: int = 42) -> None:
        self.altitude_m = max(5.0, float(altitude_m))
        self.wingspan_m = max(0.3, float(wingspan_m))
        self.seed = int(seed)
        self.set_level(level)
        self.reset()

    @classmethod
    def from_config(cls) -> "DrydenTurbulence":
        return cls(
            level=getattr(config, "turbulence_level", "none"),
            altitude_m=getattr(config, "turbulence_altitude_m", 50.0),
            wingspan_m=getattr(config, "turbulence_wingspan_m", 1.4),
            seed=getattr(config, "turbulence_seed", 42),
        )

    def set_level(self, level: str) -> None:
        lvl = str(level).lower()
        if lvl not in DRYDEN_PRESETS:
            raise ValueError(f"Unknown turbulence level {level!r}; expected one of {tuple(DRYDEN_PRESETS)}")
        self.level = lvl
        self.sigma_u, self.sigma_v, self.sigma_w = DRYDEN_PRESETS[lvl]
        self.enabled = (lvl != "none")

        # Low-altitude MIL-F-8785C spatial scale lengths [m]
        h_ft = self.altitude_m / 0.3048
        self.L_w = self.altitude_m
        self.L_u = self.altitude_m / ((0.177 + 0.000823 * h_ft) ** 1.2)
        self.L_v = self.L_u

        # Stationary roll-rate RMS sigma_p [rad/s] from MIL-F-8785C H_p(s):
        #   sigma_p^2 = 0.4 * sigma_w^2 * (pi / (4*b))^(4/3) * L_w^(-2/3)
        self.sigma_p = math.sqrt(
            0.4 * (self.sigma_w ** 2)
            * ((math.pi / (4.0 * self.wingspan_m)) ** (4.0 / 3.0))
            * (self.L_w ** (-2.0 / 3.0))
        ) if self.enabled else 0.0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._wn = 0.0
        self._we = 0.0
        self._p = 0.0
        self._wz = 0.0

    def step(self, dt: float, Va: float) -> TurbulenceSample:
        """Advance Dryden filters by ``dt`` [s] at airspeed ``Va`` [m/s]."""
        if not self.enabled or dt <= 0.0:
            self._wn = self._we = self._p = self._wz = 0.0
            return TurbulenceSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        Va_eff = max(2.0, float(Va))
        tau_u = self.L_u / Va_eff
        tau_v = self.L_v / Va_eff
        tau_w = self.L_w / Va_eff
        tau_p = (4.0 * self.wingspan_m) / (math.pi * Va_eff)

        au = math.exp(-dt / tau_u)
        av = math.exp(-dt / tau_v)
        aw = math.exp(-dt / tau_w)
        ap = math.exp(-dt / tau_p)

        z = self._rng.standard_normal(4)
        wn_new = au * self._wn + self.sigma_u * math.sqrt(max(0.0, 1.0 - au * au)) * float(z[0])
        we_new = av * self._we + self.sigma_v * math.sqrt(max(0.0, 1.0 - av * av)) * float(z[1])
        p_new = ap * self._p + self.sigma_p * math.sqrt(max(0.0, 1.0 - ap * ap)) * float(z[2])
        wz_new = aw * self._wz + self.sigma_w * math.sqrt(max(0.0, 1.0 - aw * aw)) * float(z[3])

        # Clamp gust acceleration rate for numerical smoothness in airspeed coupling
        wdn = float(np.clip((wn_new - self._wn) / dt, -15.0, 15.0))
        wde = float(np.clip((we_new - self._we) / dt, -15.0, 15.0))
        wdz = float(np.clip((wz_new - self._wz) / dt, -15.0, 15.0))

        self._wn, self._we, self._p, self._wz = wn_new, we_new, p_new, wz_new
        return TurbulenceSample(wn_new, we_new, p_new, wdn, wde, wz_new, wdz)


def wind_at(t: float, state: Tuple[float, float, float, float] | None = None) -> Tuple[float, float]:
    """Return mean (wn, we) at time ``t`` [s] according to global wind_* settings."""
    mode = config.wind_mode

    if mode == "constant":
        return config.wind_mean

    if mode == "rotating":
        vmag = math.hypot(*config.wind_mean)
        theta0 = math.atan2(config.wind_mean[1], config.wind_mean[0])
        theta = theta0 + math.radians(config.wind_rot_deg_s) * t
        return (vmag * math.cos(theta), vmag * math.sin(theta))

    if mode == "gust":
        base = np.array(config.wind_mean, float)
        vmag = np.linalg.norm(base) + config.gust_amp * math.sin(2 * math.pi * t / config.gust_T)
        theta = math.atan2(base[1], base[0])
        return (vmag * math.cos(theta), vmag * math.sin(theta))

    if mode == "randomwalk":
        theta0 = math.atan2(config.wind_mean[1], config.wind_mean[0])
        theta = theta0 + math.radians(config.rw_sigma_deg_s) * math.sin(0.7 * t)
        vmag = min(config.wind_max,
                   max(0.0, np.linalg.norm(config.wind_mean) + config.rw_sigma_mps_s * math.sin(1.3 * t + 0.4)))
        return (vmag * math.cos(theta), vmag * math.sin(theta))

    if mode == "custom":
        if state is None:
            n, e = 0.0, 0.0
        else:
            n, e = state[0], state[1]
        toC = np.array(config.circle_C) - np.array([n, e])
        ang = math.atan2(toC[1], toC[0])
        vmag = min(config.wind_max, 6.0 + 3.0 * math.sin(0.3 * t))
        return (vmag * math.cos(ang), vmag * math.sin(ang))

    return config.wind_mean


def wind_mode_str() -> str:
    """Human-readable label for the current wind and turbulence mode."""
    base = {
        "constant":   "konstan",
        "rotating":   f"rotating (ω={config.wind_rot_deg_s:.1f}°/s)",
        "gust":       f"gust (A={config.gust_amp:.1f} m/s, T={config.gust_T:.0f} s)",
        "randomwalk": "random-walk",
        "custom":     "custom",
    }.get(config.wind_mode, str(config.wind_mode))
    lvl = getattr(config, "turbulence_level", "none")
    if lvl and lvl != "none":
        return f"{base} + Dryden {lvl}"
    return base

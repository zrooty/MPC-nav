"""Total Energy Control System (TECS) for fixed-wing altitude & airspeed tracking.

Mirrors the ArduPilot FBWB/TECS architecture used on the hardware/SITL path:
- Throttle controls **specific total energy rate** (climb + airspeed acceleration).
- Pitch target ``theta_ref`` controls **specific energy balance** (altitude vs
  airspeed distribution) plus bank-to-pitch lift compensation.
"""
from __future__ import annotations
import math
from typing import Tuple
import numpy as np

from . import config
from .dynamics import trim_alpha

_G = 9.81


class TECSController:
    """Discrete-time TECS outer loop returning ``(thr_cmd, theta_ref)``."""

    def __init__(self, Ts: float | None = None,
                 tau_h: float | None = None,
                 tau_v: float | None = None,
                 spd_weight: float | None = None,
                 hdot_max: float | None = None,
                 vdot_max: float | None = None,
                 Kt_p: float | None = None,
                 Kt_i: float | None = None,
                 Kb_p: float | None = None,
                 Kb_i: float | None = None,
                 pitch_limit_deg: float | None = None) -> None:
        self.Ts = float(config.Ts if Ts is None else Ts)
        self.tau_h = max(0.2, float(getattr(config, "tecs_tau_h", 2.5) if tau_h is None else tau_h))
        self.tau_v = max(0.2, float(getattr(config, "tecs_tau_v", 2.5) if tau_v is None else tau_v))
        sw = getattr(config, "tecs_spd_weight", 1.0) if spd_weight is None else spd_weight
        self.spd_weight = float(np.clip(sw, 0.0, 2.0))
        self.hdot_max = max(0.5, float(getattr(config, "tecs_hdot_max", 3.5) if hdot_max is None else hdot_max))
        self.vdot_max = max(0.5, float(getattr(config, "tecs_vdot_max", 3.0) if vdot_max is None else vdot_max))
        self.Kt_p = float(getattr(config, "tecs_Kt_p", 1.0) if Kt_p is None else Kt_p)
        self.Kt_i = float(getattr(config, "tecs_Kt_i", 0.35) if Kt_i is None else Kt_i)
        self.Kb_p = float(getattr(config, "tecs_Kb_p", 0.50) if Kb_p is None else Kb_p)
        self.Kb_i = float(getattr(config, "tecs_Kb_i", 0.20) if Kb_i is None else Kb_i)
        plim = getattr(config, "pitch_limit_deg", 20.0) if pitch_limit_deg is None else pitch_limit_deg
        self.pitch_lim = math.radians(max(5.0, float(plim)))
        self.reset()

    def reset(self, V_init: float | None = None) -> None:
        v0 = float(config.Va_ref if V_init is None else V_init)
        self.integ_E: float = 0.0
        self.integ_B: float = 0.0
        self._V_f: float = v0
        self._V_f_prev: float = v0
        self._Vdot_f: float = 0.0

    def step(self, h_ref: float, Va_ref: float,
             h_meas: float, V_meas: float,
             gamma_meas: float, mu_meas: float) -> Tuple[float, float]:
        """Compute ``(thr_cmd [-], theta_ref [rad])`` for one outer step."""
        V_raw = max(5.0, float(V_meas))
        # Light LPF on pitot airspeed before differentiating so sensor noise
        # does not amplify into V_dot and cause throttle/elevator chatter.
        self._V_f = 0.75 * self._V_f + 0.25 * V_raw
        vdot_raw = (self._V_f - self._V_f_prev) / max(1e-3, self.Ts)
        self._Vdot_f = 0.75 * self._Vdot_f + 0.25 * vdot_raw
        self._V_f_prev = self._V_f

        V_eff = max(5.0, self._V_f)
        hdot_dem = float(np.clip((float(h_ref) - float(h_meas)) / self.tau_h,
                                 -self.hdot_max, self.hdot_max))
        vdot_dem = float(np.clip((float(Va_ref) - self._V_f) / self.tau_v,
                                 -self.vdot_max, self.vdot_max))
        gam_dem = float(np.clip(hdot_dem / V_eff, -0.25, 0.25))
        sin_gam = math.sin(float(gamma_meas))

        # --- Specific Total Energy rate -> Throttle ---
        E_dem = gam_dem + vdot_dem / _G
        E_act = sin_gam + self._Vdot_f / _G
        E_err = E_dem - E_act

        integ_E_new = self.integ_E + E_err * self.Ts
        thr_unsat = config.thr0 + self.Kt_p * E_err + self.Kt_i * integ_E_new
        thr_cmd = float(np.clip(thr_unsat, 0.0, 1.0))
        if not ((thr_cmd == 0.0 and E_err < 0.0) or (thr_cmd == 1.0 and E_err > 0.0)):
            self.integ_E = integ_E_new

        # --- Specific Energy Balance -> Pitch target ---
        w_h = 2.0 - self.spd_weight
        w_v = self.spd_weight
        B_dem = w_h * gam_dem - w_v * (vdot_dem / _G)
        B_act = w_h * sin_gam - w_v * (self._Vdot_f / _G)
        B_err = B_dem - B_act

        alpha0 = trim_alpha(Va_ref, mu=0.0)
        alpha_bank = trim_alpha(Va_ref, mu=mu_meas)
        integ_B_new = self.integ_B + B_err * self.Ts
        th_unsat = alpha_bank + gam_dem + self.Kb_p * B_err + self.Kb_i * integ_B_new
        theta_ref = float(np.clip(th_unsat, -self.pitch_lim, self.pitch_lim))
        saturated = abs(th_unsat) > self.pitch_lim + 1e-12
        if not (saturated and np.sign(B_err) == np.sign(th_unsat)):
            self.integ_B = integ_B_new

        # Keep reference around cruise trim even if bank feedforward is large
        _ = alpha0
        return thr_cmd, theta_ref

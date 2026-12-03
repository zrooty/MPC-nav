"""7- or 11-state fixed-wing plant dynamics with RK4 integrator and actuator realism.

State vectors:
- 7-state (2D level flight): ``[n, e, chi, mu, p, V, thr]``
- 11-state (3D + altitude/pitch): ``[n, e, chi, mu, p, V, thr, h, gamma, theta, q]``

Fixed-wing physical effects modelled:
- 3D coordinated-turn kinematics with wind triangle ``(wn, we, wz)``.
- Aerodynamic lift & drag polar ``CL(alpha) = CL0 + CL_alpha * alpha``,
  ``CD(alpha) = CD0 + CL(alpha)^2 / (pi * e * AR)`` (reduces at trim to
  ``D = k_d0*V^2 + k_di/(V^2*cos^2(mu))``).
- Airspeed-dependent propeller thrust falloff:
  ``T(thr, V) = k_t * thr * max(0, 1 - V / v_prop_max)``.
- Dynamic-pressure roll and pitch aerodynamic scaling with airspeed.
- Short-period pitch dynamics driven by elevator deflection ``delta_e``.
- First-order rate-limited aileron & elevator servo lag and outer-loop command
  transport delay via :class:`ActuatorModel`.
"""
from __future__ import annotations
from collections import deque
import math
from typing import Tuple
import numpy as np

from . import config

_G = 9.81
_MIN_COS_MU = 0.25   # ~75.5 deg guard to prevent singular 1/cos^2(mu)
_MIN_COS_GAM = 0.25  # flight-path cos(gamma) guard
_MIN_V_AERO = 3.0    # [m/s] airspeed floor for aerodynamic denominators


def compute_drag(V: float, mu: float = 0.0,
                 k_d0: float | None = None,
                 k_di: float | None = None) -> float:
    """2D trim-equivalent aerodynamic drag [N]: parasitic + bank-dependent induced drag."""
    kd0 = config.k_drag if k_d0 is None else float(k_d0)
    kdi = getattr(config, "k_drag_induced", 0.0) if k_di is None else float(k_di)
    V_eff = max(_MIN_V_AERO, float(V))
    d_par = kd0 * V_eff * V_eff
    if kdi <= 0.0:
        return d_par
    cos_mu = max(_MIN_COS_MU, math.cos(float(mu)))
    d_ind = kdi / (V_eff * V_eff * cos_mu * cos_mu)
    return d_par + d_ind


def trim_alpha(V: float | None = None, mu: float = 0.0) -> float:
    """Steady-level trim angle of attack ``alpha_trim(V, mu)`` [rad]."""
    v = max(_MIN_V_AERO, float(config.Va_ref if V is None else V))
    rho = float(getattr(config, "rho_air", 1.225))
    S = float(getattr(config, "wing_area", 0.25))
    cl0 = float(getattr(config, "CL0", 0.08))
    cla = max(0.1, float(getattr(config, "CL_alpha", 4.5)))
    a_stall = math.radians(float(getattr(config, "alpha_stall_deg", 14.0)))
    W = config.m_aircraft * _G
    cos_mu = max(_MIN_COS_MU, math.cos(float(mu)))
    qS = 0.5 * rho * v * v * S
    cl_req = W / (max(1e-6, qS) * cos_mu)
    alpha = (cl_req - cl0) / cla
    return float(np.clip(alpha, -a_stall, a_stall))


def compute_lift_drag(V: float, alpha: float,
                      k_d0: float | None = None) -> Tuple[float, float]:
    """3D aerodynamic lift ``L`` [N] and drag ``D`` [N] from ``(V, alpha)``."""
    v = max(_MIN_V_AERO, float(V))
    rho = float(getattr(config, "rho_air", 1.225))
    S = float(getattr(config, "wing_area", 0.25))
    b = float(getattr(config, "turbulence_wingspan_m", 1.4))
    e_osw = float(getattr(config, "oswald_e", 0.80))
    cl0 = float(getattr(config, "CL0", 0.08))
    cla = float(getattr(config, "CL_alpha", 4.5))
    a_stall = math.radians(float(getattr(config, "alpha_stall_deg", 14.0)))
    kd0 = config.k_drag if k_d0 is None else float(k_d0)

    qS = 0.5 * rho * v * v * S
    al_eff = max(-a_stall, min(a_stall, float(alpha)))
    CL = cl0 + cla * al_eff
    L = qS * CL

    ar = (b * b) / max(1e-4, S)
    k_ind_cl = 1.0 / (math.pi * max(0.1, e_osw) * max(1.0, ar))
    d_par = kd0 * v * v
    d_ind = qS * k_ind_cl * CL * CL if getattr(config, "k_drag_induced", 0.0) > 0.0 else 0.0
    return float(L), float(d_par + d_ind)


def compute_thrust(thr: float, V: float,
                   k_t: float | None = None,
                   v_prop_max: float | None = None) -> float:
    """Propeller thrust [N] with linear airspeed falloff toward pitch speed."""
    kt = config.k_thrust if k_t is None else float(k_t)
    vp = getattr(config, "v_prop_max", 0.0) if v_prop_max is None else float(v_prop_max)
    thr_clamped = max(0.0, float(thr))
    if vp <= 0.0:
        return kt * thr_clamped
    factor = max(0.0, 1.0 - max(0.0, float(V)) / vp)
    return kt * thr_clamped * factor


def trim_throttle(V: float | None = None, mu: float = 0.0) -> float:
    """Steady-level trim throttle at airspeed ``V`` and bank ``mu``."""
    v = config.Va_ref if V is None else float(V)
    drag = compute_drag(v, mu)
    t_max = compute_thrust(1.0, v)
    if t_max <= 1e-9:
        return 1.0
    return float(np.clip(drag / t_max, 0.0, 1.0))


def stall_speed(mu: float = 0.0, v_stall_level: float | None = None) -> float:
    """Bank-adjusted stall airspeed ``V_stall(mu) = V_s0 / sqrt(cos(mu))`` [m/s]."""
    vs0 = getattr(config, "v_stall_level", 8.0) if v_stall_level is None else float(v_stall_level)
    cos_mu = max(_MIN_COS_MU, math.cos(float(mu)))
    return float(vs0 / math.sqrt(cos_mu))


class ActuatorModel:
    """Per-plant command transport delay + first-order rate-limited aileron & elevator servos.

    Designed to run at the inner-loop sub-step period ``dt_sub = Ts / nsub``.
    """

    def __init__(self, dt_sub: float,
                 tau_ail: float | None = None,
                 aileron_slew_deg_s: float | None = None,
                 aileron_limit_deg: float | None = None,
                 tau_elev: float | None = None,
                 elevator_slew_deg_s: float | None = None,
                 elevator_limit_deg: float | None = None,
                 cmd_delay_s: float | None = None,
                 init_mu_ref: float = 0.0,
                 init_thr_cmd: float | None = None,
                 init_theta_ref: float | None = None) -> None:
        self.dt_sub = max(1e-4, float(dt_sub))
        self.tau_ail = float(getattr(config, "tau_ail", 0.0) if tau_ail is None else tau_ail)
        slew_dps = getattr(config, "aileron_slew_deg_s", 0.0) if aileron_slew_deg_s is None else aileron_slew_deg_s
        self.ail_slew_rad_s = math.radians(max(0.0, float(slew_dps)))
        lim_deg = getattr(config, "aileron_limit_deg", 25.0) if aileron_limit_deg is None else aileron_limit_deg
        self.ail_lim = math.radians(max(0.0, float(lim_deg)))

        self.tau_elev = float(getattr(config, "tau_elev", 0.0) if tau_elev is None else tau_elev)
        eslew_dps = getattr(config, "elevator_slew_deg_s", 0.0) if elevator_slew_deg_s is None else elevator_slew_deg_s
        self.elev_slew_rad_s = math.radians(max(0.0, float(eslew_dps)))
        elim_deg = getattr(config, "elevator_limit_deg", 25.0) if elevator_limit_deg is None else elevator_limit_deg
        self.elev_lim = math.radians(max(0.0, float(elim_deg)))

        delay_s = float(getattr(config, "cmd_delay_s", 0.0) if cmd_delay_s is None else cmd_delay_s)
        self.delay_steps = max(0, int(round(max(0.0, delay_s) / self.dt_sub)))

        thr0 = config.thr0 if init_thr_cmd is None else float(init_thr_cmd)
        th0 = trim_alpha(config.Va_ref, init_mu_ref) if init_theta_ref is None else float(init_theta_ref)
        self._init_mu_ref = float(init_mu_ref)
        self._init_thr_cmd = float(thr0)
        self._init_theta_ref = float(th0)
        self.reset()

    @classmethod
    def from_config(cls, init_mu_ref: float | None = None,
                    init_thr_cmd: float | None = None,
                    init_theta_ref: float | None = None) -> "ActuatorModel":
        nsub = max(1, int(config.inner_loop_substeps))
        dt_sub = config.Ts / nsub
        mu0 = config.start_bank if init_mu_ref is None else float(init_mu_ref)
        return cls(dt_sub=dt_sub, init_mu_ref=mu0,
                   init_thr_cmd=init_thr_cmd, init_theta_ref=init_theta_ref)

    def reset(self, init_mu_ref: float | None = None,
              init_thr_cmd: float | None = None,
              init_theta_ref: float | None = None) -> None:
        if init_mu_ref is not None:
            self._init_mu_ref = float(init_mu_ref)
        if init_thr_cmd is not None:
            self._init_thr_cmd = float(init_thr_cmd)
        if init_theta_ref is not None:
            self._init_theta_ref = float(init_theta_ref)
        self.delta_a: float = 0.0
        self.delta_e: float = 0.0
        self._cmd_queue: deque[tuple[float, float, float]] = deque(
            [(self._init_mu_ref, self._init_thr_cmd, self._init_theta_ref)] * self.delay_steps
        )

    def delay_commands(self, mu_ref: float, thr_cmd: float) -> Tuple[float, float]:
        """2D helper: push ``(mu_ref, thr_cmd)`` and pop delayed pair."""
        mu_d, thr_d, _ = self.delay_commands_3d(mu_ref, thr_cmd, self._init_theta_ref)
        return mu_d, thr_d

    def delay_commands_3d(self, mu_ref: float, thr_cmd: float,
                          theta_ref: float) -> Tuple[float, float, float]:
        """Push ``(mu_ref, thr_cmd, theta_ref)`` into transport delay FIFO and pop delayed triple."""
        if self.delay_steps <= 0:
            return float(mu_ref), float(thr_cmd), float(theta_ref)
        self._cmd_queue.append((float(mu_ref), float(thr_cmd), float(theta_ref)))
        return self._cmd_queue.popleft()

    @staticmethod
    def _advance_servo(cur: float, cmd: float, h: float,
                       tau: float, slew_rad_s: float, lim: float) -> float:
        cmd_c = float(np.clip(cmd, -lim, lim))
        if tau > 0.0:
            alpha = 1.0 - math.exp(-h / tau)
            target = cur + alpha * (cmd_c - cur)
        else:
            target = cmd_c
        if slew_rad_s > 0.0:
            max_step = slew_rad_s * h
            target = float(np.clip(target, cur - max_step, cur + max_step))
        return float(np.clip(target, -lim, lim))

    def step_aileron(self, aileron_cmd: float, dt: float | None = None) -> float:
        """Advance the aileron servo one sub-step toward ``aileron_cmd`` [rad]."""
        h = self.dt_sub if dt is None else max(1e-6, float(dt))
        self.delta_a = self._advance_servo(
            self.delta_a, aileron_cmd, h, self.tau_ail, self.ail_slew_rad_s, self.ail_lim
        )
        return self.delta_a

    def step_elevator(self, elevator_cmd: float, dt: float | None = None) -> float:
        """Advance the elevator servo one sub-step toward ``elevator_cmd`` [rad]."""
        h = self.dt_sub if dt is None else max(1e-6, float(dt))
        self.delta_e = self._advance_servo(
            self.delta_e, elevator_cmd, h, self.tau_elev, self.elev_slew_rad_s, self.elev_lim
        )
        return self.delta_e


def rk4_step_long(x: np.ndarray, aileron_cmd: float, thr_cmd: float, Ts: float,
                  wind: Tuple[float, float],
                  m: float, k_d: float, k_t: float, tau_thr: float,
                  p_turb: float = 0.0,
                  wind_dot: Tuple[float, float] = (0.0, 0.0),
                  k_d_induced: float | None = None,
                  v_prop_max: float | None = None,
                  use_q_roll: bool | None = None,
                  Va_nom: float | None = None,
                  elevator_cmd: float | None = None,
                  wz: float = 0.0,
                  wdz: float = 0.0) -> np.ndarray:
    """One RK4 step of the 7-state (2D) or 11-state (3D) fixed-wing plant.

    When ``len(x) >= 11`` and ``elevator_cmd is not None``, integrates the full
    3D longitudinal + lateral dynamics ``[n, e, chi, mu, p, V, thr, h, gamma, theta, q]``.
    Otherwise preserves 2D level-flight dynamics for backward compatibility.
    """
    wn, we = wind
    wdn, wde = wind_dot
    kdi = getattr(config, "k_drag_induced", 0.0) if k_d_induced is None else float(k_d_induced)
    vp = getattr(config, "v_prop_max", 0.0) if v_prop_max is None else float(v_prop_max)
    q_roll = getattr(config, "use_dynamic_pressure_roll", True) if use_q_roll is None else bool(use_q_roll)
    va_ref = max(1.0, float(config.Va_ref if Va_nom is None else Va_nom))
    is_3d = (len(x) >= 11 and elevator_cmd is not None)
    alpha0 = trim_alpha(va_ref, mu=0.0) if is_3d else 0.0
    a_q_nom = float(getattr(config, "a_q", -3.5))
    a_al_nom = float(getattr(config, "a_alpha", -12.0))
    b_q_nom = float(getattr(config, "b_q", 18.0))
    W = m * _G

    def f(z: np.ndarray) -> np.ndarray:
        n, e, chi, mu, p, V, thr = z[:7]
        V_eff = max(1.0, float(V))

        if q_roll:
            v_ratio = V_eff / va_ref
            v_ratio2 = v_ratio * v_ratio
            a_p_eff = config.a_p * v_ratio
            b_p_eff = config.b_p * v_ratio2
        else:
            v_ratio = 1.0
            v_ratio2 = 1.0
            a_p_eff = config.a_p
            b_p_eff = config.b_p

        thrust = compute_thrust(thr, V_eff, k_t=k_t, v_prop_max=vp)

        if is_3d:
            h, gam, th, q = z[7], z[8], z[9], z[10]
            cos_g = max(_MIN_COS_GAM, math.cos(float(gam)))
            sin_g = math.sin(float(gam))
            alpha = float(th) - float(gam)
            lift, drag = compute_lift_drag(V_eff, alpha, k_d0=k_d)
            gust_ax = wdn * cos_g * math.cos(chi) + wde * cos_g * math.sin(chi) + wdz * sin_g
            return np.array([
                V * cos_g * math.cos(chi) + wn,
                V * cos_g * math.sin(chi) + we,
                (lift * math.sin(mu)) / (m * V_eff * cos_g),
                p,
                a_p_eff * (p - p_turb) + b_p_eff * aileron_cmd,
                (thrust - drag - W * sin_g) / m - gust_ax,
                (thr_cmd - thr) / tau_thr,
                V * sin_g + wz,
                (lift * math.cos(mu) - W * math.cos(float(gam))) / (m * V_eff),
                q,
                (a_q_nom * v_ratio) * q
                + (a_al_nom * v_ratio2) * (alpha - alpha0)
                + (b_q_nom * v_ratio2) * float(elevator_cmd),
            ], dtype=float)

        drag = compute_drag(V_eff, mu, k_d0=k_d, k_di=kdi)
        dz7 = np.array([
            V * math.cos(chi) + wn,
            V * math.sin(chi) + we,
            (_G / V_eff) * math.tan(mu),
            p,
            a_p_eff * (p - p_turb) + b_p_eff * aileron_cmd,
            (thrust - drag) / m - (wdn * math.cos(chi) + wde * math.sin(chi)),
            (thr_cmd - thr) / tau_thr,
        ], dtype=float)
        if len(z) > 7:
            return np.concatenate([dz7, np.zeros(len(z) - 7, dtype=float)])
        return dz7

    k1 = f(x)
    k2 = f(x + 0.5 * Ts * k1)
    k3 = f(x + 0.5 * Ts * k2)
    k4 = f(x + Ts * k3)
    return x + (Ts / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

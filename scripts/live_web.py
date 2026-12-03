#!/usr/bin/env python3
"""Interactive browser-based live simulator for MPC-nav (zero extra dependencies).

Runs the real ``mpc_nav`` closed-loop dynamics and controllers (LTV-MPC, L1, PID, PI,
and LateralLQR) in real time and serves a live HTML5 Canvas dashboard on localhost.

Usage:
    python scripts/live_web.py
    python scripts/live_web.py --port 8765 --no-browser
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import pathlib
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple

import numpy as np

# Allow running directly as `python scripts/live_web.py` without editable install
_REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mpc_nav import config
from mpc_nav.dynamics import ActuatorModel, rk4_step_long, stall_speed
from mpc_nav.geometry import CirclePath, make_start_state
from mpc_nav.l1_loiter import L1Loiter
from mpc_nav.lateral_lqr import LateralLQR
from mpc_nav.ltv_mpc import LTVMPC_OSQP, MPCWeights
from mpc_nav.pi_loiter import PILoiter
from mpc_nav.pid_loiter import PIDLoiter
from mpc_nav.rl_tuner import RLWeightTuner
from mpc_nav.sensors import SENSOR_NOISE_PRESETS, SensorNoise, StateFilter
from mpc_nav.tecs import TECSController
from mpc_nav.wind import DRYDEN_PRESETS, DrydenTurbulence, TurbulenceSample

_UI_HTML_PATH = pathlib.Path(__file__).resolve().with_name("live_web_ui.html")


class LiveSimEngine:
    """Thread-safe real-time stepping wrapper around the mpc_nav controllers & plant."""

    def __init__(self, max_trail: int = 180, max_chart: int = 300) -> None:
        self.lock = threading.Lock()
        self.max_trail = int(max_trail)
        self.max_chart = int(max_chart)
        self.Ts = float(config.Ts)

        # Live interactive parameters (initialised from mpc_nav.config)
        self.running: bool = True
        self.speed: float = 1.0
        self.wind_mode: str = config.wind_mode if config.wind_mode in ("constant", "gust", "rotating") else "constant"
        wn0, we0 = config.wind_mean
        self.wind_speed: float = float(math.hypot(wn0, we0))
        self.wind_dir_deg: float = float(math.degrees(math.atan2(we0, wn0)) % 360.0)
        self.gust_pulse_until: float = -1.0
        self.gust_pulse_amp: float = 6.0
        self.turbulence_level: str = str(getattr(config, "turbulence_level", "none"))
        self.turb = DrydenTurbulence(
            level=self.turbulence_level,
            altitude_m=getattr(config, "turbulence_altitude_m", 50.0),
            wingspan_m=getattr(config, "turbulence_wingspan_m", 1.4),
            seed=getattr(config, "turbulence_seed", 42),
        )
        self._last_turb = TurbulenceSample(0.0, 0.0, 0.0, 0.0, 0.0)
        self._wind_est: Tuple[float, float] = (float(wn0), float(we0))
        self.sensor_noise_level: str = str(getattr(config, "sensor_noise_level", "none"))
        self.sensors = SensorNoise(
            level=self.sensor_noise_level,
            gps_corr_tau=getattr(config, "gps_corr_tau", 1.0),
            seed=getattr(config, "sensor_noise_seed", 101),
        )

        self.circle_C: Tuple[float, float] = (float(config.circle_C[0]), float(config.circle_C[1]))
        self.circle_R: float = float(config.circle_R)
        self.cw: bool = bool(config.cw)
        self.alt_ref: float = float(getattr(config, "alt_ref", 50.0))
        self.bank_limit_deg: float = float(config.bank_limit_deg)
        self.slew_limit_deg_s: float = float(config.slew_limit_deg_s)

        self.w_et: float = float(config.w_et)
        self.w_echi: float = float(config.w_echi)
        self.w_mu: float = float(config.w_mu)
        self.w_du: float = float(config.w_du)
        self.use_rl_tuner: bool = bool(getattr(config, "use_rl_mpc_tuner", True))
        self.rl_tuner: RLWeightTuner | None = RLWeightTuner.from_config() or RLWeightTuner()

        self.enabled: Dict[str, bool] = {
            "mpc": True,
            "l1": True,
            "pid": True,
            "pi": False,
        }

        self.lqr = LateralLQR()
        self._init_episode()

    def _init_episode(self) -> None:
        """Reset states, controllers, trails, and rolling statistics."""
        self.t = 0.0
        self.step_count = 0
        self.path = CirclePath(self.circle_C, self.circle_R, cw=self.cw)
        d = self.path.dir_sign

        self.l1 = L1Loiter(config.L1_period, config.L1_damping, self.bank_limit_deg, d)
        self.pi = PILoiter(config.PI_Kp, config.PI_Ki, self.bank_limit_deg, d,
                           self.Ts, use_centripetal_ff=config.PI_centripetal_ff)
        self.pid = PIDLoiter(config.PID_Kp, config.PID_Ki, config.PID_KD if hasattr(config, "PID_KD") else config.PID_Kd,
                             self.bank_limit_deg, d, self.Ts,
                             use_centripetal_ff=config.PID_centripetal_ff)
        weights = MPCWeights(
            self.w_et, self.w_echi, self.w_mu, config.w_u, config.w_et_T, config.w_echi_T
        )
        extra_roll_delay = float(getattr(config, "tau_ail", 0.0)) + float(getattr(config, "cmd_delay_s", 0.0))
        self.mpc = LTVMPC_OSQP(
            Ts=self.Ts, N=config.N_horizon, Va_init=config.Va_ref, tau_mu=config.tau_mu,
            bank_limit_deg=self.bank_limit_deg, slew_limit_deg_s=self.slew_limit_deg_s,
            weights=weights, path=self.path, w_du=self.w_du, w_mu_Term=config.w_mu_Term,
            use_groundspeed_mu_ss=True, Va_nominal=config.Va_nominal,
            use_w_du_scaling=config.use_w_du_scaling,
            lateral_lqr=self.lqr, a_p_roll=config.a_p, b_p_roll=config.b_p,
            extra_roll_delay_s=extra_roll_delay,
        )
        self.mpc_filter = StateFilter(Ts=self.Ts)
        self.filters: Dict[str, StateFilter] = {
            k: StateFilter(Ts=self.Ts) for k in ("mpc", "l1", "pid", "pi")
        }
        if self.rl_tuner is not None:
            self.rl_tuner.reset()

        x0 = make_start_state(
            config.start_pos, config.start_heading_type,
            config.start_bank, config.Va_ref, config.thr0,
        )
        self.states: Dict[str, np.ndarray] = {k: x0.copy() for k in ("mpc", "l1", "pid", "pi")}
        self.actuators: Dict[str, ActuatorModel] = {
            k: ActuatorModel.from_config() for k in ("mpc", "l1", "pid", "pi")
        }
        self.tecs: Dict[str, TECSController] = {
            k: TECSController(Ts=self.Ts) for k in ("mpc", "l1", "pid", "pi")
        }
        self.u_cmd: Dict[str, float] = {k: float(config.start_bank) for k in ("mpc", "l1", "pid", "pi")}
        self.u_prev_mpc: float = float(config.start_bank)
        self.u_prev2_mpc: float = float(config.start_bank)

        self.trails: Dict[str, deque] = {
            k: deque([(float(x0[0]), float(x0[1]))], maxlen=self.max_trail)
            for k in ("mpc", "l1", "pid", "pi")
        }
        self.t_hist: deque = deque(maxlen=self.max_chart)
        self.et_hist: Dict[str, deque] = {k: deque(maxlen=self.max_chart) for k in ("mpc", "l1", "pid", "pi")}
        self.h_hist: Dict[str, deque] = {k: deque(maxlen=self.max_chart) for k in ("mpc", "l1", "pid", "pi")}
        self.mu_hist: Dict[str, deque] = {k: deque(maxlen=self.max_chart) for k in ("mpc", "l1", "pid", "pi")}

        # Running RMS accumulators
        self._et_sq_sum: Dict[str, float] = {k: 0.0 for k in ("mpc", "l1", "pid", "pi")}
        self._et_cnt: Dict[str, int] = {k: 0 for k in ("mpc", "l1", "pid", "pi")}

        self.mpc_pred: list[list[float]] = []
        self.qp_status: str = "ready"
        self.qp_iter: int = 0
        self.qp_solve_ms: float = 0.0
        self.gust_pulse_until = -1.0
        self.turb.set_level(self.turbulence_level)
        self.turb.reset()
        self._last_turb = TurbulenceSample(0.0, 0.0, 0.0, 0.0, 0.0)
        self.sensors.set_level(self.sensor_noise_level)
        self.sensors.reset()
        self._wind_est = self._current_wind()

    # ----- Physics helpers ------------------------------------------------
    def _current_wind(self) -> Tuple[float, float]:
        theta0 = math.radians(self.wind_dir_deg)
        mag = self.wind_speed

        if self.wind_mode == "rotating":
            theta = theta0 + math.radians(config.wind_rot_deg_s) * self.t
        else:
            theta = theta0

        if self.wind_mode == "gust":
            mag = max(0.0, mag + config.gust_amp * math.sin(2.0 * math.pi * self.t / config.gust_T))

        if self.t < self.gust_pulse_until:
            mag += self.gust_pulse_amp

        return (mag * math.cos(theta), mag * math.sin(theta))

    def _throttle_step(self, V_actual: float, integ: float) -> Tuple[float, float]:
        err = config.Va_ref - V_actual
        integ_new = integ + err * self.Ts
        thr_cmd = float(np.clip(
            config.thr0 + config.Kp_thr * err + config.Ki_thr * integ_new,
            0.0, 1.0,
        ))
        if (thr_cmd == 0.0 and err < 0.0) or (thr_cmd == 1.0 and err > 0.0):
            integ_new -= err * self.Ts
        return thr_cmd, integ_new

    def _step_plant(self, x: np.ndarray, mu_ref: float, thr_cmd: float,
                    wk: Tuple[float, float], p_turb: float = 0.0,
                    wind_dot: Tuple[float, float] = (0.0, 0.0),
                    actuator: ActuatorModel | None = None,
                    imu_noise: Tuple[float, ...] = (0.0, 0.0),
                    theta_ref: float | None = None,
                    wz: float = 0.0,
                    wdz: float = 0.0) -> np.ndarray:
        nsub = max(1, int(config.inner_loop_substeps))
        dt = self.Ts / nsub
        dmu = float(imu_noise[0]) if len(imu_noise) > 0 else 0.0
        dp = float(imu_noise[1]) if len(imu_noise) > 1 else 0.0
        dgam = float(imu_noise[2]) if len(imu_noise) > 2 else 0.0
        dth = float(imu_noise[3]) if len(imu_noise) > 3 else 0.0
        dq = float(imu_noise[4]) if len(imu_noise) > 4 else 0.0
        use_3d = (theta_ref is not None and len(x) >= 11)
        for _ in range(nsub):
            if use_3d:
                if actuator is not None:
                    mu_eff, thr_eff, th_eff = actuator.delay_commands_3d(mu_ref, thr_cmd, theta_ref)
                else:
                    mu_eff, thr_eff, th_eff = mu_ref, thr_cmd, theta_ref
                ail_cmd = self.lqr.step(mu_eff, x[3] + dmu, x[4] + dp)
                elev_cmd = self.lqr.step_pitch(th_eff, x[9] + dth, x[10] + dq, gamma=x[8] + dgam)
                ail_actual = actuator.step_aileron(ail_cmd, dt) if actuator is not None else ail_cmd
                elev_actual = actuator.step_elevator(elev_cmd, dt) if actuator is not None else elev_cmd
                x = rk4_step_long(
                    x, ail_actual, thr_eff, dt, wk,
                    config.m_aircraft, config.k_drag, config.k_thrust, config.tau_thr,
                    p_turb=p_turb, wind_dot=wind_dot,
                    elevator_cmd=elev_actual, wz=wz, wdz=wdz,
                )
            else:
                if actuator is not None:
                    mu_eff, thr_eff = actuator.delay_commands(mu_ref, thr_cmd)
                else:
                    mu_eff, thr_eff = mu_ref, thr_cmd
                ail_cmd = self.lqr.step(mu_eff, x[3] + dmu, x[4] + dp)
                ail_actual = actuator.step_aileron(ail_cmd, dt) if actuator is not None else ail_cmd
                x = rk4_step_long(
                    x, ail_actual, thr_eff, dt, wk,
                    config.m_aircraft, config.k_drag, config.k_thrust, config.tau_thr,
                    p_turb=p_turb, wind_dot=wind_dot,
                )
        return x

    def _cross_track(self, x: np.ndarray) -> float:
        return float(math.hypot(x[0] - self.path.C[0], x[1] - self.path.C[1]) - self.path.R)

    def _predict_mpc_arc(self, x_cur: np.ndarray, wk: Tuple[float, float]) -> list[list[float]]:
        if self.mpc._u_opt_seq is None:
            return []
        xk = x_cur[:self.mpc.nx].copy()
        pts = [[round(float(xk[0]), 2), round(float(xk[1]), 2)]]
        for k, uk in enumerate(self.mpc._u_opt_seq):
            xk = self.mpc._rk4(xk, float(uk), wk)
            if (k + 1) % 2 == 0 or k == len(self.mpc._u_opt_seq) - 1:
                pts.append([round(float(xk[0]), 2), round(float(xk[1]), 2)])
        return pts

    # ----- Step & control updates -----------------------------------------
    def step_once(self) -> None:
        with self.lock:
            wm = self._current_wind()
            ts = self.turb.step(self.Ts, config.Va_ref)
            self._last_turb = ts
            wk_plant = (wm[0] + ts.wn, wm[1] + ts.we)
            wdot = (ts.wdn, ts.wde)
            ns = self.sensors.step(self.Ts)
            imu_n = (ns.dmu, ns.dp, ns.dgamma, ns.dtheta, ns.dq)

            if self.turb.enabled:
                tau_est = max(self.Ts, float(getattr(config, "wind_est_tau", 1.5)))
                alpha_w = 1.0 - math.exp(-self.Ts / tau_est)
                self._wind_est = (
                    (1.0 - alpha_w) * self._wind_est[0] + alpha_w * wk_plant[0],
                    (1.0 - alpha_w) * self._wind_est[1] + alpha_w * wk_plant[1],
                )
                wk_ctrl = self._wind_est
            else:
                self._wind_est = wk_plant
                wk_ctrl = wk_plant

            for name in ("mpc", "l1", "pid", "pi"):
                if not self.enabled[name]:
                    continue
                x = self.states[name]
                xm = self.sensors.corrupt(x, ns)
                if getattr(config, "use_mpc_state_filter", True) and name != "pi":
                    xf, wdot_est = self.filters[name].update(xm, wk_ctrl)
                else:
                    xf, wdot_est = xm, (0.0, 0.0)
                thr_cmd, th_ref = self.tecs[name].step(
                    self.alt_ref, config.Va_ref, xm[7], xm[5], xm[8], xm[3]
                )

                if name == "mpc":
                    t0 = time.perf_counter()
                    if self.use_rl_tuner and self.rl_tuner is not None:
                        w_et_r, w_echi_r, w_mu_r, w_du_r = self.rl_tuner.compute_weights(
                            xf, self.path, wk_ctrl, wdot_est,
                            self.u_prev_mpc, self.u_prev2_mpc, self.Ts, self.mpc.mu_max,
                        )
                        self.w_et, self.w_echi, self.w_mu, self.w_du = w_et_r, w_echi_r, w_mu_r, w_du_r
                        self.mpc.set_weights(w_et_r, w_echi_r, w_mu_r, w_du_r)
                    u, qpinfo = self.mpc.step(
                        xf[:self.mpc.nx], wk_ctrl, self.u_prev_mpc,
                        V_meas=xf[5], wind_dot=wdot_est,
                    )
                    self.qp_solve_ms = (time.perf_counter() - t0) * 1e3
                    self.qp_status = str(qpinfo.get("status", ""))
                    it = qpinfo.get("iter", 0)
                    self.qp_iter = int(it) if (it == it) else 0
                    self.u_prev2_mpc = self.u_prev_mpc
                    self.u_prev_mpc = u
                    self.mpc_pred = self._predict_mpc_arc(xf, wk_ctrl)
                elif name == "l1":
                    u = self.l1.command(xf, self.path, config.Va_ref, wk_ctrl)
                elif name == "pid":
                    u = self.pid.command(xf, self.path, config.Va_ref, wk_ctrl)
                else:
                    u = self.pi.command(xm, self.path, config.Va_ref, wk_ctrl)

                self.u_cmd[name] = float(u)
                x_next = self._step_plant(
                    x, float(u), thr_cmd, wk_plant,
                    p_turb=ts.p, wind_dot=wdot,
                    actuator=self.actuators[name], imu_noise=imu_n,
                    theta_ref=th_ref, wz=ts.wz, wdz=ts.wdz,
                )
                self.states[name] = x_next

                et = self._cross_track(x_next)
                self.trails[name].append((float(x_next[0]), float(x_next[1])))
                self.et_hist[name].append(round(et, 3))
                self.h_hist[name].append(round(float(x_next[7]), 2))
                self.mu_hist[name].append(round(math.degrees(x_next[3]), 2))
                self._et_sq_sum[name] += et * et
                self._et_cnt[name] += 1

            self.t = round(self.t + self.Ts, 4)
            self.step_count += 1
            self.t_hist.append(round(self.t, 2))
            # Keep disabled series aligned with t_hist
            for name in ("mpc", "l1", "pid", "pi"):
                if not self.enabled[name]:
                    self.et_hist[name].append(None)
                    self.h_hist[name].append(None)
                    self.mu_hist[name].append(None)

    def apply_control(self, payload: Dict[str, Any]) -> None:
        with self.lock:
            action = payload.get("action")
            if action == "play":
                self.running = True
            elif action == "pause":
                self.running = False
            elif action == "toggle":
                self.running = not self.running
            elif action == "reset":
                self._init_episode()
                return
            elif action == "gust":
                self.gust_pulse_until = self.t + 3.0
            elif action == "recenter":
                self.circle_C = (0.0, 0.0)
                self.path.C = self.circle_C

            if "speed" in payload:
                self.speed = float(np.clip(float(payload["speed"]), 0.25, 6.0))
            if "wind_speed" in payload:
                self.wind_speed = float(np.clip(float(payload["wind_speed"]), 0.0, 14.0))
            if "wind_dir_deg" in payload:
                self.wind_dir_deg = float(payload["wind_dir_deg"]) % 360.0
            if "wind_mode" in payload and payload["wind_mode"] in ("constant", "gust", "rotating"):
                self.wind_mode = str(payload["wind_mode"])
            if "turbulence_level" in payload and str(payload["turbulence_level"]).lower() in DRYDEN_PRESETS:
                self.turbulence_level = str(payload["turbulence_level"]).lower()
                self.turb.set_level(self.turbulence_level)
                if self.turbulence_level == "none":
                    self.turb.reset()
                    self._last_turb = TurbulenceSample(0.0, 0.0, 0.0, 0.0, 0.0)
            if "sensor_noise_level" in payload and str(payload["sensor_noise_level"]).lower() in SENSOR_NOISE_PRESETS:
                self.sensor_noise_level = str(payload["sensor_noise_level"]).lower()
                self.sensors.set_level(self.sensor_noise_level)
                if self.sensor_noise_level == "none":
                    self.sensors.reset()
            if "circle_R" in payload:
                self.circle_R = float(np.clip(float(payload["circle_R"]), 40.0, 220.0))
                self.path.R = self.circle_R
            if "alt_ref" in payload:
                self.alt_ref = float(np.clip(float(payload["alt_ref"]), 20.0, 150.0))
            if "bank_limit_deg" in payload:
                self.bank_limit_deg = float(np.clip(float(payload["bank_limit_deg"]), 20.0, 60.0))
                lim_rad = math.radians(self.bank_limit_deg)
                self.mpc.mu_max = lim_rad
                self.l1.bank_lim = lim_rad
                self.pid.bank_lim = lim_rad
                self.pi.bank_lim = lim_rad
            if "slew_limit_deg_s" in payload:
                self.slew_limit_deg_s = float(np.clip(float(payload["slew_limit_deg_s"]), 10.0, 80.0))
                self.mpc.du_max = math.radians(self.slew_limit_deg_s) * self.Ts
            if "circle_C" in payload:
                cn, ce = payload["circle_C"]
                self.circle_C = (float(cn), float(ce))
                self.path.C = self.circle_C
            if "cw" in payload:
                new_cw = bool(payload["cw"])
                if new_cw != self.cw:
                    self.cw = new_cw
                    self.path.cw = new_cw
                    d = self.path.dir_sign
                    self.l1.dir = d
                    self.pid.dir = d; self.pid.sign_dir = float(d)
                    self.pi.dir = d; self.pi.sign_dir = float(d)
                    # Clear MPC warm-start & reversal latch so it immediately re-plans
                    self.mpc._u_opt_seq = None
                    self.mpc._z_prev = None
                    self.mpc._y_prev = None
                    self.mpc._reversing = False
            if "use_rl_tuner" in payload:
                self.use_rl_tuner = bool(payload["use_rl_tuner"])
                if self.use_rl_tuner and self.rl_tuner is not None:
                    self.rl_tuner.reset()
            if "w_et" in payload:
                self.use_rl_tuner = False
                self.w_et = float(np.clip(float(payload["w_et"]), 0.2, 20.0))
                self.mpc.W.w_et = self.w_et
            if "w_echi" in payload:
                self.use_rl_tuner = False
                self.w_echi = float(np.clip(float(payload["w_echi"]), 0.2, 50.0))
                self.mpc.W.w_echi = self.w_echi
            if "w_du" in payload:
                self.use_rl_tuner = False
                self.w_du = float(np.clip(float(payload["w_du"]), 10.0, 1500.0))
                self.mpc.w_du = self.w_du
            if "enabled" in payload and isinstance(payload["enabled"], dict):
                for name in ("mpc", "l1", "pid", "pi"):
                    if name in payload["enabled"]:
                        self.enabled[name] = bool(payload["enabled"][name])

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            wm = self._current_wind()
            ts = self._last_turb
            wn, we = wm[0] + ts.wn, wm[1] + ts.we
            uavs: Dict[str, Any] = {}
            for name in ("mpc", "l1", "pid", "pi"):
                x = self.states[name]
                et = self._cross_track(x)
                cnt = self._et_cnt[name]
                rms = math.sqrt(self._et_sq_sum[name] / cnt) if cnt > 0 else 0.0
                vgn = x[5] * math.cos(x[8]) * math.cos(x[2]) + wn
                vge = x[5] * math.cos(x[8]) * math.sin(x[2]) + we
                act = self.actuators[name]
                uavs[name] = {
                    "enabled": self.enabled[name],
                    "n": round(float(x[0]), 2),
                    "e": round(float(x[1]), 2),
                    "h": round(float(x[7]), 2),
                    "chi": round(float(x[2]), 4),
                    "chi_g": round(float(math.atan2(vge, vgn)), 4),
                    "mu_deg": round(math.degrees(x[3]), 2),
                    "theta_deg": round(math.degrees(x[9]), 2),
                    "da_deg": round(math.degrees(act.delta_a), 2),
                    "de_deg": round(math.degrees(act.delta_e), 2),
                    "u_cmd_deg": round(math.degrees(self.u_cmd[name]), 2),
                    "va": round(float(x[5]), 2),
                    "vg": round(float(math.hypot(vgn, vge)), 2),
                    "v_stall": round(stall_speed(float(x[3])), 2),
                    "et": round(et, 2),
                    "rms": round(rms, 2),
                    "trail": [[round(p[0], 1), round(p[1], 1)] for p in self.trails[name]],
                }

            return {
                "t": round(self.t, 2),
                "step": self.step_count,
                "running": self.running,
                "speed": self.speed,
                "bank_limit_deg": round(self.bank_limit_deg, 1),
                "slew_limit_deg_s": round(self.slew_limit_deg_s, 1),
                "alt_ref": round(self.alt_ref, 1),
                "sensor_noise_level": self.sensor_noise_level,
                "circle": {
                    "cn": round(self.path.C[0], 2),
                    "ce": round(self.path.C[1], 2),
                    "r": round(self.path.R, 2),
                    "cw": self.path.cw,
                },
                "wind": {
                    "wn": round(wn, 2),
                    "we": round(we, 2),
                    "wz": round(ts.wz, 2),
                    "speed": round(math.hypot(wn, we), 2),
                    "base_speed": round(self.wind_speed, 2),
                    "dir_deg": round(self.wind_dir_deg, 1),
                    "mode": self.wind_mode,
                    "gust_active": self.t < self.gust_pulse_until,
                    "turbulence_level": self.turbulence_level,
                    "turb_gust_mps": round(math.hypot(ts.wn, ts.we), 2),
                    "turb_p_dps": round(math.degrees(ts.p), 1),
                },
                "mpc_weights": {
                    "use_rl_tuner": self.use_rl_tuner,
                    "w_et": round(self.w_et, 2),
                    "w_echi": round(self.w_echi, 2),
                    "w_mu": round(self.w_mu, 2),
                    "w_du": round(self.w_du, 1),
                },
                "qp": {
                    "status": self.qp_status,
                    "iter": self.qp_iter,
                    "solve_ms": round(self.qp_solve_ms, 2),
                },
                "mpc_pred": self.mpc_pred,
                "uavs": uavs,
                "charts": {
                    "t": list(self.t_hist),
                    "et": {k: list(self.et_hist[k]) for k in ("mpc", "l1", "pid", "pi")},
                    "h": {k: list(self.h_hist[k]) for k in ("mpc", "l1", "pid", "pi")},
                    "mu": {k: list(self.mu_hist[k]) for k in ("mpc", "l1", "pid", "pi")},
                },
            }


def _sim_loop(engine: LiveSimEngine, stop_evt: threading.Event) -> None:
    """Background pacing thread running the simulation at engine.speed * real-time."""
    next_tick = time.monotonic()
    while not stop_evt.is_set():
        if engine.running:
            engine.step_once()
            period = engine.Ts / max(0.25, engine.speed)
            next_tick += period
            now = time.monotonic()
            if next_tick < now - 0.5:
                next_tick = now
            time.sleep(max(0.002, next_tick - now))
        else:
            time.sleep(0.03)
            next_tick = time.monotonic()


def make_server(engine: LiveSimEngine, host: str = "127.0.0.1",
                port: int = 8765) -> ThreadingHTTPServer:
    """Build the ThreadingHTTPServer serving the UI and JSON API."""
    html_bytes = _UI_HTML_PATH.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass  # keep console clean

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path.startswith("/api/state"):
                self._send_json(engine.snapshot())
                return
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self.path.startswith("/api/control"):
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json({"error": "invalid json"}, HTTPStatus.BAD_REQUEST)
                return
            if payload.get("action") == "step":
                engine.running = False
                engine.step_once()
            else:
                engine.apply_control(payload)
            self._send_json(engine.snapshot())

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live interactive browser simulator for MPC-nav.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765; 0 for auto)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    args = parser.parse_args()

    engine = LiveSimEngine()
    stop_evt = threading.Event()
    sim_thread = threading.Thread(target=_sim_loop, args=(engine, stop_evt), daemon=True)

    try:
        server = make_server(engine, host=args.host, port=args.port)
    except OSError:
        server = make_server(engine, host=args.host, port=0)

    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"
    print(f"[LiveSim] MPC-nav interactive dashboard running at: {url}")
    print("[LiveSim] Press Ctrl+C in this terminal to stop.")

    sim_thread.start()
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LiveSim] Stopping...")
    finally:
        stop_evt.set()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

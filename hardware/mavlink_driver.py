#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lateral guidance driver (RC override CH1 / PX4 MANUAL_CONTROL).

- Parameters live in :mod:`hardware.driver_config` (re-exported here so
  existing callers reading or overriding ``mavlink_driver.<PARAM>`` continue
  to work unchanged).
- MAVLink protocol, state reader, and actuator sender live in
  :mod:`hardware.mavlink_io` (also re-exported here).
- Choose ``LATERAL_MODE``: ``"l1" | "mpc" | "pi" | "pid" | "blend"``.
"""
from __future__ import annotations
import csv
import math
import os
import threading
import time
import numpy as np
import psutil
from pymavlink import mavutil

from mpc_nav.geometry import CirclePath, wrap as _wrap, orbit_metrics
from mpc_nav.l1_loiter import L1Loiter
from mpc_nav.ltv_mpc import LTVMPC_OSQP, MPCWeights
from mpc_nav.pi_loiter import PILoiter
from mpc_nav.pid_loiter import PIDLoiter

# Re-export configuration constants and MAVLink I/O for backwards compatibility
from .driver_config import *  # noqa: F401, F403
from .mavlink_io import (     # noqa: F401
    NavState,
    att_sender,
    connect_mavlink,
    decode_plane_mode,
    decode_px4_mode,
    euler_to_quaternion,
    roll_deg_to_manual_y,
    roll_deg_to_pwm_linear,
    set_mode,
    state_reader,
)

BOOT_T0 = time.monotonic()


# ======================= Guidance helpers =============================
def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def mu_ff_circle(Vg: float, R: float, ccw: bool, rerr: float, echi: float,
                 prev_sign: float | None = None):
    """Centripetal bank + signed radial bias with sign hysteresis (NED: CW=+1, CCW=-1)."""
    g = 9.80665
    s = -1.0 if ccw else +1.0          # standard NED: CW (ccw=False) -> +1 right bank
    mu_orbit = math.atan2(Vg * Vg, g * max(R, 1.0))
    bias = FF_R_BIAS * math.tanh(rerr / max(1e-6, 0.25 * R))
    sign = s
    if prev_sign is not None and abs(math.degrees(echi)) < FF_HYST_DEG:
        sign = prev_sign
    return sign * mu_orbit + sign * bias, sign


def rate_limit(u_now: float, u_prev: float, dps: float, Ts_step: float) -> float:
    du_max = math.radians(dps) * Ts_step
    du = max(-du_max, min(du_max, u_now - u_prev))
    return u_prev + du


# ======================= Shared thread state ==========================
class Shared:
    def __init__(self):
        self.state = NavState(); self.state_lock = threading.Lock()
        self.cmd_roll = 0.0; self.cmd_lock = threading.Lock()
        self.stop = threading.Event()

        self.lat_mode = LATERAL_MODE
        self.tx_enable = True       # when False, att_sender releases RC override
        self.hybrid_phase = "CAPTURE_L1"; self._blend_raw = 0.0; self.blend = 0.0
        self.uL1_last = 0.0; self.uMPC_last = 0.0
        self.uPI_last = 0.0; self.uPID_last = 0.0

        self.mu_ff_sign = None

        self._mpc = None; self._path = None; self._l1 = None
        self._pi = None; self._pid = None
        self._ok_cnt = 0
        self.hz_rx = 0.0; self.hz_ctl = 0.0; self.hz_tx = 0.0

        self.qp_status = ""; self.qp_iter = 0; self.qp_fallback = False
        self.rho = float("nan"); self.rerr = float("nan"); self.echi_deg = float("nan")

        self.exec_time_ctl = 0.0
        self.jitter_ctl = 0.0
        self.cpu_percent = 0.0
        self.mav_rx_latency = 0.0


# ======================= Control & logging threads ====================
def ctl_worker(m: mavutil.mavfile, S: Shared) -> None:
    path = CirclePath(LOITER_C, LOITER_R, cw=LOITER_CW)
    l1_dir = path.dir_sign
    l1 = L1Loiter(L1_PERIOD, L1_DAMPING, BANK_LIMIT_DEG, l1_dir)
    pi = PILoiter(PI_KP, PI_KI, BANK_LIMIT_DEG, l1_dir, Ts, use_centripetal_ff=PI_FF)
    pid = PIDLoiter(PID_KP, PID_KI, PID_KD, BANK_LIMIT_DEG, l1_dir, Ts,
                    use_centripetal_ff=PID_FF)

    W = MPCWeights(MPC_W_ET, MPC_W_ECHI, MPC_W_MU, MPC_W_U, MPC_W_ET_T, MPC_W_ECHI_T)
    mpc = LTVMPC_OSQP(
        Ts=Ts, N=MPC_HORIZON, Va_init=MPC_VA_INIT, tau_mu=MPC_TAU_MU,
        bank_limit_deg=BANK_LIMIT_DEG, slew_limit_deg_s=MPC_SLEW_DEG_S,
        weights=W, path=path, w_du=MPC_W_DU, w_mu_Term=MPC_W_MU_TERM,
        use_groundspeed_mu_ss=MPC_USE_GS_FOR_MUss,
        Va_min=MPC_VA_MIN_MAX[0], Va_max=MPC_VA_MIN_MAX[1],
        Va_lp_tau=MPC_VA_LP_TAU, Va_nominal=MPC_VA_NOMINAL,
        use_w_du_scaling=MPC_USE_W_DU_SCALING,
    )

    S._mpc = mpc; S._path = path; S._l1 = l1; S._pi = pi; S._pid = pid
    S.hybrid_phase = "CAPTURE_L1"; S._blend_raw = 0.0; S.blend = 0.0

    u_prev = 0.0
    next_t = time.monotonic(); t0 = time.monotonic(); cnt = 0
    blend_rate = Ts / max(Ts, float(BLEND_SECONDS))
    k_step = 0

    wn_est = 0.0
    we_est = 0.0
    alpha_w = 0.12   # wind LPF coefficient
    last_loop_t = time.monotonic()

    while not S.stop.is_set():
        next_t += Ts; time.sleep(max(0.0, next_t - time.monotonic())); cnt += 1; k_step += 1
        with S.state_lock:
            st = NavState(**vars(S.state))

        t_exec_start = time.perf_counter()
        now = time.monotonic()
        dt = now - last_loop_t
        last_loop_t = now
        S.jitter_ctl = dt - Ts

        # --- Wind estimator: v_wind = v_ground - v_air (using true heading st.yaw) ---
        use_wind_now = USE_WIND_FEED and (st.Va > 0.5)
        if use_wind_now:
            vaN = st.Va * math.cos(st.yaw)
            vaE = st.Va * math.sin(st.yaw)
            windN_inst = st.vN - vaN
            windE_inst = st.vE - vaE
            wn_est = (1.0 - alpha_w) * wn_est + alpha_w * windN_inst
            we_est = (1.0 - alpha_w) * we_est + alpha_w * windE_inst
            wind_NE = (wn_est, we_est)
        else:
            wind_NE = (0.0, 0.0)

        if (time.monotonic() - st.ts) > STALE_TIMEOUT:
            continue

        Vg = st.Vg if st.Vg > 0.05 else math.hypot(st.vN, st.vE)

        # --- Orbit metrics (for feedforward, hybrid gating & logging) ---
        rho, rerr, _, echi = orbit_metrics(st.N, st.E, st.psi, path.C, path.R, ccw=(not path.cw))
        e_r_signed = rho - path.R
        S.rho = rho; S.rerr = rerr; S.echi_deg = math.degrees(echi)

        # --- Warm-start anchor for MPC ---
        if FF_ENABLE:
            mu_ff, new_sign = mu_ff_circle(
                Vg, path.R, ccw=(not path.cw), rerr=e_r_signed, echi=echi, prev_sign=S.mu_ff_sign
            )
            mu_ff = float(np.clip(mu_ff, -math.radians(MAX_BANK_DEG), math.radians(MAX_BANK_DEG)))
            S.mu_ff_sign = new_sign
            u_prev_warm = (1.0 - FF_ALPHA) * u_prev + FF_ALPHA * mu_ff
        else:
            u_prev_warm = u_prev

        # --- L1, PI, PID commands ---
        # Pass measured groundspeed (Vg) + ground course (st.psi) with wind=(0,0)
        # so radial_kinematics recovers exact v_g without double-counting wind.
        xL1 = np.array([st.N, st.E, st.psi, st.roll, st.rollspeed, Vg, st.throttle], float)
        uL1 = l1.command(xL1, path, Va_for_ctrl=Vg, wind=(0.0, 0.0))
        uPI = pi.command(xL1, path, Va_for_ctrl=Vg, wind=(0.0, 0.0))
        uPID = pid.command(xL1, path, Va_for_ctrl=Vg, wind=(0.0, 0.0))

        # --- MPC command ---
        # Internal model predicts v_g = Va*[cos(psi_air), sin(psi_air)] + wind_NE
        # and bank lag mu_dot = -(mu - u)/tau_mu -> feed st.yaw and measured st.roll.
        psi_mpc = st.yaw if use_wind_now else st.psi
        xM = np.array([st.N, st.E, psi_mpc, st.roll], float)
        try:
            uMPC, info = mpc.step(
                xM, wind_NE, u_prev_warm,
                V_meas=st.Va if st.Va > 0.1 else Vg,
            )
            S.qp_status = info.get("status", "")
            S.qp_iter = info.get("iter", 0)
            S.qp_fallback = info.get("fallback", False)
        except Exception:
            uMPC = u_prev
            S.qp_status = "EXC"
            S.qp_fallback = True

        # --- Mode selection / hybrid blend ---
        if S.lat_mode == "l1":
            mu_raw = uL1; S.hybrid_phase = "L1_ONLY"; S.blend = 0.0
        elif S.lat_mode == "pi":
            mu_raw = uPI; S.hybrid_phase = "PI_ONLY"; S.blend = 0.0
        elif S.lat_mode == "pid":
            mu_raw = uPID; S.hybrid_phase = "PID_ONLY"; S.blend = 0.0
        elif S.lat_mode == "mpc":
            mu_raw = uMPC; S.hybrid_phase = "MPC_ONLY"; S.blend = 1.0
            if ASSIST_IN_MPC:
                far_r = rerr / max(1.0, path.R)
                far_h = abs(S.echi_deg) / max(1.0, ASSIST_HEAD_START_DEG)
                trigger = max(far_r - ASSIST_RERR_START, far_h - 1.0)
                assist = 0.0 if trigger <= 0.0 else min(1.0, trigger)
                if k_step <= max(1, int(ASSIST_BOOTSTRAP_STEPS)):
                    assist = max(assist, 0.75)
                if S.qp_fallback:
                    assist = max(assist, 0.85)
                w = _smoothstep(assist) * ASSIST_MAX_BLEND
                mu_raw = (1.0 - w) * uMPC + w * uL1
        else:
            if S.hybrid_phase == "CAPTURE_L1":
                cond_r = rerr < R_ERR_ENTER_FRAC * path.R
                cond_h = abs(S.echi_deg) < HEAD_ALIGN_DEG
                ok_cnt = getattr(S, "_ok_cnt", 0)
                ok_cnt = ok_cnt + 1 if (cond_r and cond_h) else max(0, ok_cnt - 1)
                S._ok_cnt = ok_cnt
                if ok_cnt >= HOLD_ENTER_STEPS:
                    S.hybrid_phase = "MPC_TRACK"
            else:
                if (rerr > R_ERR_EXIT_FRAC * path.R) or (abs(S.echi_deg) > HEAD_EXIT_DEG):
                    S.hybrid_phase = "CAPTURE_L1"; S._ok_cnt = 0
            target = 1.0 if S.hybrid_phase == "MPC_TRACK" else 0.0
            S._blend_raw += blend_rate if target > S._blend_raw else -blend_rate
            S._blend_raw = float(np.clip(S._blend_raw, 0.0, 1.0))
            s = _smoothstep(S._blend_raw); S.blend = s
            mu_raw = (1.0 - s) * uL1 + s * uMPC

        S.uL1_last = uL1; S.uMPC_last = uMPC; S.uPI_last = uPI; S.uPID_last = uPID

        mu_cmd = float(mu_raw)
        u_prev = mu_cmd
        with S.cmd_lock:
            S.cmd_roll = mu_cmd

        if (time.monotonic() - t0) >= 1.0:
            S.hz_ctl = cnt / (time.monotonic() - t0); t0 = time.monotonic(); cnt = 0
        S.exec_time_ctl = time.perf_counter() - t_exec_start


def logger_thread(S: Shared, csv_path: str = CSV_PATH) -> None:
    proc = psutil.Process(os.getpid())
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fields = [
        "t", "mode_fc", "lat_mode", "hyb_phase", "hyb_blend",
        "hz_rx", "hz_ctl", "hz_tx",
        "N", "E", "vN", "vE", "Vg", "Va",
        "roll_deg", "pitch_deg", "yaw_deg", "psi_deg",
        "cog_deg", "alt", "vz", "thr",
        "rho", "rerr", "echi_deg",
        "cmd_roll_deg", "uL1_deg", "uMPC_deg", "uPI_deg", "uPID_deg",
        "qp_status", "qp_iter", "qp_fallback",
        "exec_time_ms", "jitter_ms", "cpu_percent", "mav_rx_latency_ms",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(fields)
        while not S.stop.is_set():
            time.sleep(0.05)
            with S.state_lock:
                st = NavState(**vars(S.state))
            with S.cmd_lock:
                cmd_roll = float(S.cmd_roll)

            cpu = proc.cpu_percent(interval=None)
            S.cpu_percent = cpu

            row = [
                f"{time.monotonic() - BOOT_T0:.3f}", st.mode, S.lat_mode, S.hybrid_phase, f"{S.blend:.3f}",
                f"{S.hz_rx:.1f}", f"{S.hz_ctl:.1f}", f"{S.hz_tx:.1f}",
                f"{st.N:.2f}", f"{st.E:.2f}", f"{st.vN:.2f}", f"{st.vE:.2f}", f"{st.Vg:.2f}", f"{st.Va:.2f}",
                f"{math.degrees(st.roll):.2f}", f"{math.degrees(st.pitch):.2f}",
                f"{math.degrees(st.yaw):.2f}", f"{math.degrees(st.psi):.2f}",
                f"{st.cog_deg if st.cog_deg is not None else ''}",
                f"{st.alt:.1f}", f"{st.vz:.2f}", f"{st.throttle:.2f}",
                f"{S.rho:.2f}", f"{S.rerr:.2f}", f"{S.echi_deg:.1f}",
                f"{math.degrees(cmd_roll):.2f}", f"{math.degrees(S.uL1_last):.2f}",
                f"{math.degrees(S.uMPC_last):.2f}", f"{math.degrees(S.uPI_last):.2f}",
                f"{math.degrees(S.uPID_last):.2f}",
                S.qp_status, S.qp_iter, S.qp_fallback,
                f"{S.exec_time_ctl * 1000:.2f}", f"{S.jitter_ctl * 1000:.2f}",
                f"{cpu:.1f}", f"{S.mav_rx_latency * 1000:.2f}",
            ]
            w.writerow(row)


# ======================= Entry point ==================================
def main() -> None:
    print("[RUN] URL:", MAVLINK_URL, " | MODE:", LATERAL_MODE.upper())
    print("[RUN] Controllers loaded from mpc_nav package.")
    m = connect_mavlink(MAVLINK_URL)
    S = Shared()
    th_rx = threading.Thread(target=state_reader, args=(m, S), daemon=True)
    th_ct = threading.Thread(target=ctl_worker,   args=(m, S), daemon=True)
    th_tx = threading.Thread(target=att_sender,   args=(m, S, TX_HZ), daemon=True)
    th_lg = threading.Thread(target=logger_thread, args=(S, CSV_PATH), daemon=True)
    th_rx.start(); th_ct.start(); th_tx.start(); th_lg.start()
    print(f"[RUN] Logging to: {CSV_PATH}")
    print("[RUN] FBWB + RC override CH1 (roll-only). Longitudinal by TECS on FC.")

    try:
        while True:
            time.sleep(1.0)
            with S.state_lock:
                st = NavState(**vars(S.state))
            with S.cmd_lock:
                u = float(S.cmd_roll)
            print(
                f"[STAT] fc={st.mode:>6s} | lat={S.lat_mode} phase={S.hybrid_phase} blend={S.blend:.2f} | "
                f"RX={S.hz_rx:4.1f} CTL={S.hz_ctl:4.1f} TX={S.hz_tx:4.1f} | "
                f"psi={math.degrees(st.psi):6.1f}deg Va={st.Va:5.1f} Vg={st.Vg:5.1f} | "
                f"rerr={S.rerr:.1f} echi={S.echi_deg:+5.1f}deg | "
                f"roll_cmd={math.degrees(u):+5.1f}deg | "
                f"qp:{S.qp_status} iters={S.qp_iter} fb={S.qp_fallback} | "
                f"exec_time={S.exec_time_ctl * 1000:.2f}ms jitter={S.jitter_ctl * 1000:.2f}ms "
                f"proc_cpu={S.cpu_percent:.1f}% mav_rx_latency={S.mav_rx_latency * 1000:.2f}ms"
            )
    except KeyboardInterrupt:
        try:
            set_mode(m, "RTL")
        except Exception:
            pass
        print("\n[RUN] Stopping..."); S.stop.set(); time.sleep(0.3)


if __name__ == "__main__":
    main()

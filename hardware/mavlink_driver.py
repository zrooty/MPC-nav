#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lateral driver (RC override CH1) with **all parameters in this file**.
- Choose LATERAL_MODE: "l1" | "mpc" | "pi" | "pid" | "blend"
- L1, MPC, PI and PID are instantiated using parameters below.
- Path, weights, limits, horizon, wind feed, and shaping are all configured here.
"""

import os, math, time, csv, threading, datetime as _dt
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from pymavlink import mavutil
import psutil

from mpc_nav.geometry import CirclePath, wrap as _wrap, orbit_metrics
from mpc_nav.l1_loiter import L1Loiter
from mpc_nav.ltv_mpc import LTVMPC_OSQP, MPCWeights
from mpc_nav.pi_loiter import PILoiter
from mpc_nav.pid_loiter import PIDLoiter

# ====================== USER PARAMETERS (EDIT HERE) ====================
# MAVLink
# ArduPilot SITL exposes MAVLink on tcp:127.0.0.1:5760 by default (sim_vehicle.py),
# or add `--out=udp:127.0.0.1:14550` and connect to "udp:127.0.0.1:14550".
# PX4 SITL offboard default was udp:0.0.0.0:14540.
MAVLINK_URL  = "udp:172.24.32.1:14550"   # ArduPilot SITL (was udp:0.0.0.0:14540 for PX4)
# Autopilot type: "ardupilot" | "px4"
AUTOPILOT_TYPE = "ardupilot"

# Mode: "l1" (capture), "mpc" (tracker), "pi" (naive radial PI — DIVERGENT baseline),
#       "pid" (radial PI + rdot damping — functional classical baseline),
#       "blend" (L1→MPC with gating+easing)
# On SITL, test ONE controller at a time: start with L1 (simplest/robust), validate
# capture + hold, then "pid"/"mpc", then "blend". See .docs/sitl_test_protocol.md.
LATERAL_MODE = "blend"

# Timing
Ts               = 0.10     # outer-guidance step [s]. 20 Hz (0.05) is overkill for
                            # outer guidance — ArduPilot's own loops run fast. 10 Hz
                            # halves the MPC QP size for the same TIME-horizon, so N
                            # can reach radius-scale lookahead and still solve in budget.
                            # Watch exec_time_ms in the CSV; keep it well under Ts*1000.
TX_HZ            = 15.0     # RC override send rate [Hz]
STALE_TIMEOUT    = 0.7      # state freshness guard [s]

# Path (circle) — used by both L1 & MPC
LOITER_C   = (0.0, 0.0)     # (N,E) [m]
LOITER_R   = 180.0          # [m]
LOITER_CW  = True            # True: clockwise (+right bank), False: CCW (-left bank)

# L1 settings — scaled for THIS driver's operating point (R=180 m, Va~22 m/s),
# NOT the sim's (R=90, Va=21). Sim-tuned L1 is T=12/zeta=0.80 with lookahead
# L1_dist=(1/pi)*zeta*T*Vg ~= 0.71*R. To preserve that lookahead/radius ratio at
# R=180: T ~= 0.71*R*pi/(zeta*Vg) = 0.71*180*pi/(0.80*22) ~= 22 s. STARTING POINT
# — re-tune on SITL (sweep T, watch rerr settling + bank-rate in the CSV log).
L1_PERIOD   = 13.0          # [s]   (was 17.0; scaled to R=180)
L1_DAMPING  = 0.80          # [-]   (was 0.707; damping is dimensionless, transfers)
BANK_LIMIT_DEG = 50.0       # [deg] bank limit seen by both L1 & MPC

# MPC model & solver settings
MPC_TAU_MU          = 0.45    # [s] effective roll closed-loop time constant of the
                              # AUTOPILOT (FBWB roll loop), NOT the sim's LQR. This is
                              # the #1 MPC-fidelity param on SITL: identify it by
                              # commanding a bank step in FBWB and fitting the roll
                              # response, then set tau here.
MPC_HORIZON         = 40     # steps. At Ts=0.10 -> 5.0 s ~= 110 m ~= 0.6*R at R=180
                             # (sim used N=40 @ Ts=0.1 = 4 s for R=90). Longer N =
                             # better capture but heavier QP; if exec_time_ms nears
                             # Ts*1000, reduce N. Re-tune on SITL.
MPC_SLEW_DEG_S      = 9.0  # [deg/s] Δu/Δt limit inside MPC
MPC_USE_GS_FOR_MUss = False   # centripetal bank uses groundspeed if True
MPC_W_ET            = 2.0   # stage weight on cross-track radius error e_t
MPC_W_ECHI          = 1.0    # stage weight on heading-to-tangent error e_chi
MPC_W_MU            = 10.0   # stage weight on actual mu (keep small)
MPC_W_U             = 3.0    # stage weight on command u
MPC_W_ET_T          = 2.0   # terminal weights...
MPC_W_ECHI_T        = 1.0
MPC_W_DU            = 200.0   # rate penalty on Δu (total variation)
MPC_W_MU_TERM       = 1.0    # terminal penalty on (mu_N - mu_ss)^2
MPC_VA_INIT         = 22.0   # [m/s] initial speed used for linearization
MPC_VA_MIN_MAX      = (6.0, 30.0)
MPC_VA_LP_TAU       = 1.0    # [s] low-pass on measured Va used by MPC
MPC_USE_W_DU_SCALING= True  # scale w_du with Va^2 / Va_nom^2
MPC_VA_NOMINAL      = 22.0   # [m/s] for scaling (if enabled)

# PI / PID baseline settings (classical radial controllers, bank-angle output) ----
# phi_cmd = sign_dir * (phi_ff + Kp*e_r [+ Kd*rdot] [+ Ki*int e_r]),  e_r = rho - R.
# PI  = naive radial PI: heading-blind, no rate damping -> DIVERGENT (negative
#       baseline, same role as in the sim — see .docs/pi_baseline_notes.md).
# PID = adds Kd*rdot (radial-velocity damping, the analogue of L1's Kv) -> stable.
# Gains [rad/m] ported from the sim (R=90); STARTING POINTS, re-tune on SITL.
PI_KP   = 0.020   # [rad/m]
PI_KI   = 0.003   # [rad/(m·s)]
PI_FF   = True    # centripetal steady-state bank feed-forward

PID_KP  = 0.030   # [rad/m]
PID_KI  = 0.002   # [rad/(m·s)]  (Ki=0: centripetal FF handles the SS offset)
PID_KD  = 0.100   # [rad/(m/s)]  radial-velocity damping
PID_FF  = True

# Command shaping (outside MPC, applied to roll command before RC)
# SLEW_BANK_DPS    = 80.0      # [deg/s] external slew (driver level)
MAX_BANK_DEG     = BANK_LIMIT_DEG  # clamp for RC mapping

# Wind usage
USE_WIND_FEED = True         # feed (WIND) to L1 & MPC if available

# Hybrid gating (only when LATERAL_MODE == "blend")
BLEND_SECONDS    = 15.0
R_ERR_ENTER_FRAC = 0.25
HEAD_ALIGN_DEG   = 45.0
HOLD_ENTER_STEPS = 8
R_ERR_EXIT_FRAC  = 0.90
HEAD_EXIT_DEG    = 80.0

# MPC-only capture assist (optional; helps when far/heading off)
ASSIST_IN_MPC        = False
ASSIST_MAX_BLEND     = 0.45   # max mix of L1 into MPC when far
ASSIST_RERR_START    = 0.25   # start assist if |rho-R|/R > 0.25
ASSIST_HEAD_START_DEG= 35.0   # or |echi| > this [deg]
ASSIST_BOOTSTRAP_STEPS = 20   # force assist for first K steps

L1_BIAS_GAIN = 0.15   # 0.05–0.2 aman


# --- Zig-Zag Killer: MPC feedforward warm-start ---
FF_ENABLE        = True      # aktif/nonaktifkan
FF_ALPHA         = 0.35      # porsi feedforward ke u_prev_warm (0..1) 0.60
FF_R_BIAS        = 0.25      # bias radial untuk dorong kembali ke R 0.25
FF_HYST_DEG      = 7.0       # histeresis tanda saat |eχ| kecil (deg) 8

# opsional: slew adaptif (lebih ketat saat sudah dekat tangent)
SLEW_NEAR_ECHI_DEG = 5.0    # ambang |eχ| untuk ketatkan slew
SLEW_BANK_DPS_NEAR = 5.0    # dps saat |eχ| < ambang


# RC mapping
PWM_TRIM = 1500
PWM_MIN  = 1000
PWM_MAX  = 2000

# Logging
RUN_TAG = _dt.datetime.now().strftime("logs/logs_run_%Y%m%d-%H%M%S")
CSV_PATH = f"{RUN_TAG}/mavlink_driver_allparams_{RUN_TAG}.csv"

# ======================= Helper functions ============================
# ``_wrap`` and ``orbit_metrics`` are imported from mpc_nav.geometry (single
# source of truth; identical to the previous local copies).
BOOT_T0 = time.monotonic()
def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x)); return x*x*(3.0 - 2.0*x)

def euler_to_quaternion(roll, pitch, yaw):
    cr = math.cos(roll * 0.5); sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5); sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5); sy = math.sin(yaw * 0.5)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy
    ]

def mu_ff_circle(Vg, R, ccw, rerr, echi, prev_sign=None):
    # bank orbit ideal + bias radial halus + histeresis tanda (NED: CW=+1, CCW=-1)
    g = 9.80665
    s = -1.0 if ccw else +1.0          # standard NED: CW (ccw=False) -> +1 right bank
    mu_orbit = math.atan2(Vg*Vg, g*max(R, 1.0))  # >0
    # bias radial: dorong balik ke lingkaran (tanda mengikuti arah putar)
    bias = FF_R_BIAS * math.tanh(rerr / max(1e-6, 0.25*R))
    # histeresis tanda di sekitar tangent agar tidak flip
    sign = s
    if prev_sign is not None and abs(math.degrees(echi)) < FF_HYST_DEG:
        sign = prev_sign
    return sign*mu_orbit + sign*bias, sign


def rate_limit(u_now: float, u_prev: float, dps: float, Ts: float) -> float:
    du_max = math.radians(dps) * Ts
    du = max(-du_max, min(du_max, u_now - u_prev))
    return u_prev + du

def roll_deg_to_pwm_linear(roll_deg: float) -> int:
    # linear map: -BANK_LIMIT_DEG..+BANK_LIMIT_DEG → PWM_MIN..PWM_MAX (sekitar trim=1500)
    roll_deg = max(-BANK_LIMIT_DEG, min(BANK_LIMIT_DEG, roll_deg))
    k = (PWM_MAX - PWM_TRIM) / max(1.0, BANK_LIMIT_DEG)
    pwm = int(round(PWM_TRIM + k * roll_deg))
    return min(PWM_MAX, max(PWM_MIN, pwm))

def roll_deg_to_manual_y(roll_deg: float) -> int:
    # map -BANK_LIMIT_DEG..BANK_LIMIT_DEG to -1000..1000 (standard for MANUAL_CONTROL)
    roll_deg = max(-BANK_LIMIT_DEG, min(BANK_LIMIT_DEG, roll_deg))
    val = int(round((roll_deg / max(1.0, BANK_LIMIT_DEG)) * 1000))
    return max(-1000, min(1000, val))

def connect_mavlink(url: str) -> mavutil.mavfile:
    dialect = "ardupilotmega" if AUTOPILOT_TYPE == "ardupilot" else "common"
    m = mavutil.mavlink_connection(url, autoreconnect=True, dialect=dialect)
    m.wait_heartbeat(timeout=30)
    print(f"[MAV] Heartbeat ok (sys={m.target_system} comp={m.target_component})")
    return m

_PLANE_MODES = {0:"MANUAL",1:"CIRCLE",2:"STABILIZE",5:"FBWA",6:"FBWB",7:"CRUISE",10:"AUTO",11:"RTL",12:"LOITER",15:"GUIDED"}
def decode_plane_mode(custom_mode: int) -> str: return _PLANE_MODES.get(int(custom_mode), f"MODE_{custom_mode}")

_PX4_MAIN_MODES = {1:"MANUAL", 2:"ALTCTL", 3:"POSCTL", 4:"AUTO", 5:"ACRO", 6:"OFFBOARD", 7:"STABILIZED", 8:"RATTITUDE"}
_PX4_SUB_MODES = {1:"READY", 2:"TAKEOFF", 3:"LOITER", 4:"MISSION", 5:"RTL", 6:"LAND"}

def decode_px4_mode(custom_mode: int) -> str:
    main_mode = (custom_mode >> 16) & 0xFF
    sub_mode  = (custom_mode >> 24) & 0xFF
    m_name = _PX4_MAIN_MODES.get(main_mode, f"MAIN_{main_mode}")
    if main_mode == 4: # AUTO
        s_name = _PX4_SUB_MODES.get(sub_mode, f"SUB_{sub_mode}")
        return f"AUTO_{s_name}"
    return m_name

def set_mode(m: mavutil.mavfile, name: str) -> None:
    if AUTOPILOT_TYPE == "px4":
        if name.upper() == "OFFBOARD":
            # PX4 OFFBOARD: main_mode=6, sub_mode=0
            m.mav.command_long_send(m.target_system, m.target_component,
                                    mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                                    mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                                    6, 0, 0, 0, 0, 0)
        elif name.upper() == "ALTITUDE":
            # PX4 ALTITUDE: main_mode=2, sub_mode=0
            m.mav.command_long_send(m.target_system, m.target_component,
                                    mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                                    mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                                    2, 0, 0, 0, 0, 0)
        else:
            print(f"[MAV] PX4 set_mode '{name}' not specifically implemented, skipping.")
        return

    try: m.set_mode_apm(name)
    except Exception:
        m.mav.command_long_send(m.target_system, m.target_component,
                                mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                                6 if name.upper()=="FBWB" else 0, 0,0,0,0,0)
    print(f"[MAV] set_mode request: {name}")

# ======================= State & shared ===============================
@dataclass
class NavState:
    N: float=0.0; E: float=0.0
    vN: float=0.0; vE: float=0.0
    Vg: float=0.0
    Va: float=0.0
    roll: float=0.0; pitch: float=0.0; yaw: float=0.0; rollspeed: float=0.0
    psi: float=0.0
    cog_deg: Optional[float]=None
    alt: float=0.0; vz: float=0.0
    throttle: float=0.0
    nav_pitch_deg: Optional[float]=None
    ts: float=0.0
    mode: str="UNKNOWN"
    wind_spd:float=float('nan'); wind_dir_rad:float=float('nan')

class Shared:
    def __init__(self):
        self.state = NavState(); self.state_lock = threading.Lock()
        self.cmd_roll = 0.0; self.cmd_lock = threading.Lock()
        self.stop = threading.Event()

        self.lat_mode = LATERAL_MODE
        self.tx_enable = True       # when False, att_sender RELEASES RC override
                                    # (so e.g. RTL flies un-fought). Used by automation.
        self.hybrid_phase = "CAPTURE_L1"; self._blend_raw = 0.0; self.blend = 0.0
        self.uL1_last = 0.0; self.uMPC_last = 0.0
        self.uPI_last = 0.0; self.uPID_last = 0.0

        self.mu_ff_sign = None

        self._mpc = None; self._path = None; self._l1 = None
        self._pi = None; self._pid = None
        self._ok_cnt = 0
        self.hz_rx = 0.0; self.hz_ctl = 0.0; self.hz_tx = 0.0

        self.qp_status=""; self.qp_iter=0; self.qp_fallback=False
        self.rho=float('nan'); self.rerr=float('nan'); self.echi_deg=float('nan')

        self.exec_time_ctl = 0.0
        self.jitter_ctl = 0.0
        self.cpu_percent = 0.0
        self.mav_rx_latency = 0.0


# ======================= Threads ======================================
def state_reader(m: mavutil.mavfile, S: Shared):
    t0 = time.monotonic(); cnt = 0
    psi_lp = 0.0; psi_init = False; psi_ts = None
    while not S.stop.is_set():
        recv_t = time.time()
        msg = m.recv_match(blocking=True, timeout=0.3)
        if msg is None: continue
        cnt += 1; tnow = time.monotonic(); tname = msg.get_type()
        with S.state_lock:
            st = S.state
            if tname=="HEARTBEAT":
                try:
                    if AUTOPILOT_TYPE == "px4":
                        st.mode = decode_px4_mode(msg.custom_mode)
                    else:
                        st.mode = decode_plane_mode(msg.custom_mode)
                except Exception: pass
                st.ts = tnow
            elif tname=="LOCAL_POSITION_NED":
                st.N=float(msg.x); st.E=float(msg.y)
                st.vN=float(msg.vx); st.vE=float(msg.vy)
                st.Vg=float(math.hypot(st.vN,st.vE))
                st.alt=float(-msg.z); st.vz=float(msg.vz); st.ts=tnow
            elif tname=="GLOBAL_POSITION_INT":
                try: st.cog_deg = float(msg.hdg/100.0) if msg.hdg!=65535 else st.cog_deg
                except Exception: pass
                st.alt=float(msg.alt)/1000.0; st.ts=tnow
            elif tname=="VFR_HUD":
                st.Va=float(msg.airspeed)
                try: st.throttle=float(msg.throttle)/100.0
                except Exception: pass
                st.ts=tnow
            elif tname=="WIND":
                try:
                    st.wind_spd=float(getattr(msg,"speed", float('nan')))
                    st.wind_dir_rad=math.radians(float(getattr(msg,"direction", 0.0)))
                except Exception: pass
            elif tname=="ATTITUDE":
                st.roll=float(msg.roll); st.pitch=float(msg.pitch); st.yaw=float(msg.yaw)
                st.rollspeed=float(getattr(msg, "rollspeed", 0.0)); st.ts=tnow
            elif tname=="NAV_CONTROLLER_OUTPUT":
                try: st.nav_pitch_deg=float(msg.nav_pitch)
                except Exception: pass
                st.ts=tnow

            # ψ estimate
            Vg_here = st.Vg if st.Vg else math.hypot(st.vN,st.vE)
            if Vg_here >= 0.5: psi_meas = math.atan2(st.vE, st.vN)
            elif st.cog_deg is not None: psi_meas = math.radians(st.cog_deg)
            else: psi_meas = st.yaw

            if not psi_init: psi_lp=psi_meas; psi_init=True; psi_ts=tnow
            # LPF berbasis dt aktual (discrete exact)
            dt  = max(1e-3, (tnow - psi_ts) if psi_ts is not None else Ts)
            tau = 0.15  # konstanta waktu filter (s)
            alpha = 1.0 - math.exp(-dt/tau)
            psi_lp = _wrap(psi_lp + alpha * _wrap(psi_meas - psi_lp))
            psi_ts = tnow

            st.psi = psi_lp
        if (time.monotonic()-t0)>=1.0:
            S.hz_rx = cnt / (time.monotonic()-t0); t0=time.monotonic(); cnt=0

        if hasattr(msg, "_timestamp"):
            S.mav_rx_latency = recv_t - msg._timestamp 
        else:
            S.mav_rx_latency = 0.0


def ctl_worker(m: mavutil.mavfile, S: Shared):
    # ----- Build path & controllers from DRIVER PARAMETERS -----
    path = CirclePath(LOITER_C, LOITER_R, cw=LOITER_CW)
    l1_dir = (+1 if LOITER_CW else -1)   # standard NED: +1 = CW (right bank), -1 = CCW
    l1 = L1Loiter(L1_PERIOD, L1_DAMPING, BANK_LIMIT_DEG, l1_dir)
    pi  = PILoiter(PI_KP, PI_KI, BANK_LIMIT_DEG, l1_dir, Ts, use_centripetal_ff=PI_FF)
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
        use_w_du_scaling=MPC_USE_W_DU_SCALING
    )

    S._mpc = mpc; S._path = path; S._l1 = l1; S._pi = pi; S._pid = pid
    S.hybrid_phase = "CAPTURE_L1"; S._blend_raw=0.0; S.blend=0.0

    u_prev=0.0; phi_prev=0.0
    next_t=time.monotonic(); t0=time.monotonic(); cnt=0
    blend_rate = Ts / max(Ts, float(BLEND_SECONDS))
    k_step=0

    # di bagian atas ctl_worker sebelum while:
    wn_est = 0.0
    we_est = 0.0
    alpha_w = 0.12   # filter angin (0.05–0.2 aman)

    last_exec = None
    last_loop_t = time.monotonic()

    while not S.stop.is_set():
        next_t += Ts; time.sleep(max(0.0, next_t-time.monotonic())); cnt+=1; k_step+=1
        with S.state_lock: st = NavState(**vars(S.state))

        t_exec_start = time.perf_counter()

        now = time.monotonic()
        dt = now - last_loop_t
        last_loop_t = now

        S.jitter_ctl = dt - Ts


        # --- WIND ESTIMATOR: v_wind = v_ground - v_air (using true heading st.yaw) ---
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

        if (time.monotonic()-st.ts) > STALE_TIMEOUT: continue

        # if USE_WIND_FEED and isinstance(st.wind_spd,float) and st.wind_spd==st.wind_spd:
        #     wind_NE = (st.wind_spd*math.cos(st.wind_dir_rad), st.wind_spd*math.sin(st.wind_dir_rad))
        # else:
        #     wind_NE = (0.0, 0.0)

        Vg = st.Vg if st.Vg>0.05 else math.hypot(st.vN,st.vE)

        # --- ORBIT METRICS lebih dulu (untuk FF & logging) ---
        rho, rerr, _, echi = orbit_metrics(st.N, st.E, st.psi, path.C, path.R, ccw=(not path.cw))

        # Signed radial error (>0 outside, <0 inside) for feedforward bias
        e_r_signed = rho - path.R

        S.rho = rho; S.rerr = rerr; S.echi_deg = math.degrees(echi)

        # --- WARM-START untuk MPC: campur u_prev dengan feedforward bank orbit ---
        if FF_ENABLE:
            mu_ff, new_sign = mu_ff_circle(Vg, path.R, ccw=(not path.cw), rerr=e_r_signed, echi=echi, prev_sign=S.mu_ff_sign)
            mu_ff = float(np.clip(mu_ff, -math.radians(MAX_BANK_DEG), math.radians(MAX_BANK_DEG)))
            S.mu_ff_sign = new_sign
            u_prev_warm = (1.0 - FF_ALPHA)*u_prev + FF_ALPHA*mu_ff
        else:
            u_prev_warm = u_prev

        # --- L1, PI, PID commands ---
        # Pass measured groundspeed (Vg) + ground course (st.psi) with wind=(0,0)
        # so radial_kinematics recovers exact v_g without double-counting wind.
        xL1 = np.array([st.N, st.E, st.psi, st.roll, st.rollspeed, Vg, st.throttle], float)
        uL1 = l1.command(xL1, path, Va_for_ctrl=Vg, wind=(0.0, 0.0))

        # PI / PID share the L1 7-state vector. Computed every loop (like uL1/uMPC)
        # so they are always logged; only the selected one is sent to the FC.
        uPI  = pi.command(xL1, path, Va_for_ctrl=Vg, wind=(0.0, 0.0))
        uPID = pid.command(xL1, path, Va_for_ctrl=Vg, wind=(0.0, 0.0))

        # MPC internal model uses airspeed heading (psi_air) + wind_NE and bank lag,
        # so feed st.yaw (when wind feed is active) and actual measured bank st.roll.
        psi_mpc = st.yaw if use_wind_now else st.psi
        xM  = np.array([st.N, st.E, psi_mpc, st.roll], float)
        try:
            uMPC, info = mpc.step(
                xM, wind_NE, u_prev_warm,
                V_meas=st.Va if st.Va>0.1 else Vg
            )
            S.qp_status  = info.get("status","")
            S.qp_iter    = info.get("iter",0)
            S.qp_fallback= info.get("fallback",False)
        except Exception:
            uMPC = u_prev
            S.qp_status = "EXC"
            S.qp_fallback = True



        # === Select mixing ===
        if S.lat_mode == "l1":
            mu_raw = uL1; S.hybrid_phase="L1_ONLY"; S.blend=0.0
        elif S.lat_mode == "pi":
            mu_raw = uPI; S.hybrid_phase="PI_ONLY"; S.blend=0.0
        elif S.lat_mode == "pid":
            mu_raw = uPID; S.hybrid_phase="PID_ONLY"; S.blend=0.0
        elif S.lat_mode == "mpc":
            mu_raw = uMPC; S.hybrid_phase="MPC_ONLY"; S.blend=1.0
            if ASSIST_IN_MPC:
                far_r = rerr/max(1.0, path.R); far_h = abs(S.echi_deg)/max(1.0, ASSIST_HEAD_START_DEG)
                trigger = max(far_r-ASSIST_RERR_START, far_h-1.0)
                assist = 0.0 if trigger<=0.0 else min(1.0, trigger/1.0)
                if k_step <= max(1,int(ASSIST_BOOTSTRAP_STEPS)): assist = max(assist, 0.75)
                if S.qp_fallback: assist = max(assist, 0.85)
                w = _smoothstep(assist) * ASSIST_MAX_BLEND
                mu_raw = (1.0 - w)*uMPC + w*uL1
        else:
            # blend mode
            if S.hybrid_phase=="CAPTURE_L1":
                cond_r = (rerr < R_ERR_ENTER_FRAC*path.R)
                cond_h = (abs(S.echi_deg) < HEAD_ALIGN_DEG)
                ok_cnt = getattr(S,"_ok_cnt",0)
                ok_cnt = ok_cnt+1 if (cond_r and cond_h) else max(0, ok_cnt-1)
                S._ok_cnt=ok_cnt
                if ok_cnt>=HOLD_ENTER_STEPS: S.hybrid_phase="MPC_TRACK"
            else:
                if (rerr > R_ERR_EXIT_FRAC*path.R) or (abs(S.echi_deg) > HEAD_EXIT_DEG):
                    S.hybrid_phase="CAPTURE_L1"; S._ok_cnt=0
            target = 1.0 if S.hybrid_phase=="MPC_TRACK" else 0.0
            S._blend_raw += (blend_rate if target>S._blend_raw else -blend_rate)
            S._blend_raw = float(np.clip(S._blend_raw,0.0,1.0))
            s = _smoothstep(S._blend_raw); S.blend=s
            mu_raw = (1.0 - s)*uL1 + s*uMPC

        S.uL1_last=uL1; S.uMPC_last=uMPC; S.uPI_last=uPI; S.uPID_last=uPID

        # langsung pakai hasil mixing (limit sudah dijaga QP & L1)
        mu_cmd = float(mu_raw)

        # # L1 sebagai bias / feedforward ke MPC
        # mu_cmd = uMPC + L1_BIAS_GAIN * (uL1 - uMPC)
        u_prev = mu_cmd

        with S.cmd_lock: S.cmd_roll = mu_cmd

        if (time.monotonic()-t0)>=1.0:
            S.hz_ctl = cnt / (time.monotonic()-t0); t0=time.monotonic(); cnt=0

        t_exec_end = time.perf_counter()
        exec_time = t_exec_end - t_exec_start
        S.exec_time_ctl = exec_time

def att_sender(m: mavutil.mavfile, S: Shared, hz: float=TX_HZ):
    period = 1.0 / max(1e-3, hz)
    next_t=time.monotonic(); t0=time.monotonic(); cnt=0
    try:
        if AUTOPILOT_TYPE == "px4":
            set_mode(m, "ALTITUDE")
        else:
            set_mode(m, "FBWB")
    except Exception:
        pass
    while not S.stop.is_set():
        next_t += period; time.sleep(max(0.0, next_t-time.monotonic())); cnt+=1
        with S.cmd_lock: roll_cmd = float(S.cmd_roll)
        with S.state_lock: st = NavState(**vars(S.state))
        if (time.monotonic()-st.ts) > STALE_TIMEOUT: continue

        tx_on = getattr(S, "tx_enable", True)
        if AUTOPILOT_TYPE == "ardupilot":
            # ArduPilot Plane FBWB: inject roll via RC override on CH1 only.
            # Altitude/airspeed stay with TECS. Other channels = 0 (release to RC)
            # so we touch nothing but roll.
            # When tx disabled, send CH1=0 too -> RELEASES the override so the FC
            # (e.g. during RTL) is not fought by a latched roll command.
            # NOTE: if roll tracks the WRONG way on SITL, the RC1 sense is reversed —
            # negate inside roll_deg_to_pwm_linear, or set RC1_REVERSED on the FC.
            pwm1 = roll_deg_to_pwm_linear(math.degrees(roll_cmd)) if tx_on else 0
            m.mav.rc_channels_override_send(
                m.target_system, m.target_component,
                pwm1, 1500, 1500, 1500, 0, 0, 0, 0
            )
        else:
            # PX4: MANUAL_CONTROL is treated as valid pilot input.
            if not tx_on:
                continue
            # mapping linear dari BANK_LIMIT_DEG → MANUAL_CONTROL (-1000..1000)
            roll_val = roll_deg_to_manual_y(math.degrees(roll_cmd))
            m.mav.manual_control_send(
                m.target_system,
                0,          # x (pitch)
                roll_val,   # y (roll)
                500,        # z (throttle, 0–1000)
                0,          # r (yaw)
                0           # buttons
            )
        if (time.monotonic()-t0)>=1.0:
            S.hz_tx = cnt / (time.monotonic()-t0); t0=time.monotonic(); cnt=0

def logger_thread(S: Shared, csv_path: str=CSV_PATH):
    proc = psutil.Process(os.getpid())
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fields = [
        "t","mode_fc","lat_mode","hyb_phase","hyb_blend",
        "hz_rx","hz_ctl","hz_tx",
        "N","E","vN","vE","Vg","Va",
        "roll_deg","pitch_deg","yaw_deg","psi_deg",
        "cog_deg","alt","vz","thr",
        "rho","rerr","echi_deg",
        "cmd_roll_deg","uL1_deg","uMPC_deg","uPI_deg","uPID_deg",
        "qp_status","qp_iter","qp_fallback",
        "exec_time_ms","jitter_ms","cpu_percent","mav_rx_latency_ms",
    ]
    with open(csv_path,"w",newline="") as f:
        w = csv.writer(f); w.writerow(fields)
        while not S.stop.is_set():
            time.sleep(0.05)
            with S.state_lock: st = NavState(**vars(S.state))
            with S.cmd_lock: cmd_roll = float(S.cmd_roll)

            cpu = proc.cpu_percent(interval=None)
            S.cpu_percent = cpu


            row = [
                f"{time.monotonic()-BOOT_T0:.3f}", st.mode, S.lat_mode, S.hybrid_phase, f"{S.blend:.3f}",
                f"{S.hz_rx:.1f}", f"{S.hz_ctl:.1f}", f"{S.hz_tx:.1f}",
                f"{st.N:.2f}", f"{st.E:.2f}", f"{st.vN:.2f}", f"{st.vE:.2f}", f"{st.Vg:.2f}", f"{st.Va:.2f}",
                f"{math.degrees(st.roll):.2f}", f"{math.degrees(st.pitch):.2f}", f"{math.degrees(st.yaw):.2f}", f"{math.degrees(st.psi):.2f}",
                f"{st.cog_deg if st.cog_deg is not None else ''}", f"{st.alt:.1f}", f"{st.vz:.2f}", f"{st.throttle:.2f}",
                f"{S.rho:.2f}", f"{S.rerr:.2f}", f"{S.echi_deg:.1f}",
                f"{math.degrees(cmd_roll):.2f}", f"{math.degrees(S.uL1_last):.2f}", f"{math.degrees(S.uMPC_last):.2f}", f"{math.degrees(S.uPI_last):.2f}", f"{math.degrees(S.uPID_last):.2f}",
                S.qp_status, S.qp_iter, S.qp_fallback,
                f"{S.exec_time_ctl*1000:.2f}", f"{S.jitter_ctl*1000:.2f}", f"{cpu:.1f}", f"{S.mav_rx_latency*1000:.2f}",
            ]
            w.writerow(row)

# ======================= Main ========================================
def main():
    print("[RUN] URL:", MAVLINK_URL, " | MODE:", LATERAL_MODE.upper())
    print("[RUN] Controllers loaded from mpc_nav package.")
    m = connect_mavlink(MAVLINK_URL)
    S = Shared()
    th_rx = threading.Thread(target=state_reader, args=(m,S), daemon=True)
    th_ct = threading.Thread(target=ctl_worker,   args=(m,S), daemon=True)
    th_tx = threading.Thread(target=att_sender,   args=(m,S,TX_HZ), daemon=True)
    th_lg = threading.Thread(target=logger_thread, args=(S,CSV_PATH), daemon=True)
    th_rx.start(); th_ct.start(); th_tx.start(); th_lg.start()
    print(f"[RUN] Logging to: {CSV_PATH}")
    print("[RUN] FBWB + RC override CH1 (roll-only). Longitudinal by TECS on FC.")

    try:
        while True:
            time.sleep(1.0)
            with S.state_lock: st = NavState(**vars(S.state))
            with S.cmd_lock: u = float(S.cmd_roll)
            print(f"[STAT] fc={st.mode:>6s} | lat={S.lat_mode} phase={S.hybrid_phase} blend={S.blend:.2f} | "
                  f"RX={S.hz_rx:4.1f} CTL={S.hz_ctl:4.1f} TX={S.hz_tx:4.1f} | "
                  f"psi={math.degrees(st.psi):6.1f}° Va={st.Va:5.1f} Vg={st.Vg:5.1f} | "
                  f"rerr={S.rerr:.1f} echi={S.echi_deg:+5.1f}° | "
                  f"roll_cmd={math.degrees(u):+5.1f}° | "
                  f"qp:{S.qp_status} iters={S.qp_iter} fb={S.qp_fallback} |"
                  f"exec_time={S.exec_time_ctl*1000:.2f}ms jitter={S.jitter_ctl*1000:.2f}ms proc_cpu={S.cpu_percent:.1f}% mav_rx_latency={S.mav_rx_latency*1000:.2f}ms"
                )
    except KeyboardInterrupt:
        try: set_mode(m, "RTL")
        except Exception: pass
        print("\n[RUN] Stopping..."); S.stop.set(); time.sleep(0.3)

if __name__ == "__main__":
    main()

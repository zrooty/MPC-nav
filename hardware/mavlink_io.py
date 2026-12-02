"""MAVLink protocol, telemetry state, actuator mapping, and I/O worker threads.

Handles ArduPilot (FBWB + RC override CH1) and PX4 (ALTITUDE/OFFBOARD +
MANUAL_CONTROL) communication cleanly separated from the lateral guidance laws.
"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import Optional
from pymavlink import mavutil

from mpc_nav.geometry import wrap as _wrap
from . import driver_config as cfg

_PLANE_MODES = {
    0: "MANUAL", 1: "CIRCLE", 2: "STABILIZE", 5: "FBWA", 6: "FBWB",
    7: "CRUISE", 10: "AUTO", 11: "RTL", 12: "LOITER", 15: "GUIDED",
}
_PX4_MAIN_MODES = {
    1: "MANUAL", 2: "ALTCTL", 3: "POSCTL", 4: "AUTO",
    5: "ACRO", 6: "OFFBOARD", 7: "STABILIZED", 8: "RATTITUDE",
}
_PX4_SUB_MODES = {
    1: "READY", 2: "TAKEOFF", 3: "LOITER", 4: "MISSION", 5: "RTL", 6: "LAND",
}


# ======================= State container ==============================
@dataclass
class NavState:
    N: float = 0.0
    E: float = 0.0
    vN: float = 0.0
    vE: float = 0.0
    Vg: float = 0.0
    Va: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    rollspeed: float = 0.0
    psi: float = 0.0
    cog_deg: Optional[float] = None
    alt: float = 0.0
    vz: float = 0.0
    throttle: float = 0.0
    nav_pitch_deg: Optional[float] = None
    ts: float = 0.0
    mode: str = "UNKNOWN"
    wind_spd: float = float("nan")
    wind_dir_rad: float = float("nan")


# ======================= Encoding & mapping ===========================
def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> list[float]:
    cr = math.cos(roll * 0.5); sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5); sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5); sy = math.sin(yaw * 0.5)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def roll_deg_to_pwm_linear(roll_deg: float) -> int:
    """Linear map: -BANK_LIMIT_DEG..+BANK_LIMIT_DEG -> PWM_MIN..PWM_MAX."""
    roll_deg = max(-cfg.BANK_LIMIT_DEG, min(cfg.BANK_LIMIT_DEG, roll_deg))
    k = (cfg.PWM_MAX - cfg.PWM_TRIM) / max(1.0, cfg.BANK_LIMIT_DEG)
    pwm = int(round(cfg.PWM_TRIM + k * roll_deg))
    return min(cfg.PWM_MAX, max(cfg.PWM_MIN, pwm))


def roll_deg_to_manual_y(roll_deg: float) -> int:
    """Map -BANK_LIMIT_DEG..+BANK_LIMIT_DEG to -1000..1000 for MANUAL_CONTROL."""
    roll_deg = max(-cfg.BANK_LIMIT_DEG, min(cfg.BANK_LIMIT_DEG, roll_deg))
    val = int(round((roll_deg / max(1.0, cfg.BANK_LIMIT_DEG)) * 1000))
    return max(-1000, min(1000, val))


def decode_plane_mode(custom_mode: int) -> str:
    return _PLANE_MODES.get(int(custom_mode), f"MODE_{custom_mode}")


def decode_px4_mode(custom_mode: int) -> str:
    main_mode = (custom_mode >> 16) & 0xFF
    sub_mode = (custom_mode >> 24) & 0xFF
    m_name = _PX4_MAIN_MODES.get(main_mode, f"MAIN_{main_mode}")
    if main_mode == 4:  # AUTO
        s_name = _PX4_SUB_MODES.get(sub_mode, f"SUB_{sub_mode}")
        return f"AUTO_{s_name}"
    return m_name


# ======================= Connection & mode ============================
def connect_mavlink(url: str) -> mavutil.mavfile:
    dialect = "ardupilotmega" if cfg.AUTOPILOT_TYPE == "ardupilot" else "common"
    m = mavutil.mavlink_connection(url, autoreconnect=True, dialect=dialect)
    m.wait_heartbeat(timeout=30)
    print(f"[MAV] Heartbeat ok (sys={m.target_system} comp={m.target_component})")
    return m


def set_mode(m: mavutil.mavfile, name: str) -> None:
    if cfg.AUTOPILOT_TYPE == "px4":
        if name.upper() == "OFFBOARD":
            m.mav.command_long_send(
                m.target_system, m.target_component,
                mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                6, 0, 0, 0, 0, 0,
            )
        elif name.upper() == "ALTITUDE":
            m.mav.command_long_send(
                m.target_system, m.target_component,
                mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                2, 0, 0, 0, 0, 0,
            )
        else:
            print(f"[MAV] PX4 set_mode '{name}' not specifically implemented, skipping.")
        return

    try:
        m.set_mode_apm(name)
    except Exception:
        m.mav.command_long_send(
            m.target_system, m.target_component,
            mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            6 if name.upper() == "FBWB" else 0, 0, 0, 0, 0, 0,
        )
    print(f"[MAV] set_mode request: {name}")


# ======================= I/O worker threads ===========================
def state_reader(m: mavutil.mavfile, S) -> None:
    t0 = time.monotonic(); cnt = 0
    psi_lp = 0.0; psi_init = False; psi_ts = None
    while not S.stop.is_set():
        recv_t = time.time()
        msg = m.recv_match(blocking=True, timeout=0.3)
        if msg is None:
            continue
        cnt += 1; tnow = time.monotonic(); tname = msg.get_type()
        with S.state_lock:
            st = S.state
            if tname == "HEARTBEAT":
                try:
                    if cfg.AUTOPILOT_TYPE == "px4":
                        st.mode = decode_px4_mode(msg.custom_mode)
                    else:
                        st.mode = decode_plane_mode(msg.custom_mode)
                except Exception:
                    pass
                st.ts = tnow
            elif tname == "LOCAL_POSITION_NED":
                st.N = float(msg.x); st.E = float(msg.y)
                st.vN = float(msg.vx); st.vE = float(msg.vy)
                st.Vg = float(math.hypot(st.vN, st.vE))
                st.alt = float(-msg.z); st.vz = float(msg.vz); st.ts = tnow
            elif tname == "GLOBAL_POSITION_INT":
                try:
                    st.cog_deg = float(msg.hdg / 100.0) if msg.hdg != 65535 else st.cog_deg
                except Exception:
                    pass
                st.alt = float(msg.alt) / 1000.0; st.ts = tnow
            elif tname == "VFR_HUD":
                st.Va = float(msg.airspeed)
                try:
                    st.throttle = float(msg.throttle) / 100.0
                except Exception:
                    pass
                st.ts = tnow
            elif tname == "WIND":
                try:
                    st.wind_spd = float(getattr(msg, "speed", float("nan")))
                    st.wind_dir_rad = math.radians(float(getattr(msg, "direction", 0.0)))
                except Exception:
                    pass
            elif tname == "ATTITUDE":
                st.roll = float(msg.roll); st.pitch = float(msg.pitch); st.yaw = float(msg.yaw)
                st.rollspeed = float(getattr(msg, "rollspeed", 0.0)); st.ts = tnow
            elif tname == "NAV_CONTROLLER_OUTPUT":
                try:
                    st.nav_pitch_deg = float(msg.nav_pitch)
                except Exception:
                    pass
                st.ts = tnow

            # Ground-course (COG) low-pass estimate
            Vg_here = st.Vg if st.Vg else math.hypot(st.vN, st.vE)
            if Vg_here >= 0.5:
                psi_meas = math.atan2(st.vE, st.vN)
            elif st.cog_deg is not None:
                psi_meas = math.radians(st.cog_deg)
            else:
                psi_meas = st.yaw

            if not psi_init:
                psi_lp = psi_meas; psi_init = True; psi_ts = tnow
            dt = max(1e-3, (tnow - psi_ts) if psi_ts is not None else cfg.Ts)
            tau = 0.15
            alpha = 1.0 - math.exp(-dt / tau)
            psi_lp = _wrap(psi_lp + alpha * _wrap(psi_meas - psi_lp))
            psi_ts = tnow
            st.psi = psi_lp

        if (time.monotonic() - t0) >= 1.0:
            S.hz_rx = cnt / (time.monotonic() - t0); t0 = time.monotonic(); cnt = 0

        if hasattr(msg, "_timestamp"):
            S.mav_rx_latency = recv_t - msg._timestamp
        else:
            S.mav_rx_latency = 0.0


def att_sender(m: mavutil.mavfile, S, hz: float = cfg.TX_HZ) -> None:
    period = 1.0 / max(1e-3, hz)
    next_t = time.monotonic(); t0 = time.monotonic(); cnt = 0
    try:
        if cfg.AUTOPILOT_TYPE == "px4":
            set_mode(m, "ALTITUDE")
        else:
            set_mode(m, "FBWB")
    except Exception:
        pass
    while not S.stop.is_set():
        next_t += period; time.sleep(max(0.0, next_t - time.monotonic())); cnt += 1
        with S.cmd_lock:
            roll_cmd = float(S.cmd_roll)
        with S.state_lock:
            st = NavState(**vars(S.state))
        if (time.monotonic() - st.ts) > cfg.STALE_TIMEOUT:
            continue

        tx_on = getattr(S, "tx_enable", True)
        if cfg.AUTOPILOT_TYPE == "ardupilot":
            pwm1 = roll_deg_to_pwm_linear(math.degrees(roll_cmd)) if tx_on else 0
            m.mav.rc_channels_override_send(
                m.target_system, m.target_component,
                pwm1, 1500, 1500, 1500, 0, 0, 0, 0,
            )
        else:
            if not tx_on:
                continue
            roll_val = roll_deg_to_manual_y(math.degrees(roll_cmd))
            m.mav.manual_control_send(
                m.target_system,
                0,          # x (pitch)
                roll_val,   # y (roll)
                500,        # z (throttle, 0-1000)
                0,          # r (yaw)
                0,          # buttons
            )
        if (time.monotonic() - t0) >= 1.0:
            S.hz_tx = cnt / (time.monotonic() - t0); t0 = time.monotonic(); cnt = 0

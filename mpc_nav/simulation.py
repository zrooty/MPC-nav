"""Closed-loop simulation: builds controllers, runs the time loop, returns logs."""
from __future__ import annotations
import math
from typing import Any, Dict, Tuple
import numpy as np

from . import config
from .geometry import CirclePath, make_start_state, orbit_metrics
from .wind import DrydenTurbulence, wind_at
from .sensors import SensorNoise, StateFilter
from .dynamics import ActuatorModel, rk4_step_long
from .lateral_lqr import LateralLQR
from .tecs import TECSController
from .rl_tuner import RLWeightTuner
from .l1_loiter import L1Loiter
from .ltv_mpc import LTVMPC_OSQP, MPCWeights
from .pi_loiter import PILoiter
from .pid_loiter import PIDLoiter


# ----------------------------------------------------------------------
# Controller construction
# ----------------------------------------------------------------------
def build_controllers() -> Tuple[CirclePath, L1Loiter, L1Loiter, LTVMPC_OSQP,
                                 PILoiter, PIDLoiter, LateralLQR]:
    path = CirclePath(config.circle_C, config.circle_R, cw=config.cw)
    l1_dir = path.dir_sign
    l1_green = L1Loiter(config.L1_period, config.L1_damping, config.bank_limit_deg, l1_dir)
    l1_orange = L1Loiter(config.L1_period, config.L1_damping, config.bank_limit_deg, l1_dir)
    weights = MPCWeights(config.w_et, config.w_echi, config.w_mu,
                         config.w_u, config.w_et_T, config.w_echi_T)
    lateral_lqr = LateralLQR()
    extra_roll_delay = float(getattr(config, "tau_ail", 0.0)) + float(getattr(config, "cmd_delay_s", 0.0))
    mpc = LTVMPC_OSQP(
        Ts=config.Ts, N=config.N_horizon, Va_init=config.Va_ref, tau_mu=config.tau_mu,
        bank_limit_deg=config.bank_limit_deg, slew_limit_deg_s=config.slew_limit_deg_s,
        weights=weights, path=path,
        w_du=config.w_du, w_mu_Term=config.w_mu_Term,
        use_groundspeed_mu_ss=True, Va_nominal=config.Va_nominal,
        use_w_du_scaling=config.use_w_du_scaling,
        lateral_lqr=lateral_lqr, a_p_roll=config.a_p, b_p_roll=config.b_p,
        extra_roll_delay_s=extra_roll_delay,
    )
    pi = PILoiter(config.PI_Kp, config.PI_Ki, config.bank_limit_deg, l1_dir,
                  config.Ts, use_centripetal_ff=config.PI_centripetal_ff)
    pid = PIDLoiter(config.PID_Kp, config.PID_Ki, config.PID_Kd,
                    config.bank_limit_deg, l1_dir, config.Ts,
                    use_centripetal_ff=config.PID_centripetal_ff)
    return path, l1_green, l1_orange, mpc, pi, pid, lateral_lqr


# ----------------------------------------------------------------------
# Plant integration with sub-stepped LQR inner loop
# ----------------------------------------------------------------------
def _step_plant(x: np.ndarray, mu_ref: float, thr_cmd: float,
                lateral_lqr: LateralLQR, wk: Tuple[float, float],
                p_turb: float = 0.0,
                wind_dot: Tuple[float, float] = (0.0, 0.0),
                actuator: ActuatorModel | None = None,
                imu_noise: Tuple[float, ...] = (0.0, 0.0),
                theta_ref: float | None = None,
                wz: float = 0.0,
                wdz: float = 0.0) -> np.ndarray:
    """Advance the 7- or 11-state plant one outer step (config.Ts).

    Integrates the plant in ``config.inner_loop_substeps`` sub-steps,
    recomputing the roll (aileron) and pitch (elevator) LQR commands each
    sub-step and optionally applying command transport delay, first-order
    rate-limited servo lag, and AHRS/gyro measurement noise.
    """
    nsub = max(1, int(config.inner_loop_substeps))
    dt = config.Ts / nsub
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
            aileron_cmd = lateral_lqr.step(mu_eff, x[3] + dmu, x[4] + dp)
            elev_cmd = lateral_lqr.step_pitch(
                th_eff, x[9] + dth, x[10] + dq, gamma=x[8] + dgam
            )
            ail_actual = actuator.step_aileron(aileron_cmd, dt) if actuator is not None else aileron_cmd
            elev_actual = actuator.step_elevator(elev_cmd, dt) if actuator is not None else elev_cmd
            x = rk4_step_long(x, ail_actual, thr_eff, dt, wk,
                              config.m_aircraft, config.k_drag,
                              config.k_thrust, config.tau_thr,
                              p_turb=p_turb, wind_dot=wind_dot,
                              elevator_cmd=elev_actual, wz=wz, wdz=wdz)
        else:
            if actuator is not None:
                mu_eff, thr_eff = actuator.delay_commands(mu_ref, thr_cmd)
            else:
                mu_eff, thr_eff = mu_ref, thr_cmd
            aileron_cmd = lateral_lqr.step(mu_eff, x[3] + dmu, x[4] + dp)
            ail_actual = actuator.step_aileron(aileron_cmd, dt) if actuator is not None else aileron_cmd
            x = rk4_step_long(x, ail_actual, thr_eff, dt, wk,
                              config.m_aircraft, config.k_drag,
                              config.k_thrust, config.tau_thr,
                              p_turb=p_turb, wind_dot=wind_dot)
    return x


# ----------------------------------------------------------------------
# Throttle PI (anti-windup)
# ----------------------------------------------------------------------
def _throttle_step(V_actual: float, integ: float) -> Tuple[float, float]:
    err = config.Va_ref - V_actual
    integ_new = integ + err * config.Ts
    thr_cmd = float(np.clip(
        config.thr0 + config.Kp_thr * err + config.Ki_thr * integ_new,
        0.0, 1.0,
    ))
    # Conditional anti-windup: roll the integrator back when saturated
    if (thr_cmd == 0.0 and err < 0) or (thr_cmd == 1.0 and err > 0):
        integ_new -= err * config.Ts
    return thr_cmd, integ_new


# ----------------------------------------------------------------------
# Hybrid L1 ↔ MPC mode logic
# ----------------------------------------------------------------------
def _hybrid_update(x: np.ndarray, mode: str, ok_cnt: int, blend: float,
                   blend_rate: float,
                   wk: Tuple[float, float] = (0.0, 0.0)
                   ) -> Tuple[str, int, float, float, float]:
    """Advance the hybrid state machine. Returns (mode, ok_cnt, blend, rerr, echi)."""
    vgn = x[5] * math.cos(x[2]) + wk[0]
    vge = x[5] * math.sin(x[2]) + wk[1]
    chi_g = math.atan2(vge, vgn)
    _, rerr, _, echi = orbit_metrics(x[0], x[1], chi_g,
                                     config.circle_C, config.circle_R,
                                     ccw=(not config.cw))
    if mode == "CAPTURE_L1":
        cond_r = rerr < config.r_err_enter_frac * config.circle_R
        cond_ang = abs(np.degrees(echi)) < config.head_align_deg
        ok_cnt = ok_cnt + 1 if (cond_r and cond_ang) else max(0, ok_cnt - 1)
        if ok_cnt >= config.hold_enter_steps:
            mode = "MPC_TRACK"
    else:  # MPC_TRACK
        if (rerr > config.r_err_exit_frac * config.circle_R
                or abs(np.degrees(echi)) > config.head_exit_deg):
            mode = "CAPTURE_L1"
            ok_cnt = 0
    target = 1.0 if mode == "MPC_TRACK" else 0.0
    blend += blend_rate if target > blend else -blend_rate
    blend = float(np.clip(blend, 0.0, 1.0))
    return mode, ok_cnt, blend, rerr, float(echi)


# ----------------------------------------------------------------------
# Main simulation loop
# ----------------------------------------------------------------------
def simulate(path: CirclePath, l1_green: L1Loiter, l1_orange: L1Loiter,
             mpc: LTVMPC_OSQP, pi: PILoiter, pid: PIDLoiter,
             lateral_lqr: LateralLQR
             ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray],
                        Dict[str, np.ndarray], Dict[str, np.ndarray],
                        Dict[str, list], Dict[str, list]]:
    steps = int(config.T_end / config.Ts)

    log_keys = (
        "n", "e", "chi", "mu", "p", "V", "thr", "u_cmd",
        "h", "gamma", "theta", "q", "theta_cmd", "delta_a", "delta_e",
    )
    L1log = {k: [] for k in log_keys}
    MPClog = {k: [] for k in log_keys}
    PIlog = {k: [] for k in log_keys}
    PIDlog = {k: [] for k in log_keys}
    HYBlog = {"t": [], "mode": [], "blend": [], "rerr": [], "echi_deg": []}
    QPlog = {"iter": [], "obj": [], "status": []}

    x1 = make_start_state(config.start_pos, config.start_heading_type,
                          config.start_bank, config.Va_ref, config.thr0)
    x2 = x1.copy()
    x3 = x1.copy()
    x4 = x1.copy()
    u_prev = float(config.start_bank)
    u_prev2 = float(config.start_bank)
    tecs1 = TECSController(Ts=config.Ts)
    tecs2 = TECSController(Ts=config.Ts)
    tecs3 = TECSController(Ts=config.Ts)
    tecs4 = TECSController(Ts=config.Ts)

    mode = "CAPTURE_L1" if config.use_hybrid_l1_mpc else "MPC_TRACK"
    ok_cnt = 0
    blend = 0.0
    blend_rate = config.Ts / max(config.Ts, float(config.blend_seconds))

    turb = DrydenTurbulence.from_config()
    sensors = SensorNoise.from_config()
    use_sf = bool(getattr(config, "use_mpc_state_filter", True))
    l1_filter = StateFilter(Ts=config.Ts) if use_sf else None
    mpc_filter = StateFilter(Ts=config.Ts) if use_sf else None
    pid_filter = StateFilter(Ts=config.Ts) if use_sf else None
    rl_tuner = RLWeightTuner.from_config()
    act1 = ActuatorModel.from_config()
    act2 = ActuatorModel.from_config()
    act3 = ActuatorModel.from_config()
    act4 = ActuatorModel.from_config()
    alpha_w = 1.0 - math.exp(-config.Ts / max(config.Ts, float(getattr(config, "wind_est_tau", 1.5))))
    w_est1 = wind_at(0.0, state=x1)
    w_est2 = wind_at(0.0, state=x2)
    w_est3 = wind_at(0.0, state=x3)
    w_est4 = wind_at(0.0, state=x4)

    for k in range(steps):
        t = k * config.Ts
        ts = turb.step(config.Ts, config.Va_ref)
        wdot = (ts.wdn, ts.wde)
        ns = sensors.step(config.Ts)
        imu_n = (ns.dmu, ns.dp, ns.dgamma, ns.dtheta, ns.dq)

        wm1 = wind_at(t, state=x1)
        wm2 = wind_at(t, state=x2)
        wm3 = wind_at(t, state=x3)
        wm4 = wind_at(t, state=x4)

        wk1 = (wm1[0] + ts.wn, wm1[1] + ts.we)
        wk2 = (wm2[0] + ts.wn, wm2[1] + ts.we)
        wk3 = (wm3[0] + ts.wn, wm3[1] + ts.we)
        wk4 = (wm4[0] + ts.wn, wm4[1] + ts.we)

        if turb.enabled:
            # Realistic wind estimator lag: controllers see low-pass filtered wind,
            # while high-frequency Dryden gusts remain unmeasured disturbances.
            w_est1 = ((1.0 - alpha_w) * w_est1[0] + alpha_w * wk1[0],
                      (1.0 - alpha_w) * w_est1[1] + alpha_w * wk1[1])
            w_est2 = ((1.0 - alpha_w) * w_est2[0] + alpha_w * wk2[0],
                      (1.0 - alpha_w) * w_est2[1] + alpha_w * wk2[1])
            w_est3 = ((1.0 - alpha_w) * w_est3[0] + alpha_w * wk3[0],
                      (1.0 - alpha_w) * w_est3[1] + alpha_w * wk3[1])
            w_est4 = ((1.0 - alpha_w) * w_est4[0] + alpha_w * wk4[0],
                      (1.0 - alpha_w) * w_est4[1] + alpha_w * wk4[1])
            wc1, wc2, wc3, wc4 = w_est1, w_est2, w_est3, w_est4
        else:
            wc1, wc2, wc3, wc4 = wk1, wk2, wk3, wk4

        # ---- Measured states seen by outer controllers (paired noise across plants)
        x1_m = sensors.corrupt(x1, ns)
        x2_m = sensors.corrupt(x2, ns)
        x3_m = sensors.corrupt(x3, ns)
        x4_m = sensors.corrupt(x4, ns)

        # ---- Longitudinal TECS (altitude + airspeed -> throttle + pitch target)
        alt_ref = float(getattr(config, "alt_ref", 50.0))
        thr_cmd1, th_ref1 = tecs1.step(alt_ref, config.Va_ref, x1_m[7], x1_m[5], x1_m[8], x1_m[3])
        thr_cmd2, th_ref2 = tecs2.step(alt_ref, config.Va_ref, x2_m[7], x2_m[5], x2_m[8], x2_m[3])
        thr_cmd3, th_ref3 = tecs3.step(alt_ref, config.Va_ref, x3_m[7], x3_m[5], x3_m[8], x3_m[3])
        thr_cmd4, th_ref4 = tecs4.step(alt_ref, config.Va_ref, x4_m[7], x4_m[5], x4_m[8], x4_m[3])

        # Fair comparison: optionally run the same EKF-lite StateFilter on all controllers
        use_sf = bool(getattr(config, "use_mpc_state_filter", True))
        if mpc_filter is not None:
            x2_f, wdot_est = mpc_filter.update(x2_m, wc2)
        else:
            x2_f, wdot_est = x2_m, (0.0, 0.0)
        x1_f = l1_filter.update(x1_m, wc1)[0] if l1_filter is not None else x1_m
        x4_f = pid_filter.update(x4_m, wc4)[0] if pid_filter is not None else x4_m
        _ = use_sf

        # ---- Bank commands (using EKF-lite filtered states & wind estimate wc*)
        u1 = l1_green.command(x1_f, path, config.Va_ref, wc1)
        uL1_cap = l1_orange.command(x2_f, path, config.Va_ref, wc2)
        if rl_tuner is not None:
            w_et_r, w_echi_r, w_mu_r, w_du_r = rl_tuner.compute_weights(
                x2_f, path, wc2, wdot_est, u_prev, u_prev2, config.Ts, mpc.mu_max
            )
            mpc.set_weights(w_et_r, w_echi_r, w_mu_r, w_du_r)
        uMPC, qpinfo = mpc.step(x2_f[:mpc.nx], wc2, u_prev, V_meas=x2_f[5], wind_dot=wdot_est)
        u3 = pi.command(x3_m, path, config.Va_ref, wc3)
        u4 = pid.command(x4_f, path, config.Va_ref, wc4)

        QPlog["iter"].append(qpinfo.get("iter", np.nan))
        QPlog["obj"].append(qpinfo.get("obj", np.nan))
        QPlog["status"].append(qpinfo.get("status", ""))

        # ---- Hybrid L1 -> MPC
        if config.use_hybrid_l1_mpc:
            mode, ok_cnt, blend, rerr, echi = _hybrid_update(
                x2_m, mode, ok_cnt, blend, blend_rate, wc2)
            u2 = (1.0 - blend) * uL1_cap + blend * uMPC
        else:
            rerr = 0.0
            echi = 0.0
            u2 = uMPC

        if config.use_cmd_filter:
            u2_applied = (1.0 - config.alpha_cmd) * u_prev + config.alpha_cmd * u2
        else:
            u2_applied = u2

        # ---- 11-state 3D plant integration (roll+pitch LQR, aileron+elevator servos,
        #      command delay, 3D aero, and horizontal+vertical Dryden gusts)
        x1 = _step_plant(x1, u1, thr_cmd1, lateral_lqr, wk1, p_turb=ts.p,
                         wind_dot=wdot, actuator=act1, imu_noise=imu_n,
                         theta_ref=th_ref1, wz=ts.wz, wdz=ts.wdz)
        x2 = _step_plant(x2, u2_applied, thr_cmd2, lateral_lqr, wk2, p_turb=ts.p,
                         wind_dot=wdot, actuator=act2, imu_noise=imu_n,
                         theta_ref=th_ref2, wz=ts.wz, wdz=ts.wdz)
        x3 = _step_plant(x3, u3, thr_cmd3, lateral_lqr, wk3, p_turb=ts.p,
                         wind_dot=wdot, actuator=act3, imu_noise=imu_n,
                         theta_ref=th_ref3, wz=ts.wz, wdz=ts.wdz)
        x4 = _step_plant(x4, u4, thr_cmd4, lateral_lqr, wk4, p_turb=ts.p,
                         wind_dot=wdot, actuator=act4, imu_noise=imu_n,
                         theta_ref=th_ref4, wz=ts.wz, wdz=ts.wdz)

        # ---- Logging
        for log, xk, uk, thk, act in (
            (L1log, x1, u1, th_ref1, act1),
            (MPClog, x2, u2_applied, th_ref2, act2),
            (PIlog, x3, u3, th_ref3, act3),
            (PIDlog, x4, u4, th_ref4, act4),
        ):
            log["n"].append(xk[0]); log["e"].append(xk[1]); log["chi"].append(xk[2])
            log["mu"].append(xk[3]); log["p"].append(xk[4])
            log["V"].append(xk[5]); log["thr"].append(xk[6])
            log["u_cmd"].append(uk)
            log["h"].append(xk[7]); log["gamma"].append(xk[8])
            log["theta"].append(xk[9]); log["q"].append(xk[10])
            log["theta_cmd"].append(thk)
            log["delta_a"].append(act.delta_a); log["delta_e"].append(act.delta_e)
        HYBlog["t"].append(t)
        HYBlog["mode"].append(mode)
        HYBlog["blend"].append(blend)
        HYBlog["rerr"].append(rerr)
        HYBlog["echi_deg"].append(float(np.degrees(echi)))

        u_prev2 = u_prev
        u_prev = u2_applied

    # list → np.array
    for log in (L1log, MPClog, PIlog, PIDlog):
        for key in log:
            log[key] = np.array(log[key])
    return L1log, MPClog, PIlog, PIDlog, HYBlog, QPlog

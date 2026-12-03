"""All tunable simulation parameters in one place.

Grouped by subsystem. Values preserved verbatim from the original MPC_v3.py.
"""

# ----------------------- Simulation ----------------------------------
Ts          = 0.10          # [s] outer control / sim step
inner_loop_substeps = 5     # plant roll inner loop sub-steps per Ts (dt=Ts/5=0.02s).
                            # The LQR closed-loop roll pole (~-49 rad/s) is unstable
                            # if sampled at Ts=0.1 (|s*dt|~5); sub-stepping makes the
                            # inner loop track the commanded bank without bias/ripple.
T_end       = 150.0         # [s] total sim time
Va_ref      = 21.0          # [m/s] desired airspeed reference
tau_mu      = 0.25          # [s] effective roll time constant of LQR closed-loop
                            #     (LQR dominant pole ≈ -4 rad/s → τ=0.25s, vs LOES 0.6s)

# --------------- Longitudinal (3D aero, altitude, TECS) --------------
m_aircraft     = 1.2        # [kg] mass (weight W = 11.77 N)
rho_air        = 1.225      # [kg/m^3] sea-level air density
wing_area      = 0.25       # [m^2] wing reference area S (b=1.4m -> AR=7.84)
oswald_e       = 0.80       # [-] Oswald span efficiency factor
CL0            = 0.08       # [-] zero-AoA lift coefficient
CL_alpha       = 4.5        # [1/rad] lift-curve slope
alpha_stall_deg = 14.0      # [deg] aerodynamic stall AoA (CL_max ~ 1.18)
k_drag         = 0.005      # [N/(m/s)^2] parasitic drag 0.5*rho*S*CD0 (CD0~0.0327).
k_drag_induced = 46.0       # [N*(m/s)^2] 2D induced drag W^2/(0.5*rho*S*pi*e*AR)
                            #     (matches 3D CL^2/(pi*e*AR) at level trim).
k_thrust       = 9.0        # [N] static max thrust at V=0 (T/W = 0.76 for 1.2 kg fixed-wing UAV).
v_prop_max     = 45.0       # [m/s] propeller zero-thrust pitch speed: T = k_thrust*thr*(1 - V/v_prop_max).
                            #     At Va=21 m/s: T_max=4.80 N, D=2.31 N (L/D~5.1), trim thr=0.481,
                            #     full-throttle level top speed ~26.8 m/s. Set 0.0 for static thrust.
v_stall_level  = 8.0        # [m/s] 1g level-flight stall speed (CL_max~1.2, S~0.25 m^2);
                            #     in a bank turn V_stall(mu) = v_stall_level / sqrt(cos(mu)).
tau_thr        = 0.30       # [s] throttle first-order time constant
thr0           = 0.481      # [-] initial cruise trim throttle for Va_ref=21
Kp_thr         = 0.28       # [-] legacy 2D PI throttle Kp
Ki_thr         = 0.10       # [-] legacy 2D PI throttle Ki

# --------------- Altitude & TECS controller --------------------------
alt_ref         = 50.0      # [m] target cruise altitude (matches Dryden altitude_m)
start_alt       = 50.0      # [m] initial altitude
pitch_limit_deg = 20.0      # [deg] outer-loop pitch command limit
tecs_tau_h      = 2.5       # [s] altitude demand time constant
tecs_tau_v      = 2.5       # [s] airspeed demand time constant
tecs_spd_weight = 1.0       # [-] ArduPilot TECS_SPDWEIGHT (0=alt only, 1=balanced, 2=spd only)
tecs_hdot_max   = 3.5       # [m/s] max climb / sink rate demand
tecs_vdot_max   = 3.0       # [m/s^2] max airspeed acceleration demand
tecs_Kt_p       = 1.00      # [-] TECS total-energy proportional gain -> throttle
tecs_Kt_i       = 0.35      # [1/s] TECS total-energy integral gain -> throttle
tecs_Kb_p       = 0.50      # [-] TECS energy-balance proportional gain -> pitch
tecs_Kb_i       = 0.20      # [1/s] TECS energy-balance integral gain -> pitch

# --------------- Roll / Pitch dynamics & actuator realism ------------
a_p                       = -4.5   # [1/s] nominal roll damping at Va_ref (scales ~ V/Va_ref)
b_p                       = 18.0   # [1/s^2] nominal aileron authority at Va_ref (scales ~ (V/Va_ref)^2)
aileron_limit_deg         = 25.0   # [deg] max aileron deflection
a_q                       = -3.5   # [1/s] nominal pitch damping M_q at Va_ref (scales ~ V/Va_ref)
a_alpha                   = -12.0  # [1/s^2] nominal pitch static stability M_alpha at Va_ref (scales ~ (V/Va_ref)^2)
b_q                       = 18.0   # [1/s^2] nominal elevator authority M_de at Va_ref (+de = pitch-up)
elevator_limit_deg        = 25.0   # [deg] max elevator deflection
use_dynamic_pressure_roll = True   # scale roll & pitch aero derivatives with airspeed
tau_ail                   = 0.04   # [s] first-order aileron servo lag (0.0 disables)
aileron_slew_deg_s        = 350.0  # [deg/s] physical aileron servo slew rate (0.0 disables)
tau_elev                  = 0.04   # [s] first-order elevator servo lag (0.0 disables)
elevator_slew_deg_s       = 350.0  # [deg/s] physical elevator servo slew rate (0.0 disables)
cmd_delay_s               = 0.04   # [s] outer-loop transport / EKF command latency (0.0 disables)

# --------------- Wind model ------------------------------------------
wind_mode      = "constant"   # "constant" | "rotating" | "gust" | "randomwalk" | "custom"
wind_mean      = (4.0, 0.0)
wind_max       = 5.0

wind_rot_deg_s = 2.0          # rotating mode: deg/s, +CCW

gust_amp       = 2.5          # gust: m/s amplitude
gust_T         = 17.0         # gust: period [s]

rw_sigma_deg_s = 15.0         # randomwalk (deterministic for reproducibility)
rw_sigma_mps_s = 0.8

# --------------- Dryden turbulence (MIL-F-8785C) ---------------------
turbulence_level      = "light"  # "none" | "light" | "moderate" | "severe"
turbulence_altitude_m = 50.0     # [m] low-altitude scale length reference
turbulence_wingspan_m = 1.4      # [m] wingspan for roll-rate turbulence H_p(s)
turbulence_seed       = 42       # deterministic seed for paired controller runs
wind_est_tau          = 1.5      # [s] LPF time constant for controller wind estimate
                                 #     when turbulence is active (unmeasured HF gusts)

# --------------- Sensor measurement noise (GPS / AHRS / Pitot) -------
sensor_noise_level    = "realistic"  # "none" | "low" | "realistic"
sensor_noise_seed     = 101          # deterministic seed for paired controller runs
gps_corr_tau          = 1.0          # [s] AR(1) correlation time constant for GPS position noise

# --------------- Loiter path -----------------------------------------
circle_C = (0.0, 0.0)         # center (North, East)
circle_R = 90.0               # [m] radius
cw       = True               # True: clockwise, False: counterclockwise

# --------------- Initial condition -----------------------------------
start_pos          = (-120.0, 100.0)   # [m] (North, East)
start_heading_type = "to_center"       # "to_center" | "east" | "north" | angle_rad
start_bank         = 0.0               # [rad]

# --------------- Bank limits & slew ----------------------------------
bank_limit_deg   = 45.0       # [deg] ArduPilot fixed-wing standard (~1.41g level turn)
slew_limit_deg_s = 30.0       # [deg/s] realistic fixed-wing bank-rate limit (0->45 deg in 1.5 s)

# --------------- L1 parameters ---------------------------------------
# Tuned via scripts/tune_l1.py sweep (T x zeta, 10–20 x 0.65–0.85):
# T=12.0, z=0.80 minimises RMS (6.61 m vs 7.09 m baseline) and steady-state
# error (-20%) at the cost of only +1.1 deg/s bank-rate roughness.
# Shorter lookahead L1_dist=(1/pi)*0.80*12*21=64m (71%R vs 96%R at T=17)
# improves constant-wind rejection without becoming too aggressive.
L1_period  = 13.0
L1_damping = 0.80

# --------------- PI loiter baseline ----------------------------------
# phi_cmd = sign_dir * (phi_ff + Kp*e_r + Ki*∫e_r dt), e_r = rho - R [m]
# NOTE: this pure-PI baseline is intentionally naive and is UNSTABLE for the
# loiter task (no cross-track-rate damping → underdamped double-integrator;
# heading-blind → no capture). See mpc_nav/pi_loiter.py and
# .docs/pi_baseline_notes.md. Kept as a documented negative baseline.
PI_Kp            = 0.020      # [rad/m]   proportional on radial error
PI_Ki            = 0.003      # [rad/(m·s)] integral on radial error
PI_centripetal_ff = True      # add atan(Vg²/(g·R)) steady-state bank feed-forward

# --------------- PID loiter baseline (functional) --------------------
# phi_cmd = sign_dir * (phi_ff + Kp*e_r + Kd*rdot + Ki*∫e_r dt)
# rdot = radial velocity (Ahat·v_g); the Kd term is the cross-track-rate
# damping that the pure PI lacks (analogue of L1's Kv). This baseline holds
# the circle. See .docs/pi_baseline_notes.md.
PID_Kp            = 0.040     # [rad/m]       swept best: Kp=0.025, Kd=0.10, Ki=0.0
PID_Kd            = 0.150     # [rad/(m/s)]  damping on radial velocity
PID_Ki            = 0.001     # [rad/(m·s)]  Ki=0 wins: centripetal FF handles SS offset
PID_centripetal_ff = True

# --------------- LTV-MPC weights -------------------------------------
w_et     = 3.0
w_echi   = 4.0
w_mu     = 0.25
w_u      = 1.0
w_et_T   = 2.0
w_echi_T = 3.0

# --------------- LTV-MPC horizon & smoothing -------------------------
N_horizon      = 40           # steps (4.0s lookahead). At Va=21 m/s, N=15 (1.5s,
                              # ~31m path) is too short to plan the turn-in to an
                              # R=90m orbit -> capture overshoots to ~96m (RMS 23m).
                              # N=40 (~84m lookahead, ~radius-scale) removes the
                              # overshoot: MAX=63.6m=initial error, RMS 6.7m (beats
                              # L1 7.1 / PID 6.8). Knee of the N-sweep; see
                              # .docs/mpc_retune_va21.md.
w_du           = 300.0        # weight on Δu (control-rate penalty). Was 40, which
                              # under-penalised slew: MPC bank-rate RMS was 28.6 deg/s
                              # (~2x rougher than L1/PID) and chattered in steady state.
                              # w_du=300 cuts bank-rate RMS to 17.9 deg/s (near PID's
                              # 15.6) with NO tracking cost (RMS 6.66->6.60). See
                              # .docs/mpc_retune_va21.md sec.9.
w_mu_Term      = 4.0          # terminal penalty on (mu_N - mu_ss)^2
use_cmd_filter = False        # keep False to assess controller behaviour
alpha_cmd      = 0.30

# --------------- Speed-aware Δu scaling & RL weight tuner ------------
use_w_du_scaling     = False
Va_nominal           = Va_ref
use_mpc_state_filter = True    # EKF-lite kinematic state filter + wind-rate est before MPC
use_rl_mpc_tuner     = True    # online RL MLP policy adapts (w_et, w_echi, w_mu, w_du)
rl_policy_path       = ""      # empty -> built-in mpc_nav/weights/rl_mpc_policy.json

# --------------- Hybrid L1 → MPC (orange) ----------------------------
use_hybrid_l1_mpc = False
r_err_enter_frac  = 0.35      # |ρ - R| < 35%R → eligible to enter MPC
head_align_deg    = 45.0      # |χ - χ_tangent| < 45°
hold_enter_steps  = 10        # keep above conditions ~1 s (if Ts=0.1)
r_err_exit_frac   = 0.90
head_exit_deg     = 80.0
blend_seconds     = 1.0

# --------------- Plot / animation settings ---------------------------
make_animation   = True
anim_every_kstep = 2          # initial subsampling factor (may be auto-adjusted)
plane_size_m     = 12.0
anim_duration_s  = 20
save_gif         = True
save_mp4         = False
show_planes      = False
alpha_circle     = 0.50
alpha_trails     = 0.75
alpha_quiver     = 0.80

"""User-editable parameters for the MAVLink / SITL lateral guidance driver.

Imported and re-exported by :mod:`hardware.mavlink_driver` so scripts such as
``scripts/sitl_auto_eval.py`` and ``scripts/sitl_tune.py`` can read or override
parameters on ``hardware.mavlink_driver`` directly.
"""
from __future__ import annotations
import datetime as _dt

# MAVLink
# ArduPilot SITL exposes MAVLink on tcp:127.0.0.1:5760 by default (sim_vehicle.py),
# or add `--out=udp:127.0.0.1:14550` and connect to "udp:127.0.0.1:14550".
# PX4 SITL offboard default was udp:0.0.0.0:14540.
MAVLINK_URL = "udp:172.24.32.1:14550"   # ArduPilot SITL (was udp:0.0.0.0:14540 for PX4)
# Autopilot type: "ardupilot" | "px4"
AUTOPILOT_TYPE = "ardupilot"

# Mode: "l1" (capture), "mpc" (tracker), "pi" (naive radial PI — DIVERGENT baseline),
#       "pid" (radial PI + rdot damping — functional classical baseline),
#       "blend" (L1->MPC with gating+easing)
LATERAL_MODE = "blend"

# Timing
Ts = 0.10           # outer-guidance step [s] (10 Hz)
TX_HZ = 15.0        # RC override send rate [Hz]
STALE_TIMEOUT = 0.7 # state freshness guard [s]

# Path (circle) — used by both L1 & MPC (standard NED: CW = +right bank)
LOITER_C = (0.0, 0.0)   # (N, E) [m]
LOITER_R = 180.0        # [m]
LOITER_CW = True        # True: clockwise (+right bank), False: CCW (-left bank)

# L1 settings
L1_PERIOD = 13.0        # [s]
L1_DAMPING = 0.80       # [-]
BANK_LIMIT_DEG = 50.0   # [deg] bank limit seen by both L1 & MPC

# MPC model & solver settings
MPC_TAU_MU = 0.45       # [s] effective roll closed-loop time constant of autopilot (FBWB)
MPC_HORIZON = 40        # steps
MPC_SLEW_DEG_S = 9.0    # [deg/s] Δu/Δt limit inside MPC
MPC_USE_GS_FOR_MUss = False
MPC_W_ET = 2.0          # stage weight on cross-track radius error e_t
MPC_W_ECHI = 1.0        # stage weight on heading-to-tangent error e_chi
MPC_W_MU = 10.0         # stage weight on (mu - mu_ss)
MPC_W_U = 3.0           # stage weight on (u - mu_ss)
MPC_W_ET_T = 2.0        # terminal weights
MPC_W_ECHI_T = 1.0
MPC_W_DU = 200.0        # rate penalty on Δu
MPC_W_MU_TERM = 1.0     # terminal penalty on (mu_N - mu_ss)^2
MPC_VA_INIT = 22.0      # [m/s] initial speed used for linearization
MPC_VA_MIN_MAX = (6.0, 30.0)
MPC_VA_LP_TAU = 1.0     # [s] low-pass on measured Va used by MPC
MPC_USE_W_DU_SCALING = True
MPC_VA_NOMINAL = 22.0   # [m/s] for scaling (if enabled)

# PI / PID baseline settings (classical radial controllers, bank-angle output)
# phi_cmd = sign_dir * (phi_ff + Kp*e_r [+ Kd*rdot] [+ Ki*int e_r]),  e_r = rho - R.
PI_KP = 0.020           # [rad/m]
PI_KI = 0.003           # [rad/(m·s)]
PI_FF = True            # centripetal steady-state bank feed-forward

PID_KP = 0.030          # [rad/m]
PID_KI = 0.002          # [rad/(m·s)]
PID_KD = 0.100          # [rad/(m/s)]  radial-velocity damping
PID_FF = True

# Command shaping
MAX_BANK_DEG = BANK_LIMIT_DEG  # clamp for RC mapping

# Wind usage
USE_WIND_FEED = True    # feed estimated wind to MPC when airspeed is valid

# Hybrid gating (only when LATERAL_MODE == "blend")
BLEND_SECONDS = 15.0
R_ERR_ENTER_FRAC = 0.25
HEAD_ALIGN_DEG = 45.0
HOLD_ENTER_STEPS = 8
R_ERR_EXIT_FRAC = 0.90
HEAD_EXIT_DEG = 80.0

# MPC-only capture assist (optional; helps when far/heading off)
ASSIST_IN_MPC = False
ASSIST_MAX_BLEND = 0.45
ASSIST_RERR_START = 0.25
ASSIST_HEAD_START_DEG = 35.0
ASSIST_BOOTSTRAP_STEPS = 20

L1_BIAS_GAIN = 0.15

# Zig-Zag Killer: MPC feedforward warm-start
FF_ENABLE = True
FF_ALPHA = 0.35
FF_R_BIAS = 0.25
FF_HYST_DEG = 7.0

# Optional adaptive slew near tangent
SLEW_NEAR_ECHI_DEG = 5.0
SLEW_BANK_DPS_NEAR = 5.0

# RC mapping
PWM_TRIM = 1500
PWM_MIN = 1000
PWM_MAX = 2000

# Logging
RUN_TAG = _dt.datetime.now().strftime("logs/logs_run_%Y%m%d-%H%M%S")
CSV_PATH = f"{RUN_TAG}/mavlink_driver_allparams_{RUN_TAG}.csv"

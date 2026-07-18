#!/usr/bin/env python3
"""Controller compute benchmark: memory, exec time, jitter, CPU, MAVLink latency.

Replicates the exact ctl_worker parameters from hardware/mavlink_driver.py and
drives 1500 steps per controller (MPC / L1 / PID) on a steady-state orbit,
matching SITL conditions (PLOT_LAST_SAMPLES = 1500 in sitl_auto_eval.py).
Memory (tracemalloc/RSS) is tracked for MPC only; L1/PID allocations are trivial.

Run from repo root:
    python scripts/bench_mpc_memory.py
    python scripts/bench_mpc_memory.py --mavlink udp:172.24.32.1:14550   # + link latency (SITL up)

Output is printed to the terminal AND saved to logs/bench_mpc_memory_<timestamp>.txt.
"""
import os, sys, math, tracemalloc, time, datetime as _dt
import numpy as np
import psutil

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# ponytail: always-on file logging via stdout tee, no --no-log flag; add one if
# a run ever needs to suppress the file.
_LOG_PATH = os.path.join(_REPO_ROOT, "logs",
                          f"bench_mpc_memory_{_dt.datetime.now():%Y%m%d-%H%M%S}.txt")
os.makedirs(os.path.dirname(_LOG_PATH), exist_ok=True)
_log_f = open(_LOG_PATH, "w", encoding="utf-8")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


sys.stdout = _Tee(sys.__stdout__, _log_f)

from mpc_nav.geometry import CirclePath
from mpc_nav.l1_loiter import L1Loiter
from mpc_nav.ltv_mpc import LTVMPC_OSQP, MPCWeights
from mpc_nav.pid_loiter import PIDLoiter

# ── same as mavlink_driver.py ──────────────────────────────────────────────
N_STEPS   = 1500
Ts        = 0.10
LOITER_C  = (0.0, 0.0)
LOITER_R  = 180.0
LOITER_CW = False
Va        = 22.0

W = MPCWeights(w_et=2.0, w_echi=1.0, w_mu=10.0, w_u=3.0, w_et_T=2.0, w_echi_T=1.0)
path = CirclePath(LOITER_C, LOITER_R, cw=LOITER_CW)
mpc = LTVMPC_OSQP(
    Ts=Ts, N=40, Va_init=Va, tau_mu=0.45,
    bank_limit_deg=50.0, slew_limit_deg_s=9.0,
    weights=W, path=path, w_du=200.0, w_mu_Term=1.0,
    use_groundspeed_mu_ss=False,
    Va_min=6.0, Va_max=30.0, Va_lp_tau=1.0, Va_nominal=Va,
    use_w_du_scaling=True,
)
sign_dir = -1 if LOITER_CW else +1
l1  = L1Loiter(13.0, 0.80, 50.0, sign_dir)                       # L1_PERIOD/L1_DAMPING
pid = PIDLoiter(0.030, 0.002, 0.100, 50.0, sign_dir, Ts,          # PID_KP/KI/KD
                use_centripetal_ff=True)
# ──────────────────────────────────────────────────────────────────────────

omega    = Va / LOITER_R                                  # orbital rate [rad/s]
mu_ss    = sign_dir * math.atan(Va**2 / (9.81 * LOITER_R))  # steady bank
wind     = (0.0, 0.0)     # calm; set non-zero to test wind feed


def _x7(theta, u_prev):
    return np.array([LOITER_R * math.cos(theta), LOITER_R * math.sin(theta),
                     theta + sign_dir * math.pi / 2,   # tangent course CCW/CW
                     u_prev, 0.0, Va, 0.5], float)


def bench(step_fn):
    """Time N_STEPS steady-orbit calls of step_fn(x7, u_prev) -> mu_cmd."""
    u_prev, theta = mu_ss, 0.0
    ms = np.empty(N_STEPS)
    for i in range(N_STEPS):
        x7 = _x7(theta, u_prev)
        t0 = time.perf_counter()
        u_prev = step_fn(x7, u_prev)
        ms[i] = (time.perf_counter() - t0) * 1e3
        theta += sign_dir * omega * Ts
    return ms


PACED_STEPS = 200   # paced run length per controller (20 s at 10 Hz)


def paced(step_fn, n=PACED_STEPS):
    """Run the controller in a real Ts-paced loop (like ctl_worker) and
    measure loop jitter (dt - Ts) and process CPU utilization."""
    u_prev, theta = mu_ss, 0.0
    jit = np.empty(n - 1)
    next_t = time.perf_counter()
    cpu0 = proc.cpu_times()
    wall0 = time.perf_counter()
    last = None
    for i in range(n):
        next_t += Ts
        time.sleep(max(0.0, next_t - time.perf_counter()))
        now = time.perf_counter()
        if last is not None:
            jit[i - 1] = ((now - last) - Ts) * 1e3
        last = now
        u_prev = step_fn(_x7(theta, u_prev), u_prev)
        theta += sign_dir * omega * Ts
    cpu1 = proc.cpu_times()
    wall = time.perf_counter() - wall0
    cpu_pct = ((cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)) / wall * 100.0
    return jit, cpu_pct


def mavlink_latency(url, n=50):
    """One-way MAVLink latency via TIMESYNC roundtrip (RTT/2). Needs live SITL."""
    from pymavlink import mavutil
    try:
        m = mavutil.mavlink_connection(url)
    except Exception as exc:
        # socket/bind/URL-parse errors land here, e.g. bad "udp:host:port"
        # syntax or a port already in use (udpin: server mode).
        raise ConnectionError(f"couldn't open '{url}': {exc}") from exc
    if m.wait_heartbeat(timeout=5) is None:
        # connection object was created fine, but no MAVLink heartbeat showed
        # up in 5s: UDP is connectionless, so this (not the open() call above)
        # is where a wrong IP/port, closed firewall, or SITL-not-running shows up.
        raise TimeoutError(f"no heartbeat from '{url}' within 5s "
                            f"(check IP/port, SITL running, firewall/UDP reachability)")
    lat = []
    for _ in range(n):
        t0 = time.perf_counter()
        ts1 = int(t0 * 1e9)
        m.mav.timesync_send(0, ts1)
        deadline = t0 + 1.0
        while time.perf_counter() < deadline:
            msg = m.recv_match(type="TIMESYNC", blocking=True, timeout=0.2)
            if msg is not None and msg.ts1 == ts1 and msg.tc1 != 0:
                lat.append((time.perf_counter() - t0) * 1e3 / 2.0)
                break
        time.sleep(0.02)
    m.close()
    return np.array(lat)


proc = psutil.Process(os.getpid())

step_mpc = lambda x, u: mpc.step(x[:4], wind, u, V_meas=Va)[0]
step_l1  = lambda x, u: l1.command(x, path, Va, wind)
step_pid = lambda x, u: pid.command(x, path, Va, wind)

# — timing sweeps FIRST, without tracemalloc (it inflates solve time ~2x) —
call_ms = bench(step_mpc)
l1_ms   = bench(step_l1)
pid_ms  = bench(step_pid)

# — memory sweep (MPC only; timing of this run is discarded) —
rss_before = proc.memory_info().rss
tracemalloc.start()
snap_pre = tracemalloc.take_snapshot()
bench(step_mpc)
snap_post = tracemalloc.take_snapshot()
current_b, peak_b = tracemalloc.get_traced_memory()
tracemalloc.stop()
rss_after = proc.memory_info().rss
top = snap_post.compare_to(snap_pre, "lineno")

# — paced 10 Hz loop: jitter + CPU utilization per controller —
proc.cpu_percent(interval=None)   # prime the meter
paced_res = {name: paced(fn) for name, fn in
             [("MPC", step_mpc), ("L1", step_l1), ("PID", step_pid)]}

# — optional MAVLink latency (pass --mavlink <url> with SITL running) —
mav_lat = None
if "--mavlink" in sys.argv:
    url = sys.argv[sys.argv.index("--mavlink") + 1]
    try:
        mav_lat = mavlink_latency(url)
    except Exception as exc:
        mav_lat = exc


def _stats(name, ms):
    print(f"    {name:<4}  mean {ms.mean():7.3f}   median {np.median(ms):7.3f}"
          f"   p95 {np.percentile(ms, 95):7.3f}   max {ms.max():7.3f} ms")

print()
print("=" * 56)
print(f"  MPC Memory Benchmark  — {N_STEPS} calls, N=40, 4-state, R={LOITER_R:.0f}m")
print("=" * 56)
print(f"  tracemalloc peak     : {peak_b/1024:.1f} KB")
print(f"  tracemalloc net      : {current_b/1024:.1f} KB")
print(f"  RSS delta (calls)    : {(rss_after-rss_before)/1024:.1f} KB")
print(f"  RSS total after init : {rss_after/1024/1024:.1f} MB")
print()
print(f"  Solve time per call  (Ts budget = {Ts*1000:.0f} ms):")
_stats("MPC", call_ms)
_stats("L1",  l1_ms)
_stats("PID", pid_ms)
print(f"    MPC headroom: {Ts*1000-call_ms.mean():.1f} ms (mean)")
print()
print(f"  Paced 10 Hz loop ({PACED_STEPS} steps): jitter (dt-Ts) + CPU:")
for name, (jit, cpu_pct) in paced_res.items():
    print(f"    {name:<4}  jitter mean {jit.mean():7.3f}   std {jit.std():6.3f}"
          f"   p95 {np.percentile(jit, 95):7.3f}   max {jit.max():7.3f} ms"
          f"   cpu {cpu_pct:5.1f}%")
print()
if mav_lat is None:
    print("  MAVLink latency      : skipped (run with --mavlink <url>, SITL up)")
elif isinstance(mav_lat, Exception):
    print(f"  MAVLink latency      : FAILED ({mav_lat})")
elif len(mav_lat) == 0:
    print("  MAVLink latency      : no TIMESYNC replies (autopilot may not echo)")
else:
    print(f"  MAVLink latency (RTT/2, n={len(mav_lat)}):")
    print(f"    mean {mav_lat.mean():.2f}   median {np.median(mav_lat):.2f}"
          f"   p95 {np.percentile(mav_lat, 95):.2f}   max {mav_lat.max():.2f} ms")
print()
print("  Top tracemalloc delta (by file):")
for s in top[:6]:
    if s.size_diff > 0:
        print(f"    +{s.size_diff/1024:6.1f} KB  {s.traceback[0]}")
print("=" * 56)
print(f"  Log saved to: {_LOG_PATH}")
sys.stdout = sys.__stdout__   # restore before closing so shutdown flush doesn't hit a closed file
_log_f.close()

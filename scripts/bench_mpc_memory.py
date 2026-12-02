#!/usr/bin/env python3
"""Controller compute benchmark: memory, exec time, jitter, CPU, MAVLink latency.

Replicates the exact ctl_worker parameters from hardware/mavlink_driver.py and
drives 1500 steps per controller (MPC / L1 / PID) on a steady-state orbit,
matching SITL conditions (PLOT_LAST_SAMPLES = 1500 in sitl_auto_eval.py).
Memory (tracemalloc/RSS) is tracked for MPC only; L1/PID allocations are trivial.

The timing sweep and paced loop repeat --repeats times (independent trials) so
the report includes run-to-run std, not just within-run percentiles — a single
run can't back a reproducibility claim.

Run from repo root:
    python scripts/bench_mpc_memory.py
    python scripts/bench_mpc_memory.py --repeats 5
    python scripts/bench_mpc_memory.py --mavlink udp:172.24.32.1:14550   # + link latency (SITL up)

Runtime scales with --repeats: each repeat re-runs the 1500-call timing sweep
(dominated by MPC's solve time) plus a 60 s real-time-paced loop (20 s x 3
controllers). On a Jetson Nano, expect ~2-3 min per repeat.

Output is a Markdown report, printed to the terminal AND saved to
logs/bench_mpc_memory_<timestamp>.md.
"""
import os, sys, math, tracemalloc, time, datetime as _dt, platform, statistics, subprocess
import numpy as np
import psutil

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mpc_nav.geometry import CirclePath
from mpc_nav.l1_loiter import L1Loiter
from mpc_nav.ltv_mpc import LTVMPC_OSQP, MPCWeights
from mpc_nav.pid_loiter import PIDLoiter


def _arg(flag, default, cast=str):
    if flag in sys.argv:
        return cast(sys.argv[sys.argv.index(flag) + 1])
    return default


REPEATS = _arg("--repeats", 3, int)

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
sign_dir = +1 if LOITER_CW else -1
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


def _nvpmodel():
    """Best-effort Jetson power-mode read; harmless no-op on non-Jetson hosts."""
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=3)
        return out.stdout.strip().replace("\n", "; ") if out.returncode == 0 else "n/a"
    except Exception:
        return "n/a (not Jetson or nvpmodel unavailable)"


DEVICE_INFO = {
    "Host": platform.node(),
    "Platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
    "Python": platform.python_version(),
    "CPU cores": psutil.cpu_count(logical=True),
    "Power mode (nvpmodel)": _nvpmodel(),
}

proc = psutil.Process(os.getpid())

step_mpc = lambda x, u: mpc.step(x[:4], wind, u, V_meas=Va)[0]
step_l1  = lambda x, u: l1.command(x, path, Va, wind)
step_pid = lambda x, u: pid.command(x, path, Va, wind)
STEP_FNS = [("MPC", step_mpc), ("L1", step_l1), ("PID", step_pid)]

# — timing sweep + paced loop, repeated REPEATS times (independent trials) —
timing_runs = {name: [] for name, _ in STEP_FNS}   # per repeat: array of N_STEPS samples
paced_runs  = {name: [] for name, _ in STEP_FNS}    # per repeat: (jitter array, cpu_pct)

for r in range(REPEATS):
    print(f"[run {r + 1}/{REPEATS}] timing sweep ({N_STEPS} calls x {len(STEP_FNS)} controllers)...")
    for name, fn in STEP_FNS:
        timing_runs[name].append(bench(fn))
    print(f"[run {r + 1}/{REPEATS}] paced 10 Hz loop ({PACED_STEPS} steps x {len(STEP_FNS)} controllers)...")
    for name, fn in STEP_FNS:
        paced_runs[name].append(paced(fn))

# — memory sweep (MPC only, single pass — footprint is deterministic, not repeated) —
rss_before = proc.memory_info().rss
tracemalloc.start()
snap_pre = tracemalloc.take_snapshot()
bench(step_mpc)
snap_post = tracemalloc.take_snapshot()
current_b, peak_b = tracemalloc.get_traced_memory()
tracemalloc.stop()
rss_after = proc.memory_info().rss
top = snap_post.compare_to(snap_pre, "lineno")

# — optional MAVLink latency (pass --mavlink <url> with SITL running) —
mav_lat = None
if "--mavlink" in sys.argv:
    url = sys.argv[sys.argv.index("--mavlink") + 1]
    try:
        mav_lat = mavlink_latency(url)
    except Exception as exc:
        mav_lat = exc


def _agg_timing(name):
    all_samples = np.concatenate(timing_runs[name])           # within-run distribution
    run_means = [a.mean() for a in timing_runs[name]]          # across-run reproducibility
    return {
        "mean": all_samples.mean(), "median": np.median(all_samples),
        "p95": np.percentile(all_samples, 95), "max": all_samples.max(),
        "run_std": statistics.pstdev(run_means) if len(run_means) > 1 else 0.0,
    }


def _agg_paced(name):
    jit = np.concatenate([j for j, _ in paced_runs[name]])
    cpu_vals = [c for _, c in paced_runs[name]]
    return {
        "jit_mean": jit.mean(), "jit_std": jit.std(),
        "jit_p95": np.percentile(jit, 95), "jit_max": jit.max(),
        "cpu_mean": statistics.mean(cpu_vals),
        "cpu_std": statistics.pstdev(cpu_vals) if len(cpu_vals) > 1 else 0.0,
    }


lines = []


def md(s=""):
    lines.append(s)


md("# MPC Compute Benchmark")
md()
md(f"Generated: {_dt.datetime.now():%Y-%m-%d %H:%M:%S}  \n"
   f"Repeats: {REPEATS}  |  Ts budget: {Ts * 1000:.0f} ms  |  "
   f"Samples/repeat: {N_STEPS} (timing), {PACED_STEPS} (paced)  |  Loiter R: {LOITER_R:.0f} m")
md()
md("## Environment")
md()
md("| Field | Value |")
md("|---|---|")
for k, v in DEVICE_INFO.items():
    md(f"| {k} | {v} |")
md()
md("## Solve time per call (ms)")
md()
md("| Controller | Mean | Median | p95 | Max | Std across repeats | Headroom (mean) | Headroom (worst-case) |")
md("|---|---:|---:|---:|---:|---:|---:|---:|")
for name, _ in STEP_FNS:
    s = _agg_timing(name)
    md(f"| {name} | {s['mean']:.3f} | {s['median']:.3f} | {s['p95']:.3f} | {s['max']:.3f} "
       f"| {s['run_std']:.3f} | {Ts * 1000 - s['mean']:.1f} | {Ts * 1000 - s['max']:.1f} |")
md()
md("## Paced 10 Hz loop — jitter (dt-Ts, ms) & CPU (%)")
md()
md("| Controller | Jitter mean | Jitter std | Jitter p95 | Jitter max | CPU mean | CPU std across repeats |")
md("|---|---:|---:|---:|---:|---:|---:|")
for name, _ in STEP_FNS:
    s = _agg_paced(name)
    md(f"| {name} | {s['jit_mean']:.3f} | {s['jit_std']:.3f} | {s['jit_p95']:.3f} | {s['jit_max']:.3f} "
       f"| {s['cpu_mean']:.1f}% | {s['cpu_std']:.1f}% |")
md()
md("## Memory (MPC only — L1/PID allocations are trivial, not tracked)")
md()
md("| Metric | Value |")
md("|---|---|")
md(f"| tracemalloc peak | {peak_b / 1024:.1f} KB |")
md(f"| tracemalloc net | {current_b / 1024:.1f} KB |")
md(f"| RSS delta (single memory pass) | {(rss_after - rss_before) / 1024:.1f} KB |")
md(f"| RSS total after init | {rss_after / 1024 / 1024:.1f} MB |")
md()
md("Top tracemalloc deltas:")
md()
for s in top[:6]:
    if s.size_diff > 0:
        md(f"- +{s.size_diff / 1024:.1f} KB — `{s.traceback[0]}`")
md()
md("## MAVLink latency (RTT/2)")
md()
if mav_lat is None:
    md("Skipped — run with `--mavlink <url>` while SITL/FC is up.")
elif isinstance(mav_lat, Exception):
    md(f"**FAILED:** {mav_lat}")
elif len(mav_lat) == 0:
    md("No TIMESYNC replies (autopilot may not echo).")
else:
    md(f"n = {len(mav_lat)}")
    md()
    md("| Mean | Median | p95 | Max |")
    md("|---:|---:|---:|---:|")
    md(f"| {mav_lat.mean():.2f} | {np.median(mav_lat):.2f} | "
       f"{np.percentile(mav_lat, 95):.2f} | {mav_lat.max():.2f} |")

report = "\n".join(lines)
print()
print(report)

_LOG_PATH = os.path.join(_REPO_ROOT, "logs",
                          f"bench_mpc_memory_{_dt.datetime.now():%Y%m%d-%H%M%S}.md")
os.makedirs(os.path.dirname(_LOG_PATH), exist_ok=True)
with open(_LOG_PATH, "w", encoding="utf-8") as f:
    f.write(report + "\n")
print(f"\nLog saved to: {_LOG_PATH}")

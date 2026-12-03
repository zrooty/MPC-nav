# CLAUDE.md

Guidance for working in this repo. UAV **loiter (circular orbit) guidance**
study: compares several lateral controllers tracking a circle under wind, in a
shared closed-loop simulation.

## Running

Install once in editable mode so the packages are importable from anywhere
(replaces the old `PYTHONPATH=.` ritual):

```bash
pip install -e .                 # core sim
pip install -e ".[hardware]"     # + pymavlink/psutil for the SITL driver
pip install -e ".[dev]"          # + pytest (optional; unittest works out of the box)
```

Then run the sim:

```bash
python -m mpc_nav.main
```

`PYTHONPATH=.` still works if you prefer not to install:

```bash
# Git Bash
PYTHONPATH=. python -m mpc_nav.main
```
```powershell
# PowerShell
$env:PYTHONPATH = "."; python -m mpc_nav.main
```

- Entry point: [mpc_nav/main.py](mpc_nav/main.py) → build controllers → simulate
  → metrics → plots → animation.
- Artefacts land in a fresh `logs/run_<timestamp>/` (created lazily when
  saving or via `init_run_dir()` in [mpc_nav/io_utils.py](mpc_nav/io_utils.py)
  — importing `io_utils` has no filesystem side-effects).
- **For a fast iteration, disable the GIF** (animation dominates runtime):
  ```bash
  python -c "import mpc_nav.config as c; c.make_animation=False; import mpc_nav.main as m; m.main()"
  ```

Dependencies: see [requirements.txt](requirements.txt) / [pyproject.toml](pyproject.toml)
(`numpy scipy osqp matplotlib pandas`; `pymavlink psutil` only for the
[hardware/](hardware/) SITL driver, not the sim package).

### Tests & diagnostics

Run the regression test suite before committing control changes:

```bash
python -m unittest discover -s tests -v     # zero extra deps (or `pytest` if installed)
```

Roll inner-loop sanity check: `python scripts/lqr_roll_step.py` (step bank response).

## Architecture (`mpc_nav/`)

The sim runs **4 controllers in parallel on 4 independent plants** from the same
initial state, in one time loop ([simulation.py](mpc_nav/simulation.py)):

| Plant | Controller | File | Role |
|---|---|---|---|
| x1 | L1 nonlinear guidance | [l1_loiter.py](mpc_nav/l1_loiter.py) | baseline |
| x2 | LTV-MPC (OSQP QP)      | [ltv_mpc.py](mpc_nav/ltv_mpc.py) | main controller |
| x3 | PI on radial error    | [pi_loiter.py](mpc_nav/pi_loiter.py) | **naive negative baseline (divergent by design)** |
| x4 | PID (PI + radial-velocity damping) | [pid_loiter.py](mpc_nav/pid_loiter.py) | functional classical baseline |

Shared pieces:
- **Plant**: 11-state 3D `[n, e, chi, mu, p, V, thr, h, gamma, theta, q]`
  (N, E, airspeed heading, bank, roll-rate, airspeed, throttle, altitude,
  flight-path angle, pitch, pitch-rate), integrated in [dynamics.py](mpc_nav/dynamics.py)
  (`rk4_step_long` + `ActuatorModel`) with 3D lift/drag polar, airspeed-dependent
  propeller thrust, dynamic-pressure roll & pitch scaling, first-order rate-limited
  aileron & elevator servos, and outer-loop command delay.
- **Inner loop**: every outer lateral controller outputs a **bank-angle command
  `mu_ref`** and [tecs.py](mpc_nav/tecs.py) (`TECSController`) outputs
  `(thr_cmd, theta_ref)` for altitude & airspeed; [lateral_lqr.py](mpc_nav/lateral_lqr.py)
  (`LateralLQR`) converts `mu_ref -> aileron` and `theta_ref -> elevator`.
- **Wind & turbulence**: [wind.py](mpc_nav/wind.py) (`constant`/`rotating`/`gust`/etc.
  plus 3D MIL-F-8785C `DrydenTurbulence` with vertical `wz`: `none`/`light`/`moderate`/`severe`,
  default `"light"`).
- **Sensor noise & state filter**: [sensors.py](mpc_nav/sensors.py) (`SensorNoise`: paired AR(1)
  GPS/baro error + white AHRS/gyro/pitot noise, `none`/`low`/`realistic`,
  default `"realistic"`; `StateFilter`: kinematic complementary filter + wind-rate
  estimator before MPC).
- **RL weight tuner**: [rl_tuner.py](mpc_nav/rl_tuner.py) (`MLPWeightPolicy` +
  `RLWeightTuner`, trained via `scripts/train_rl_mpc.py` to adapt
  `(w_et, w_echi, w_mu, w_du)` online; weights stored in
  `mpc_nav/weights/rl_mpc_policy.json`).
- **Geometry**: [geometry.py](mpc_nav/geometry.py) (`CirclePath`, cross-track
  helpers, start-state).
- **Outputs**: [metrics.py](mpc_nav/metrics.py) (CSVs **+ human-readable
  `metrics_report.md`**), [plotting.py](mpc_nav/plotting.py) (static PNGs + GIF).

**All tunable parameters live in [config.py](mpc_nav/config.py)** — there are no
CLI flags. Change behaviour there.

## Conventions & gotchas (learned the hard way)

- **Standard NED coordinate & sign convention everywhere:**
  - `0 rad = North`, `+pi/2 rad = East`, angle increases **clockwise (CW)**.
  - Positive bank (`mu > 0`, right wing down) gives `chi_dot > 0` (**CW turn**);
    `loiter_direction = +1` is CW (right bank), `-1` is CCW (left bank).
  - State index 2 (`chi` in `dynamics.py`) is **airspeed heading** ($\psi$);
    ground velocity is $v_g = V[\cos\psi, \sin\psi] + w$. MPC's `e_chi` tracks
    ground course $\chi_g = \operatorname{atan2}(v_{g,e}, v_{g,n})$ so it crabs
    into wind without bias.
  - Trajectory plots use standard map orientation: **East on X**, **North on Y**.
- **Inner-loop sub-stepping is kept for integration accuracy.** `LateralLQR`
  includes plant roll damping `config.a_p` (critically damped poles at
  ~`-6.3, -9.0 rad/s`, 0% overshoot, linear authority up to ~8 deg bank error).
  The plant is integrated in `config.inner_loop_substeps` (=5) sub-steps of
  `Ts/5`, recomputing aileron each sub-step (`simulation._step_plant`).
- **Operating point is `Va_ref = 21 m/s`.** Longitudinal parameters are sized
  for a realistic 1.2 kg fixed-wing UAV (`k_drag=0.005`, `k_drag_induced=46.0`,
  `k_thrust=9.0 N`, `v_prop_max=45.0 m/s`, $L/D \approx 5.1$ at cruise / $11.3$
  at 12 m/s, $T/W \approx 0.76$, `thr0=0.481`, `Kp_thr=0.28`, `Ki_thr=0.10`),
  with dynamic-pressure roll scaling, 40 ms aileron servo lag (`tau_ail=0.04`),
  40 ms command transport delay (`cmd_delay_s=0.04`), `turbulence_level="light"`,
  and `sensor_noise_level="realistic"`. Classical SQP-MPC uses Bryson-scaled
  weights (`w_et=1.2`, `w_echi=20.0`, `w_mu=2.5`, `w_du=900.0`, terminal
  `w_et_T=12.0`, `w_echi_T=100.0`, `w_mu_Term=15.0`) with `N_horizon=40`,
  adaptive 2-pass SQP, exact crosswind `mu_ss`, and shared EKF-lite `StateFilter`
  across L1/MPC/PID (RL weight adapter remains available via `use_rl_mpc_tuner`).
- **PI is intentionally unstable** — kept as a documented negative baseline, not
  a bug to fix.
- **Windows console is cp1252** — don't `print()` non-ASCII (λ, →, °). It raises
  `UnicodeEncodeError`. File writes use `encoding="utf-8"` and are fine.
- **Markdown tables**: never put a raw `|` in a cell (e.g. `|e_t|`) — it breaks
  the table. Rephrase (see `metrics._fmt_table`).
- `legacy/MPC_v1/v2/v3.py` are the **old monolithic versions**, superseded
  by the `mpc_nav/` package. Edit the package, not those.

## Repo layout

- [mpc_nav/](mpc_nav/) — core closed-loop simulation library (controllers, plant,
  metrics, plotting). Self-contained; this is what you usually edit.
- [hardware/](hardware/) — MAVLink/SITL interface: `driver_config.py`
  (parameters), `mavlink_io.py` (MAVLink protocol, telemetry reader & actuator
  sender), `mavlink_driver.py` (lateral guidance orchestrator, reuses `mpc_nav`
  controllers and re-exports config/IO), and `rtl_monitor.py`.
- [scripts/](scripts/) — runnable tools/diagnostics: `live_web.py` (interactive
  browser live simulator), `sitl_auto_eval.py` (SITL evaluation, imports
  `hardware.mavlink_driver`), `tune_l1.py`, `auto_tune.py`,
  `bench_mpc_memory.py`, `plot_mavlog.py`, `lqr_roll_step.py`.
- [tests/](tests/) — automated regression tests (`unittest` / `pytest`).
- [docs/](docs/) — `docs/refs/` holds local reference PDFs (gitignored).
- [legacy/](legacy/) — archived monolithic versions; do not edit.

## Tuning workflow

Sweep a parameter by overriding `config` values (see `scripts/auto_tune.py` and
`scripts/tune_l1.py`). General pattern: set `config.make_animation=False`,
override the param, `importlib.reload` the `simulation` module if needed, run
`build_controllers()` + `simulate()`, score from `crosstrack_series`. Write best
values back into `config.py` with a comment explaining why, then re-run `tests/`.

## graphify (optional, when `graphify` CLI is installed)

This project can maintain a local knowledge graph at `graphify-out/` (gitignored)
with god nodes, community structure, and cross-file relationships.

Rules (when `graphify` and `graphify-out/graph.json` are available):
- For codebase questions, first run `graphify query "<question>"`. Use
  `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"`
  for focused concepts.
- If `graphify-out/wiki/index.md` exists, use it for broad navigation instead of
  raw source browsing.
- Read `graphify-out/GRAPH_REPORT.md` only for broad architecture review or when
  query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current
  (AST-only, no API cost).

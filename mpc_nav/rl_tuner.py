"""RL-Tuned Adaptive MPC weight policy and Gymnasium-style training environment.

Architecture (RL-augmented MPC / Meta-RL):
- The OSQP LTV-MPC retains full authority over hard physical constraints
  (bank angle limits, slew rate limits) and trajectory optimisation.
- A lightweight pure-NumPy 2-layer MLP policy ``MLPWeightPolicy`` (8 -> 16 -> 16 -> 4)
  observes the flight regime (orbit radius, tracking error, wind speed & rate,
  steady-state bank ratio, recent roll-rate & bank-rate roughness) and adapts
  the MPC weights ``(w_et, w_echi, w_mu, w_du)`` online in <0.05 ms.
"""
from __future__ import annotations
from collections import deque
import json
import math
import pathlib
from typing import Any, Dict, Tuple
import numpy as np

from . import config
from .geometry import CirclePath, orbit_metrics

_G = 9.81
DEFAULT_POLICY_PATH = pathlib.Path(__file__).resolve().parent / "weights" / "rl_mpc_policy.json"

# Bounded log-scale action ranges: (low, high) for (w_et, w_echi, w_mu, w_du)
WEIGHT_BOUNDS: Tuple[Tuple[float, float], ...] = (
    (0.8, 5.0),      # w_et   (cross-track tracking)
    (0.8, 5.0),      # w_echi (course alignment)
    (0.2, 6.0),      # w_mu   (bank deviation from mu_ss)
    (180.0, 1200.0), # w_du   (bank command rate smoothness)
)


def action_to_weights(action: np.ndarray) -> Tuple[float, float, float, float]:
    """Map continuous action ``a in [-1, 1]^4`` to log-scaled positive MPC weights."""
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    vals = []
    for ai, (lo, hi) in zip(a, WEIGHT_BOUNDS):
        log_lo, log_hi = math.log(lo), math.log(hi)
        vals.append(math.exp(0.5 * (log_lo + log_hi) + 0.5 * float(ai) * (log_hi - log_lo)))
    return float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])


def weights_to_action(w_et: float, w_echi: float,
                      w_mu: float, w_du: float) -> np.ndarray:
    """Inverse of :func:`action_to_weights` (useful for initializing bias near nominal)."""
    raw = (w_et, w_echi, w_mu, w_du)
    out = np.zeros(4, dtype=float)
    for i, (w, (lo, hi)) in enumerate(zip(raw, WEIGHT_BOUNDS)):
        w_c = min(hi, max(lo, float(w)))
        log_lo, log_hi = math.log(lo), math.log(hi)
        out[i] = 2.0 * (math.log(w_c) - log_lo) / (log_hi - log_lo) - 1.0
    return np.clip(out, -1.0, 1.0)


class MLPWeightPolicy:
    """Pure-NumPy 2-layer tanh MLP policy: obs(8) -> 16 -> 16 -> action(4)."""

    OBS_DIM = 8
    H1 = 16
    H2 = 16
    ACT_DIM = 4

    def __init__(self, theta: np.ndarray | None = None, seed: int = 0) -> None:
        self._shapes = (
            (self.OBS_DIM, self.H1), (self.H1,),
            (self.H1, self.H2), (self.H2,),
            (self.H2, self.ACT_DIM), (self.ACT_DIM,),
        )
        self.n_params = sum(int(np.prod(s)) for s in self._shapes)
        if theta is not None:
            self.set_flat_params(theta)
        else:
            rng = np.random.default_rng(seed)
            # Small orthogonal-like init centered near balanced smooth MPC weights
            W1 = rng.normal(0.0, 0.15, size=(self.OBS_DIM, self.H1))
            b1 = np.zeros(self.H1, dtype=float)
            W2 = rng.normal(0.0, 0.15, size=(self.H1, self.H2))
            b2 = np.zeros(self.H2, dtype=float)
            W3 = rng.normal(0.0, 0.05, size=(self.H2, self.ACT_DIM))
            a_nom = weights_to_action(2.5, 3.0, 1.0, 500.0)
            b3 = np.arctanh(np.clip(a_nom, -0.95, 0.95))
            self._W1, self._b1 = W1, b1
            self._W2, self._b2 = W2, b2
            self._W3, self._b3 = W3, b3

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([
            self._W1.ravel(), self._b1.ravel(),
            self._W2.ravel(), self._b2.ravel(),
            self._W3.ravel(), self._b3.ravel(),
        ])

    def set_flat_params(self, theta: np.ndarray) -> None:
        vec = np.asarray(theta, dtype=float).ravel()
        if vec.size != self.n_params:
            raise ValueError(f"Expected {self.n_params} params, got {vec.size}")
        parts = []
        idx = 0
        for shape in self._shapes:
            sz = int(np.prod(shape))
            parts.append(vec[idx:idx + sz].reshape(shape).copy())
            idx += sz
        self._W1, self._b1, self._W2, self._b2, self._W3, self._b3 = parts

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic policy output ``a in (-1, 1)^4``."""
        x = np.asarray(obs, dtype=float)
        h1 = np.tanh(x @ self._W1 + self._b1)
        h2 = np.tanh(h1 @ self._W2 + self._b2)
        return np.tanh(h2 @ self._W3 + self._b3)

    def save(self, path: str | pathlib.Path = DEFAULT_POLICY_PATH,
             metadata: Dict[str, Any] | None = None) -> None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": [self.OBS_DIM, self.H1, self.H2, self.ACT_DIM],
            "weight_bounds": [list(b) for b in WEIGHT_BOUNDS],
            "theta": [round(float(v), 6) for v in self.get_flat_params()],
            "metadata": metadata or {},
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | pathlib.Path = DEFAULT_POLICY_PATH) -> "MLPWeightPolicy":
        p = pathlib.Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(theta=np.asarray(data["theta"], dtype=float))


class RLWeightTuner:
    """Stateful online adapter that feeds flight context into :class:`MLPWeightPolicy`
    and outputs smoothly filtered MPC weights ``(w_et, w_echi, w_mu, w_du)``.
    """

    def __init__(self, policy: MLPWeightPolicy | None = None,
                 smooth_alpha: float = 0.25,
                 window_steps: int = 10) -> None:
        self.policy = policy if policy is not None else MLPWeightPolicy()
        self.smooth_alpha = float(np.clip(smooth_alpha, 0.05, 1.0))
        self.window_steps = max(2, int(window_steps))
        self.reset()

    @classmethod
    def from_config(cls) -> "RLWeightTuner | None":
        if not getattr(config, "use_rl_mpc_tuner", False):
            return None
        custom = str(getattr(config, "rl_policy_path", "") or "").strip()
        path = pathlib.Path(custom) if custom else DEFAULT_POLICY_PATH
        if path.exists():
            return cls(policy=MLPWeightPolicy.load(path))
        return cls(policy=MLPWeightPolicy())

    def reset(self) -> None:
        self._p_win: deque[float] = deque(maxlen=self.window_steps)
        self._du_win: deque[float] = deque(maxlen=self.window_steps)
        self._w_cur: Tuple[float, float, float, float] | None = None
        self.last_obs: np.ndarray | None = None

    def build_obs(self, x: np.ndarray, path: CirclePath,
                  wind: Tuple[float, float], wind_dot: Tuple[float, float],
                  u_prev: float, u_prev2: float, Ts: float,
                  mu_max_rad: float) -> np.ndarray:
        """Construct the 8-dimensional normalized observation vector."""
        n, e, psi, mu, p, V = float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), max(2.0, float(x[5]))
        wn, we = float(wind[0]), float(wind[1])
        vgn = V * math.cos(psi) + wn
        vge = V * math.sin(psi) + we
        Vg = max(2.0, math.hypot(vgn, vge))
        chi_g = math.atan2(vge, vgn)
        _, rerr, _, echi = orbit_metrics(n, e, chi_g, path.C, path.R, ccw=(not path.cw))

        self._p_win.append(p)
        du_rate = (u_prev - u_prev2) / max(1e-3, Ts)
        self._du_win.append(du_rate)
        p_rms = math.sqrt(sum(v * v for v in self._p_win) / len(self._p_win))
        du_rms = math.sqrt(sum(v * v for v in self._du_win) / len(self._du_win))

        mu_ss_mag = math.atan2(Vg * Vg, _G * max(10.0, path.R))
        w_mag = math.hypot(wn, we)
        wdot_mag = math.hypot(float(wind_dot[0]), float(wind_dot[1]))

        obs = np.array([
            np.clip((path.R - 120.0) / 80.0, -1.5, 2.0),          # orbit radius regime
            np.clip(rerr / 20.0, 0.0, 2.0),                       # cross-track error
            np.clip(abs(echi) / (math.pi / 2.0), 0.0, 2.0),       # course alignment error
            np.clip(w_mag / 10.0, 0.0, 1.5),                      # wind intensity
            np.clip(wdot_mag / 1.0, 0.0, 2.0),                    # wind rotation / gust rate
            np.clip(mu_ss_mag / max(0.1, mu_max_rad), 0.0, 1.2),  # steady-state bank ratio
            np.clip(p_rms / 0.35, 0.0, 2.0),                      # recent roll-rate roughness
            np.clip(du_rms / 0.45, 0.0, 2.0),                     # recent bank-rate roughness
        ], dtype=float)
        self.last_obs = obs
        return obs

    def compute_weights(self, x: np.ndarray, path: CirclePath,
                        wind: Tuple[float, float], wind_dot: Tuple[float, float],
                        u_prev: float, u_prev2: float, Ts: float,
                        mu_max_rad: float) -> Tuple[float, float, float, float]:
        """Return smoothly filtered ``(w_et, w_echi, w_mu, w_du)`` for the current step."""
        obs = self.build_obs(x, path, wind, wind_dot, u_prev, u_prev2, Ts, mu_max_rad)
        raw_w = action_to_weights(self.policy.act(obs))
        if self._w_cur is None:
            self._w_cur = raw_w
        else:
            a = self.smooth_alpha
            self._w_cur = tuple(
                (1.0 - a) * c + a * r for c, r in zip(self._w_cur, raw_w)
            )
        return self._w_cur


def evaluate_policy_on_scenario(
    policy: MLPWeightPolicy | None,
    *,
    R: float = 90.0,
    wind_mode: str = "constant",
    wind_speed: float = 4.0,
    turbulence_level: str = "light",
    sensor_noise_level: str = "realistic",
    T_end: float = 55.0,
    seed_offset: int = 0,
    use_state_filter: bool = True,
    use_delay_aware_mpc: bool = True,
) -> Dict[str, float]:
    """Run one 3D closed-loop episode for MPC (optionally RL-tuned) and compute reward & metrics.

    ``policy=None`` evaluates Fixed-Weight MPC using current ``config.py`` weights.
    """
    from .dynamics import ActuatorModel, rk4_step_long
    from .geometry import make_start_state
    from .lateral_lqr import LateralLQR
    from .ltv_mpc import LTVMPC_OSQP, MPCWeights
    from .sensors import SensorNoise, StateFilter
    from .tecs import TECSController
    from .wind import DrydenTurbulence, wind_at

    # Save & override config cleanly
    saved = (
        config.circle_R, config.wind_mode, config.wind_mean,
        config.turbulence_level, config.sensor_noise_level,
        config.turbulence_seed, config.sensor_noise_seed,
    )
    try:
        config.circle_R = float(R)
        config.wind_mode = str(wind_mode)
        config.wind_mean = (float(wind_speed), 0.0)
        config.turbulence_level = str(turbulence_level)
        config.sensor_noise_level = str(sensor_noise_level)
        config.turbulence_seed = 42 + int(seed_offset)
        config.sensor_noise_seed = 101 + int(seed_offset)

        path = CirclePath(config.circle_C, config.circle_R, cw=True)
        lqr = LateralLQR()
        weights = MPCWeights(
            config.w_et, config.w_echi, config.w_mu,
            config.w_u, config.w_et_T, config.w_echi_T,
        )
        extra_delay = (
            (getattr(config, "tau_ail", 0.0) + getattr(config, "cmd_delay_s", 0.0))
            if use_delay_aware_mpc else 0.0
        )
        mpc = LTVMPC_OSQP(
            Ts=config.Ts, N=config.N_horizon, Va_init=config.Va_ref, tau_mu=config.tau_mu,
            bank_limit_deg=config.bank_limit_deg, slew_limit_deg_s=config.slew_limit_deg_s,
            weights=weights, path=path, w_du=config.w_du, w_mu_Term=config.w_mu_Term,
            use_groundspeed_mu_ss=True, Va_nominal=config.Va_nominal,
            use_w_du_scaling=config.use_w_du_scaling,
            lateral_lqr=lqr, a_p_roll=config.a_p, b_p_roll=config.b_p,
            extra_roll_delay_s=extra_delay,
        )
        tuner = RLWeightTuner(policy=policy) if policy is not None else None
        sfilt = StateFilter(Ts=config.Ts) if use_state_filter else None
        tecs = TECSController(Ts=config.Ts)
        act = ActuatorModel.from_config()
        turb = DrydenTurbulence.from_config()
        sensors = SensorNoise.from_config()

        # Start 12 m outside North point, tangent-aligned (CW = East) so capture +
        # steady-state wind/turbulence rejection are balanced cleanly in the reward.
        start_pos = (R + 12.0, 0.0)
        x = make_start_state(start_pos, "east", 0.0, config.Va_ref, config.thr0)
        u_prev = 0.0
        u_prev2 = 0.0
        alpha_w = 1.0 - math.exp(-config.Ts / max(config.Ts, float(config.wind_est_tau)))
        w_est = wind_at(0.0, state=x)

        steps = int(round(T_end / config.Ts))
        ss_idx = int(round(5.0 / config.Ts))
        nsub = max(1, int(config.inner_loop_substeps))
        dt = config.Ts / nsub

        total_reward = 0.0
        ets, du_rates, das, thrs = [], [], [], []
        flips = 0
        fallbacks = 0

        for k in range(steps):
            t = k * config.Ts
            ts = turb.step(config.Ts, config.Va_ref)
            wdot_plant = (ts.wdn, ts.wde)
            ns = sensors.step(config.Ts)
            wm = wind_at(t, state=x)
            wk = (wm[0] + ts.wn, wm[1] + ts.we)

            if turb.enabled:
                w_est = ((1.0 - alpha_w) * w_est[0] + alpha_w * wk[0],
                         (1.0 - alpha_w) * w_est[1] + alpha_w * wk[1])
                wc = w_est
            else:
                wc = wk

            xm = sensors.corrupt(x, ns)
            if sfilt is not None:
                xf, wdot_est = sfilt.update(xm, wc)
            else:
                xf, wdot_est = xm, (0.0, 0.0)

            thr_cmd, th_ref = tecs.step(config.alt_ref, config.Va_ref, xm[7], xm[5], xm[8], xm[3])

            if tuner is not None:
                w_et, w_echi, w_mu, w_du = tuner.compute_weights(
                    xf, path, wc, wdot_est, u_prev, u_prev2, config.Ts, mpc.mu_max
                )
                mpc.set_weights(w_et, w_echi, w_mu, w_du)

            u_cmd, qpinfo = mpc.step(
                xf[:mpc.nx], wc, u_prev, V_meas=xf[5],
                wind_dot=wdot_est if use_delay_aware_mpc else (0.0, 0.0),
            )
            if qpinfo.get("fallback"):
                fallbacks += 1

            for _ in range(nsub):
                mu_e, thr_e, th_e = act.delay_commands_3d(u_cmd, thr_cmd, th_ref)
                ail_a = act.step_aileron(lqr.step(mu_e, x[3] + ns.dmu, x[4] + ns.dp), dt)
                elv_a = act.step_elevator(
                    lqr.step_pitch(th_e, x[9] + ns.dtheta, x[10] + ns.dq, gamma=x[8] + ns.dgamma), dt
                )
                x = rk4_step_long(
                    x, ail_a, thr_e, dt, wk,
                    config.m_aircraft, config.k_drag, config.k_thrust, config.tau_thr,
                    p_turb=ts.p, wind_dot=wdot_plant,
                    elevator_cmd=elv_a, wz=ts.wz, wdz=ts.wdz,
                )

            et = math.hypot(x[0] - path.C[0], x[1] - path.C[1]) - path.R
            du_dps = math.degrees(u_cmd - u_prev) / config.Ts
            da_deg = math.degrees(act.delta_a)
            flipped = (k >= ss_idx) and (u_cmd * u_prev < -1e-6)
            if flipped:
                flips += 1

            # Multi-objective RL reward (balanced O(1) terms: accuracy + smoothness + aileron + no-flip)
            et_term = min(9.0, (et / 2.0) ** 2)
            du_term = (du_dps / 15.0) ** 2
            da_term = (da_deg / 5.0) ** 2
            w_ss = 1.0 if k >= ss_idx else 0.25
            r_step = (
                -w_ss * et_term
                - 1.0 * du_term
                - 0.8 * da_term
                - (1.2 if flipped else 0.0)
                - (5.0 if qpinfo.get("fallback") else 0.0)
            )
            total_reward += r_step

            if k >= ss_idx:
                ets.append(et)
                du_rates.append(du_dps)
                das.append(da_deg)
                thrs.append(float(x[6]))

            u_prev2 = u_prev
            u_prev = u_cmd

        return {
            "reward": float(total_reward / max(1, steps)),
            "ss_et_rms": float(np.sqrt(np.mean(np.square(ets)))) if ets else 0.0,
            "du_rms": float(np.sqrt(np.mean(np.square(du_rates)))) if du_rates else 0.0,
            "da_rms": float(np.sqrt(np.mean(np.square(das)))) if das else 0.0,
            "thr_mean": float(np.mean(thrs)) if thrs else 0.0,
            "flips": float(flips),
            "fallbacks": float(fallbacks),
        }
    finally:
        (
            config.circle_R, config.wind_mode, config.wind_mean,
            config.turbulence_level, config.sensor_noise_level,
            config.turbulence_seed, config.sensor_noise_seed,
        ) = saved

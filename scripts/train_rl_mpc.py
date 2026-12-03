#!/usr/bin/env python3
"""Train the RL-Tuned Adaptive MPC weight policy using Antithetic OpenAI-ES + Adam.

Zero external ML dependencies (pure NumPy + mpc_nav). Optimises the multi-objective
reward (cross-track accuracy + bank smoothness + aileron energy + zero sign-flips)
across a diverse curriculum of fixed-wing loiter regimes:
  - Tight & wide radii (R = 65..200 m)
  - Constant, rotating, and gusting winds (4..8 m/s)
  - Light & moderate 3D Dryden turbulence + realistic GPS/Baro/IMU/Pitot noise

Usage:
    python scripts/train_rl_mpc.py --iters 25 --pop 12
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import pathlib
import sys
import time
import numpy as np

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mpc_nav.rl_tuner import (
    DEFAULT_POLICY_PATH,
    MLPWeightPolicy,
    evaluate_policy_on_scenario,
)

# Diverse fixed-wing curriculum covering all challenging regimes
TRAIN_SCENARIOS = [
    dict(name="R90_const4_light",   R=90.0,  wind_mode="constant", wind_speed=4.0, turbulence_level="light",    sensor_noise_level="realistic", T_end=30.0, seed_offset=0),
    dict(name="R180_rot8_light",    R=180.0, wind_mode="rotating", wind_speed=8.0, turbulence_level="light",    sensor_noise_level="realistic", T_end=30.0, seed_offset=1),
    dict(name="R200_gust6_mod",     R=200.0, wind_mode="gust",     wind_speed=6.0, turbulence_level="moderate", sensor_noise_level="realistic", T_end=30.0, seed_offset=2),
    dict(name="R70_rot6_light",     R=70.0,  wind_mode="rotating", wind_speed=6.0, turbulence_level="light",    sensor_noise_level="realistic", T_end=30.0, seed_offset=3),
]


def eval_suite(policy: MLPWeightPolicy | None, scenarios=TRAIN_SCENARIOS,
               use_state_filter: bool = True, use_delay_aware_mpc: bool = True) -> tuple[float, list[dict]]:
    results = []
    for sc in scenarios:
        kw = {k: v for k, v in sc.items() if k != "name"}
        res = evaluate_policy_on_scenario(
            policy,
            use_state_filter=use_state_filter,
            use_delay_aware_mpc=use_delay_aware_mpc,
            **kw,
        )
        res["name"] = sc["name"]
        results.append(res)
    mean_r = float(np.mean([r["reward"] for r in results]))
    return mean_r, results


def _eval_candidate_worker(args_tuple):
    theta_vec, batch = args_tuple
    pol = MLPWeightPolicy(theta=theta_vec)
    r, _ = eval_suite(pol, scenarios=batch)
    return r


def _centered_ranks(x: np.ndarray) -> np.ndarray:
    ranks = np.empty_like(x)
    ranks[np.argsort(x)] = np.arange(len(x), dtype=float)
    return ranks / (len(x) - 1.0) - 0.5


def main() -> None:
    ap = argparse.ArgumentParser(description="Train RL-Tuned Adaptive MPC weight policy (ES + Adam).")
    ap.add_argument("--iters", type=int, default=20, help="ES generations (default: 20)")
    ap.add_argument("--pop", type=int, default=10, help="Antithetic pairs * 2 (even, default: 10)")
    ap.add_argument("--sigma", type=float, default=0.10, help="ES exploration noise std (default: 0.10)")
    ap.add_argument("--lr", type=float, default=0.04, help="Adam learning rate (default: 0.04)")
    ap.add_argument("--seed", type=int, default=7, help="RNG seed")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="Parallel worker processes")
    ap.add_argument("--out", type=str, default=str(DEFAULT_POLICY_PATH), help="Output JSON path")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print("[RL-MPC] Evaluating Fixed-Weight MPC baselines...")
    base_raw_r, base_raw_res = eval_suite(None, use_state_filter=False, use_delay_aware_mpc=False)
    base_flt_r, base_flt_res = eval_suite(None, use_state_filter=True, use_delay_aware_mpc=True)
    print(f"  Fixed-MPC (raw)              : mean_reward = {base_raw_r:+.4f}")
    print(f"  Fixed-MPC (+filter+delay)    : mean_reward = {base_flt_r:+.4f}")

    policy = MLPWeightPolicy(seed=args.seed)
    theta = policy.get_flat_params()
    best_theta = theta.copy()
    best_r, _ = eval_suite(policy)
    print(f"  Init RL-MPC policy           : mean_reward = {best_r:+.4f}")

    rng = np.random.default_rng(args.seed)
    n_pairs = max(2, args.pop // 2)
    m_adam = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for it in range(1, args.iters + 1):
            t0 = time.perf_counter()
            # Sample antithetic perturbations
            eps_half = rng.standard_normal((n_pairs, theta.size))
            eps_all = np.vstack([eps_half, -eps_half])

            # Rotate 2 scenarios per generation for fast stochastic ES steps
            sc_idx = [(it * 2 + j) % len(TRAIN_SCENARIOS) for j in range(2)]
            batch = [TRAIN_SCENARIOS[i] for i in sc_idx]

            tasks = [(theta + args.sigma * eps_all[idx], batch) for idx in range(2 * n_pairs)]
            rewards = np.array(list(pool.map(_eval_candidate_worker, tasks)), dtype=float)

            shaped = _centered_ranks(rewards)
            grad = (eps_all.T @ shaped) / (2.0 * n_pairs * args.sigma)

            # Adam ascent step
            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
            m_hat = m_adam / (1.0 - beta1 ** it)
            v_hat = v_adam / (1.0 - beta2 ** it)
            theta = theta + args.lr * m_hat / (np.sqrt(v_hat) + eps_adam)

            # Periodic full-suite evaluation
            if it % 4 == 0 or it == args.iters:
                cur_pol = MLPWeightPolicy(theta=theta)
                full_r, full_res = eval_suite(cur_pol)
                improved = ""
                if full_r > best_r:
                    best_r = full_r
                    best_theta = theta.copy()
                    improved = "  <-- BEST"
                print(f"[Iter {it:2d}/{args.iters}] batch_r={rewards.mean():+.4f} | full_r={full_r:+.4f} ({time.perf_counter()-t0:.1f}s){improved}", flush=True)
            else:
                print(f"[Iter {it:2d}/{args.iters}] batch_r={rewards.mean():+.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    best_policy = MLPWeightPolicy(theta=best_theta)
    final_r, final_res = eval_suite(best_policy)
    best_policy.save(args.out, metadata={
        "iters": args.iters,
        "pop": args.pop,
        "fixed_raw_reward": round(base_raw_r, 4),
        "fixed_filtered_reward": round(base_flt_r, 4),
        "rl_mpc_reward": round(final_r, 4),
    })

    print(f"\n[RL-MPC] Training done in {time.perf_counter()-t_start:.1f}s -> saved {args.out}")
    print(f"Summary across {len(TRAIN_SCENARIOS)} regimes:")
    print(f"{'Scenario':20s} | {'Fixed(raw) et/du/da':22s} | {'Fixed(+flt) et/du/da':22s} | {'RL-MPC et/du/da/flips':24s}")
    for r0, r1, r2 in zip(base_raw_res, base_flt_res, final_res):
        print(
            f"{r0['name']:20s} | "
            f"{r0['ss_et_rms']:4.2f}m {r0['du_rms']:4.1f}d/s {r0['da_rms']:4.1f}d | "
            f"{r1['ss_et_rms']:4.2f}m {r1['du_rms']:4.1f}d/s {r1['da_rms']:4.1f}d | "
            f"{r2['ss_et_rms']:4.2f}m {r2['du_rms']:4.1f}d/s {r2['da_rms']:4.1f}d f={int(r2['flips'])}"
        )


if __name__ == "__main__":
    main()

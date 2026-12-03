"""Unit and closed-loop tests for StateFilter, delay-aware MPC, and RLWeightTuner."""
from __future__ import annotations
import math
import tempfile
import pathlib
import unittest
import numpy as np

from mpc_nav.geometry import CirclePath
from mpc_nav.rl_tuner import (
    DEFAULT_POLICY_PATH,
    MLPWeightPolicy,
    RLWeightTuner,
    WEIGHT_BOUNDS,
    action_to_weights,
    evaluate_policy_on_scenario,
    weights_to_action,
)
from mpc_nav.sensors import StateFilter


class TestStateFilterAndRLTuner(unittest.TestCase):
    def test_state_filter_attenuates_noise_and_estimates_wind_rate(self) -> None:
        sf = StateFilter(Ts=0.1)
        rng = np.random.default_rng(12)
        raw_err, flt_err = [], []
        n_true, e_true, chi, mu, p, V = 0.0, 0.0, 0.0, 0.0, 0.0, 21.0
        wdot_last = (0.0, 0.0)
        for k in range(100):
            t = k * 0.1
            wn = 4.0 * math.cos(0.1 * t)
            we = 4.0 * math.sin(0.1 * t)
            n_true += (V + wn) * 0.1
            e_true += we * 0.1
            xm = np.array([
                n_true + 0.5 * rng.standard_normal(),
                e_true + 0.5 * rng.standard_normal(),
                chi + math.radians(1.0) * rng.standard_normal(),
                mu + math.radians(0.5) * rng.standard_normal(),
                p + math.radians(2.0) * rng.standard_normal(),
                V + 0.3 * rng.standard_normal(),
                0.48, 50.0, 0.0, 0.02, 0.0,
            ])
            xf, wdot_last = sf.update(xm, (wn, we))
            if k >= 20:
                raw_err.append(math.hypot(xm[0] - n_true, xm[1] - e_true))
                flt_err.append(math.hypot(xf[0] - n_true, xf[1] - e_true))
        self.assertLess(float(np.mean(flt_err)), float(np.mean(raw_err)))
        # Wind rate magnitude should be close to 4.0 * 0.1 = 0.4 m/s^2
        self.assertAlmostEqual(math.hypot(*wdot_last), 0.4, delta=0.12)

    def test_mlp_policy_bounds_and_serialization(self) -> None:
        a = weights_to_action(2.5, 3.0, 1.2, 500.0)
        w = action_to_weights(a)
        self.assertAlmostEqual(w[0], 2.5, places=4)
        self.assertAlmostEqual(w[1], 3.0, places=4)
        self.assertAlmostEqual(w[2], 1.2, places=4)
        self.assertAlmostEqual(w[3], 500.0, places=2)

        pol = MLPWeightPolicy(seed=3)
        obs = np.linspace(-1.0, 1.0, MLPWeightPolicy.OBS_DIM)
        w_out = action_to_weights(pol.act(obs))
        for val, (lo, hi) in zip(w_out, WEIGHT_BOUNDS):
            self.assertGreaterEqual(val, lo - 1e-9)
            self.assertLessEqual(val, hi + 1e-9)

        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "pol.json"
            pol.save(p, metadata={"test": True})
            pol2 = MLPWeightPolicy.load(p)
            np.testing.assert_allclose(pol.act(obs), pol2.act(obs), atol=1e-5)

    def test_rl_tuner_improves_wide_rotating_wind_regime(self) -> None:
        self.assertTrue(DEFAULT_POLICY_PATH.exists(), f"Missing trained policy: {DEFAULT_POLICY_PATH}")
        pol = MLPWeightPolicy.load(DEFAULT_POLICY_PATH)

        raw = evaluate_policy_on_scenario(
            None, R=180.0, wind_mode="rotating", wind_speed=8.0,
            turbulence_level="light", sensor_noise_level="realistic",
            T_end=35.0, seed_offset=1,
            use_state_filter=False, use_delay_aware_mpc=False,
        )
        rl = evaluate_policy_on_scenario(
            pol, R=180.0, wind_mode="rotating", wind_speed=8.0,
            turbulence_level="light", sensor_noise_level="realistic",
            T_end=35.0, seed_offset=1,
            use_state_filter=True, use_delay_aware_mpc=True,
        )
        self.assertGreater(rl["reward"], raw["reward"])
        self.assertLess(rl["du_rms"], raw["du_rms"])
        self.assertLess(rl["da_rms"], raw["da_rms"])
        self.assertLessEqual(rl["ss_et_rms"], raw["ss_et_rms"] + 0.5)


if __name__ == "__main__":
    unittest.main()

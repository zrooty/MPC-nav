"""Unit and closed-loop tests for MIL-F-8785C Dryden turbulence."""
from __future__ import annotations
import unittest
import numpy as np

from mpc_nav import config, simulation
from mpc_nav.geometry import crosstrack_series
from mpc_nav.wind import DrydenTurbulence, wind_mode_str
from scripts.live_web import LiveSimEngine


class TestDrydenTurbulence(unittest.TestCase):
    def test_none_is_identically_zero(self) -> None:
        turb = DrydenTurbulence(level="none", seed=1)
        for _ in range(20):
            s = turb.step(0.1, 21.0)
            self.assertEqual(s, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_reproducible_and_monotonic_intensity(self) -> None:
        t1 = DrydenTurbulence(level="moderate", seed=123)
        t2 = DrydenTurbulence(level="moderate", seed=123)
        seq1 = [t1.step(0.1, 21.0) for _ in range(50)]
        seq2 = [t2.step(0.1, 21.0) for _ in range(50)]
        self.assertEqual(seq1, seq2)

        sigmas = [DrydenTurbulence(level=lvl).sigma_u for lvl in ("none", "light", "moderate", "severe")]
        self.assertEqual(sigmas, sorted(sigmas))
        self.assertGreater(sigmas[-1], sigmas[1])

    def test_stationary_rms_matches_mil_f_8785c(self) -> None:
        turb = DrydenTurbulence(level="moderate", altitude_m=50.0, wingspan_m=1.4, seed=99)
        n = 40000
        wn = np.empty(n)
        we = np.empty(n)
        wz = np.empty(n)
        pt = np.empty(n)
        for i in range(n):
            s = turb.step(0.1, 21.0)
            wn[i], we[i], wz[i], pt[i] = s.wn, s.we, s.wz, s.p

        self.assertAlmostEqual(float(np.std(wn)), turb.sigma_u, delta=0.15 * turb.sigma_u)
        self.assertAlmostEqual(float(np.std(we)), turb.sigma_v, delta=0.15 * turb.sigma_v)
        self.assertAlmostEqual(float(np.std(wz)), turb.sigma_w, delta=0.15 * turb.sigma_w)
        self.assertAlmostEqual(float(np.std(pt)), turb.sigma_p, delta=0.10 * turb.sigma_p)

    def test_closed_loop_stability_under_moderate_turbulence(self) -> None:
        orig_lvl, orig_T, orig_cw, orig_noise = (
            config.turbulence_level, config.T_end, config.cw, config.sensor_noise_level
        )
        try:
            config.turbulence_level = "moderate"
            config.sensor_noise_level = "none"
            config.T_end = 80.0
            config.cw = True
            self.assertIn("Dryden moderate", wind_mode_str())

            path, l1g, l1o, mpc, pi, pid, lqr = simulation.build_controllers()
            L1, MPC, PI, PID, _, _ = simulation.simulate(path, l1g, l1o, mpc, pi, pid, lqr)

            ss_start = int(round(40.0 / config.Ts))
            ss_rms_map = {}
            for name, log in (("MPC", MPC), ("L1", L1), ("PID", PID)):
                et = crosstrack_series(path, log["n"], log["e"])
                ss_rms = float(np.sqrt(np.mean(et[ss_start:] ** 2)))
                ss_rms_map[name] = ss_rms
                # Note: 4 m/s mean + moderate Dryden gusts push downwind Vg ~ 28-30 m/s,
                # where physical bank saturation (35 deg) momentarily widens the turn radius.
                self.assertLess(ss_rms, 11.0, f"{name} diverged under Dryden moderate: SS RMS={ss_rms:.2f} m")
                eh_rms = float(np.sqrt(np.mean((log["h"][ss_start:] - config.alt_ref) ** 2)))
                self.assertLess(eh_rms, 6.0, f"{name} altitude diverged under Dryden moderate wz: {eh_rms:.2f} m")
            self.assertLessEqual(ss_rms_map["MPC"], ss_rms_map["L1"] + 0.5)

            # Verify airspeed gust coupling excites longitudinal dynamics cleanly
            self.assertGreater(float(np.std(MPC["V"])), 0.05)
            self.assertAlmostEqual(float(np.mean(MPC["V"])), config.Va_ref, delta=0.5)
        finally:
            (config.turbulence_level, config.T_end,
             config.cw, config.sensor_noise_level) = (orig_lvl, orig_T, orig_cw, orig_noise)

    def test_live_sim_engine_turbulence_toggle(self) -> None:
        eng = LiveSimEngine()
        eng.apply_control({"turbulence_level": "moderate"})
        for _ in range(10):
            eng.step_once()
        snap = eng.snapshot()
        self.assertEqual(snap["wind"]["turbulence_level"], "moderate")
        self.assertGreater(snap["wind"]["turb_gust_mps"] + abs(snap["wind"]["turb_p_dps"]), 0.0)

        eng.apply_control({"turbulence_level": "none"})
        eng.step_once()
        snap2 = eng.snapshot()
        self.assertEqual(snap2["wind"]["turbulence_level"], "none")
        self.assertEqual(snap2["wind"]["turb_gust_mps"], 0.0)


if __name__ == "__main__":
    unittest.main()

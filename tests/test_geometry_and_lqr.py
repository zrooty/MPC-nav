"""Unit tests for NED geometry helpers and the LateralLQR roll inner loop."""
from __future__ import annotations
import math
import unittest
import numpy as np

from mpc_nav import config
from mpc_nav.geometry import (
    CirclePath,
    make_start_state,
    orbit_metrics,
    radial_kinematics,
    wrap,
)
from mpc_nav.lateral_lqr import LateralLQR


class TestNEDGeometry(unittest.TestCase):
    def test_start_headings_match_ned(self) -> None:
        s_n = make_start_state((0.0, 0.0), "north", 0.0, 21.0, 0.59)
        s_e = make_start_state((0.0, 0.0), "east", 0.0, 21.0, 0.59)
        self.assertAlmostEqual(s_n[2], 0.0, places=12)
        self.assertAlmostEqual(s_e[2], math.pi / 2.0, places=12)

        s_c = make_start_state((100.0, 0.0), "to_center", 0.0, 21.0, 0.59)
        # From North of origin, heading to center is South (+/- pi)
        self.assertAlmostEqual(abs(wrap(s_c[2])), math.pi, places=12)

    def test_orbit_metrics_ned_tangents(self) -> None:
        # At due North (n=90, e=0): CW tangent is East (+pi/2), CCW is West (-pi/2)
        rho, rerr, chi_cw, echi_cw = orbit_metrics(
            90.0, 0.0, math.pi / 2.0, (0.0, 0.0), 90.0, ccw=False
        )
        self.assertAlmostEqual(rho, 90.0, places=6)
        self.assertAlmostEqual(rerr, 0.0, places=6)
        self.assertAlmostEqual(wrap(chi_cw - math.pi / 2.0), 0.0, places=12)
        self.assertAlmostEqual(echi_cw, 0.0, places=12)

        _, _, chi_ccw, echi_ccw = orbit_metrics(
            90.0, 0.0, -math.pi / 2.0, (0.0, 0.0), 90.0, ccw=True
        )
        self.assertAlmostEqual(wrap(chi_ccw + math.pi / 2.0), 0.0, places=12)
        self.assertAlmostEqual(echi_ccw, 0.0, places=12)

    def test_circle_path_dir_sign(self) -> None:
        self.assertEqual(CirclePath((0.0, 0.0), 90.0, cw=True).dir_sign, +1)
        self.assertEqual(CirclePath((0.0, 0.0), 90.0, cw=False).dir_sign, -1)

    def test_io_utils_lazy_import_no_side_effect(self) -> None:
        import os
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env["PYTHONPATH"] = os.getcwd()
            res = subprocess.run(
                [sys.executable, "-c", "import mpc_nav.io_utils as io; assert io._run_tag is None"],
                cwd=tmp, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse(os.path.exists(os.path.join(tmp, "logs")))

    def test_radial_kinematics_with_wind(self) -> None:
        path = CirclePath((0.0, 0.0), 90.0, cw=True)
        # At (n=100, e=0), heading North (chi=0) with East crosswind (0, 5)
        x = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.59])
        rk = radial_kinematics(x, (0.0, 5.0), path)
        self.assertAlmostEqual(rk.e_r, 10.0, places=6)
        self.assertAlmostEqual(rk.rdot, 20.0, places=6)
        self.assertAlmostEqual(rk.Vg, math.hypot(20.0, 5.0), places=6)


class TestLateralLQR(unittest.TestCase):
    def test_closed_loop_poles_and_linear_authority(self) -> None:
        lqr = LateralLQR()
        K_phi_ail = lqr.K[0, 0] * lqr._aileron_scale
        K_p_ail = lqr.K[0, 1] * lqr._aileron_scale
        A_cl = np.array([
            [0.0, 1.0],
            [-config.b_p * K_phi_ail, config.a_p - config.b_p * K_p_ail],
        ])
        eigs = np.linalg.eigvals(A_cl)
        # All poles strictly stable, well-damped (real), and not excessively stiff
        self.assertTrue(np.all(np.real(eigs) < -3.0), f"Slow poles: {eigs}")
        self.assertTrue(np.all(np.abs(np.imag(eigs)) < 1e-6), f"Underdamped poles: {eigs}")
        self.assertTrue(np.all(np.abs(eigs) < 20.0), f"Overly stiff poles: {eigs}")

        sat_err_deg = math.degrees(lqr._ail_lim / K_phi_ail)
        self.assertGreater(sat_err_deg, 7.0, f"Aileron saturates too early: {sat_err_deg:.2f} deg")

    def test_step_response_zero_overshoot(self) -> None:
        lqr = LateralLQR()
        mu_ref = math.radians(25.0)
        mu, p = 0.0, 0.0
        dt = 0.005
        mus = []
        for _ in range(400):  # 2.0 s
            ail = lqr.step(mu_ref, mu, p)
            mu += dt * p
            p += dt * (config.a_p * p + config.b_p * ail)
            mus.append(math.degrees(mu))
        mus_arr = np.array(mus)
        self.assertLess(mus_arr.max() - 25.0, 0.2, "Unexpected roll overshoot")
        self.assertAlmostEqual(mus_arr[-1], 25.0, delta=0.1)

    def test_longitudinal_fixed_wing_physical_sanity(self) -> None:
        weight = config.m_aircraft * 9.81
        drag_cruise = config.k_drag * (config.Va_ref ** 2)
        ld_ratio = weight / drag_cruise
        tw_ratio = config.k_thrust / weight
        thr_trim = drag_cruise / config.k_thrust
        # Plausible small fixed-wing UAV envelope
        self.assertGreater(ld_ratio, 4.0)
        self.assertLess(ld_ratio, 20.0)
        self.assertGreater(tw_ratio, 0.4)
        self.assertLess(tw_ratio, 1.5)
        self.assertAlmostEqual(config.thr0, thr_trim, delta=0.02)


if __name__ == "__main__":
    unittest.main()

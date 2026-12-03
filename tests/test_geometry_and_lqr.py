"""Unit tests for NED geometry helpers and the LateralLQR roll inner loop."""
from __future__ import annotations
import math
import unittest
import numpy as np

from mpc_nav import config
from mpc_nav.dynamics import (
    ActuatorModel,
    compute_drag,
    compute_thrust,
    rk4_step_long,
    stall_speed,
    trim_throttle,
)
from mpc_nav.geometry import (
    CirclePath,
    make_start_state,
    orbit_metrics,
    radial_kinematics,
    wrap,
)
from mpc_nav.lateral_lqr import LateralLQR
from mpc_nav.sensors import SensorNoise
from mpc_nav.tecs import TECSController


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
        drag_cruise = compute_drag(config.Va_ref, mu=0.0)
        ld_ratio = weight / drag_cruise
        tw_ratio = config.k_thrust / weight
        thr_trim = trim_throttle(config.Va_ref, mu=0.0)
        # Plausible small fixed-wing UAV envelope
        self.assertGreater(ld_ratio, 4.0)
        self.assertLess(ld_ratio, 20.0)
        self.assertGreater(tw_ratio, 0.4)
        self.assertLess(tw_ratio, 1.5)
        self.assertAlmostEqual(config.thr0, thr_trim, delta=0.02)

    def test_induced_drag_and_prop_thrust_physics(self) -> None:
        # Induced drag rises strictly with bank angle via 1/cos^2(mu)
        d_level = compute_drag(config.Va_ref, mu=0.0)
        d_bank35 = compute_drag(config.Va_ref, mu=math.radians(35.0))
        self.assertGreater(d_bank35, d_level)
        # At slower airspeed, induced drag penalty in a turn is proportionally larger
        d_slow_0 = compute_drag(14.0, mu=0.0)
        d_slow_35 = compute_drag(14.0, mu=math.radians(35.0))
        self.assertGreater(d_slow_35 - d_slow_0, d_bank35 - d_level)

        # Propeller thrust decreases with airspeed and clamps at zero at pitch speed
        t_static = compute_thrust(1.0, 0.0)
        t_cruise = compute_thrust(1.0, config.Va_ref)
        t_pitch = compute_thrust(1.0, config.v_prop_max)
        self.assertAlmostEqual(t_static, config.k_thrust, places=6)
        self.assertLess(t_cruise, t_static)
        self.assertGreater(t_cruise, d_bank35)
        self.assertEqual(t_pitch, 0.0)

        # Stall speed rises with bank angle
        self.assertAlmostEqual(stall_speed(0.0), config.v_stall_level, places=6)
        self.assertGreater(stall_speed(math.radians(35.0)), stall_speed(0.0))

    def test_dynamic_pressure_roll_scaling(self) -> None:
        ail = math.radians(10.0)
        dt = 0.02
        x_slow = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 14.0, config.thr0])
        x_nom = np.array([0.0, 0.0, 0.0, 0.0, 0.0, config.Va_ref, config.thr0])
        x_fast = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 26.0, config.thr0])

        p_slow = rk4_step_long(x_slow, ail, config.thr0, dt, (0.0, 0.0),
                               config.m_aircraft, config.k_drag, config.k_thrust,
                               config.tau_thr, use_q_roll=True)[4]
        p_nom = rk4_step_long(x_nom, ail, config.thr0, dt, (0.0, 0.0),
                              config.m_aircraft, config.k_drag, config.k_thrust,
                              config.tau_thr, use_q_roll=True)[4]
        p_fast = rk4_step_long(x_fast, ail, config.thr0, dt, (0.0, 0.0),
                               config.m_aircraft, config.k_drag, config.k_thrust,
                               config.tau_thr, use_q_roll=True)[4]
        self.assertLess(p_slow, p_nom)
        self.assertLess(p_nom, p_fast)

    def test_actuator_delay_and_servo_lag(self) -> None:
        act = ActuatorModel(dt_sub=0.02, tau_ail=0.04, aileron_slew_deg_s=350.0,
                            aileron_limit_deg=25.0, cmd_delay_s=0.04,
                            init_mu_ref=0.0, init_thr_cmd=0.5)
        self.assertEqual(act.delay_steps, 2)
        # First two pushes return initial buffered value; third returns first new command
        self.assertEqual(act.delay_commands(0.3, 0.6), (0.0, 0.5))
        self.assertEqual(act.delay_commands(0.4, 0.7), (0.0, 0.5))
        self.assertEqual(act.delay_commands(0.5, 0.8), (0.3, 0.6))

        # Step response of aileron servo is lagged and monotonic toward target
        target = math.radians(20.0)
        d1 = act.step_aileron(target)
        d2 = act.step_aileron(target)
        self.assertGreater(d1, 0.0)
        self.assertLess(d1, target)
        self.assertGreater(d2, d1)
        for _ in range(40):
            d_end = act.step_aileron(target)
        self.assertAlmostEqual(d_end, target, places=4)

    def test_sensor_noise_presets_and_reproducibility(self) -> None:
        s_none = SensorNoise(level="none", seed=7)
        x = np.array([10.0, 20.0, 0.5, 0.2, 0.01, 21.0, 0.48, 50.0, 0.0, 0.02, 0.0])
        sample0 = s_none.step(0.1)
        self.assertTrue(all(v == 0.0 for v in sample0))
        self.assertTrue(np.array_equal(s_none.corrupt(x, sample0), x))

        s1 = SensorNoise(level="realistic", gps_corr_tau=1.0, seed=55)
        s2 = SensorNoise(level="realistic", gps_corr_tau=1.0, seed=55)
        seq1 = [s1.step(0.1) for _ in range(30)]
        seq2 = [s2.step(0.1) for _ in range(30)]
        self.assertEqual(seq1, seq2)

        # Stationary RMS matches configured sigma_pos and sigma_h
        s_stat = SensorNoise(level="realistic", gps_corr_tau=1.0, seed=99)
        samples = [s_stat.step(0.1) for _ in range(15000)]
        dn = np.array([s.dn for s in samples])
        dh = np.array([s.dh for s in samples])
        self.assertAlmostEqual(float(np.std(dn)), s_stat.sigma_pos, delta=0.15 * s_stat.sigma_pos)
        self.assertAlmostEqual(float(np.std(dh)), s_stat.sigma_h, delta=0.15 * s_stat.sigma_h)

    def test_3d_pitch_lqr_tecs_climb_and_banked_turn(self) -> None:
        lqr = LateralLQR()
        tecs = TECSController(Ts=config.Ts)
        act = ActuatorModel.from_config()
        x = make_start_state((0.0, 0.0), "north", 0.0, config.Va_ref, config.thr0, h_init=50.0)
        self.assertEqual(len(x), 11)

        nsub = max(1, int(config.inner_loop_substeps))
        dt = config.Ts / nsub
        max_turn_drop = 0.0
        for k in range(350):  # 35 s
            t = k * config.Ts
            mu_ref = math.radians(30.0) if t >= 2.0 else 0.0
            h_ref = 50.0 if t < 12.0 else 70.0
            thr_cmd, th_ref = tecs.step(h_ref, config.Va_ref, x[7], x[5], x[8], x[3])
            for _ in range(nsub):
                mu_e, thr_e, th_e = act.delay_commands_3d(mu_ref, thr_cmd, th_ref)
                ail_a = act.step_aileron(lqr.step(mu_e, x[3], x[4]), dt)
                elv_a = act.step_elevator(lqr.step_pitch(th_e, x[9], x[10], gamma=x[8]), dt)
                x = rk4_step_long(
                    x, ail_a, thr_e, dt, (0.0, 0.0),
                    config.m_aircraft, config.k_drag, config.k_thrust, config.tau_thr,
                    elevator_cmd=elv_a,
                )
            if 2.0 <= t < 12.0:
                max_turn_drop = max(max_turn_drop, abs(x[7] - 50.0))

        self.assertLess(max_turn_drop, 1.0, f"Excessive altitude drop in 30-deg turn: {max_turn_drop:.2f} m")
        self.assertAlmostEqual(float(x[7]), 70.0, delta=2.0)
        self.assertAlmostEqual(float(x[5]), config.Va_ref, delta=1.0)


if __name__ == "__main__":
    unittest.main()

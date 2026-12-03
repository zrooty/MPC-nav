"""Closed-loop CW/CCW simulation and MAVLink driver regression tests."""
from __future__ import annotations
import math
import unittest
import numpy as np

from mpc_nav import config, simulation
from mpc_nav.dynamics import stall_speed
from mpc_nav.geometry import crosstrack_series


class TestClosedLoopSimulation(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_cw = config.cw
        self._orig_T = config.T_end
        self._orig_turb = config.turbulence_level
        self._orig_noise = config.sensor_noise_level

    def tearDown(self) -> None:
        config.cw = self._orig_cw
        config.T_end = self._orig_T
        config.turbulence_level = self._orig_turb
        config.sensor_noise_level = self._orig_noise

    def test_cw_and_ccw_tracking_and_direction(self) -> None:
        # Deterministic aero + actuator + delay verification in calm air
        config.turbulence_level = "none"
        config.sensor_noise_level = "none"
        config.T_end = 80.0
        ss_start = int(round(50.0 / config.Ts))   # last 30 s (>1 steady orbit)

        for cw_flag in (True, False):
            with self.subTest(cw=cw_flag):
                config.cw = cw_flag
                path, l1g, l1o, mpc, pi, pid, lqr = simulation.build_controllers()
                L1, MPC, PI, PID, _, QP = simulation.simulate(
                    path, l1g, l1o, mpc, pi, pid, lqr
                )
                for name, log, rms_lim in (("L1", L1, 1.0), ("MPC", MPC, 0.3), ("PID", PID, 1.0)):
                    et = crosstrack_series(path, log["n"], log["e"])
                    ss_rms = float(np.sqrt(np.mean(et[ss_start:] ** 2)))
                    self.assertLess(ss_rms, rms_lim, f"cw={cw_flag} {name} SS RMS={ss_rms:.3f}")

                    # Verify physical NED rotation direction and bank sign
                    ang = np.unwrap(np.arctan2(log["e"][ss_start:], log["n"][ss_start:]))
                    d_ang = float(ang[-1] - ang[0])
                    mean_mu_deg = float(np.degrees(np.mean(log["mu"][ss_start:])))
                    if cw_flag:
                        self.assertGreater(mean_mu_deg, 10.0, f"{name} CW bank={mean_mu_deg}")
                        self.assertGreater(d_ang, 3.0, f"{name} CW d_ang={d_ang}")
                    else:
                        self.assertLess(mean_mu_deg, -10.0, f"{name} CCW bank={mean_mu_deg}")
                        self.assertLess(d_ang, -3.0, f"{name} CCW d_ang={d_ang}")

                # Naive PI is intentionally divergent
                et_pi = crosstrack_series(path, PI["n"], PI["e"])
                self.assertGreater(float(np.sqrt(np.mean(et_pi ** 2))), 50.0)

                # QP fallbacks should be minimal
                fallbacks = sum(
                    1 for s in QP["status"] if s not in ("solved", "solved inaccurate")
                )
                self.assertLessEqual(fallbacks, 2, f"cw={cw_flag} QP fallbacks={fallbacks}")

    def test_realistic_default_scenario_stability(self) -> None:
        # Runs with the default realistic fixed-wing scenario:
        # induced drag, prop thrust, q-scaled roll, servo lag, command delay,
        # light Dryden turbulence, and realistic GPS/AHRS/pitot sensor noise.
        config.T_end = 80.0
        config.cw = True
        ss_start = int(round(45.0 / config.Ts))

        path, l1g, l1o, mpc, pi, pid, lqr = simulation.build_controllers()
        L1, MPC, _, PID, _, QP = simulation.simulate(path, l1g, l1o, mpc, pi, pid, lqr)

        for name, log, rms_lim in (("MPC", MPC, 3.5), ("L1", L1, 4.5), ("PID", PID, 4.5)):
            et = crosstrack_series(path, log["n"], log["e"])
            ss_rms = float(np.sqrt(np.mean(et[ss_start:] ** 2)))
            self.assertLess(ss_rms, rms_lim, f"Realistic default {name} SS RMS={ss_rms:.2f} m")
            # Stay safely above bank-adjusted stall speed throughout the flight
            min_margin = float(np.min(log["V"] - np.array([stall_speed(m) for m in log["mu"]])))
            self.assertGreater(min_margin, 5.0, f"{name} approached stall: margin={min_margin:.2f} m/s")
            self.assertAlmostEqual(float(np.mean(log["V"])), config.Va_ref, delta=0.5)
            # Altitude hold & active control surfaces under Dryden wz + baro/AHRS noise
            eh_rms = float(np.sqrt(np.mean((log["h"] - config.alt_ref) ** 2)))
            self.assertLess(eh_rms, 4.0, f"{name} altitude RMS too large: {eh_rms:.2f} m")
            self.assertGreater(float(np.std(log["delta_e"])), 1e-4)
            self.assertLessEqual(float(np.max(np.abs(np.degrees(log["delta_e"])))),
                                 config.elevator_limit_deg + 1e-6)

        fallbacks = sum(1 for s in QP["status"] if s not in ("solved", "solved inaccurate"))
        self.assertLessEqual(fallbacks, 5, f"Realistic default QP fallbacks={fallbacks}")


class TestMavlinkDriverSanity(unittest.TestCase):
    def test_mu_ff_circle_ned_signs(self) -> None:
        try:
            import hardware.mavlink_driver as drv
        except ImportError as exc:
            self.skipTest(f"Optional hardware dependency missing: {exc}")

        mu_cw_out, _ = drv.mu_ff_circle(22.0, 180.0, ccw=False, rerr=+20.0, echi=0.0)
        mu_cw_in, _ = drv.mu_ff_circle(22.0, 180.0, ccw=False, rerr=-20.0, echi=0.0)
        mu_ccw_out, _ = drv.mu_ff_circle(22.0, 180.0, ccw=True, rerr=+20.0, echi=0.0)
        mu_ccw_in, _ = drv.mu_ff_circle(22.0, 180.0, ccw=True, rerr=-20.0, echi=0.0)

        # CW needs positive (right) bank, stronger when outside (+rerr) than inside (-rerr)
        self.assertGreater(mu_cw_out, mu_cw_in)
        self.assertGreater(mu_cw_in, 0.0)
        # CCW needs negative (left) bank, stronger (more negative) when outside
        self.assertLess(mu_ccw_out, mu_ccw_in)
        self.assertLess(mu_ccw_in, 0.0)
        self.assertAlmostEqual(math.degrees(mu_cw_out), -math.degrees(mu_ccw_out), places=6)

    def test_mavlink_io_helpers_and_driver_reexports(self) -> None:
        try:
            import hardware.mavlink_driver as drv
            import hardware.mavlink_io as mio
        except ImportError as exc:
            self.skipTest(f"Optional hardware dependency missing: {exc}")

        # Verify key attributes used by scripts/sitl_auto_eval.py & sitl_tune.py remain exported
        for attr in (
            "MAVLINK_URL", "AUTOPILOT_TYPE", "LOITER_C", "LOITER_R", "LOITER_CW",
            "L1_PERIOD", "L1_DAMPING", "PID_KP", "PID_KI", "PID_KD",
            "MPC_TAU_MU", "MPC_W_ET", "MPC_W_ECHI", "MPC_W_DU",
            "NavState", "Shared", "connect_mavlink", "set_mode",
            "state_reader", "ctl_worker", "att_sender",
        ):
            self.assertTrue(hasattr(drv, attr), f"Missing re-export: {attr}")

        self.assertEqual(mio.roll_deg_to_pwm_linear(0.0), 1500)
        self.assertEqual(mio.roll_deg_to_pwm_linear(drv.BANK_LIMIT_DEG), 2000)
        self.assertEqual(mio.roll_deg_to_pwm_linear(-drv.BANK_LIMIT_DEG), 1000)
        self.assertEqual(mio.roll_deg_to_manual_y(0.0), 0)
        self.assertEqual(mio.roll_deg_to_manual_y(drv.BANK_LIMIT_DEG), 1000)
        self.assertEqual(mio.decode_plane_mode(6), "FBWB")
        self.assertEqual(mio.decode_px4_mode(6 << 16), "OFFBOARD")
        q = mio.euler_to_quaternion(0.0, 0.0, 0.0)
        self.assertEqual(q, [1.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()

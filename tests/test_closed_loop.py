"""Closed-loop CW/CCW simulation and MAVLink driver regression tests."""
from __future__ import annotations
import math
import unittest
import numpy as np

from mpc_nav import config, simulation
from mpc_nav.geometry import crosstrack_series


class TestClosedLoopSimulation(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_cw = config.cw
        self._orig_T = config.T_end

    def tearDown(self) -> None:
        config.cw = self._orig_cw
        config.T_end = self._orig_T

    def test_cw_and_ccw_tracking_and_direction(self) -> None:
        config.T_end = 80.0
        ss_start = int(round(50.0 / config.Ts))   # last 30 s (>1 steady orbit)

        for cw_flag in (True, False):
            with self.subTest(cw=cw_flag):
                config.cw = cw_flag
                path, l1g, l1o, mpc, pi, pid, lqr = simulation.build_controllers()
                L1, MPC, PI, PID, _, QP = simulation.simulate(
                    path, l1g, l1o, mpc, pi, pid, lqr
                )
                for name, log, rms_lim in (("L1", L1, 1.0), ("MPC", MPC, 0.2), ("PID", PID, 1.0)):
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

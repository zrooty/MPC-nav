"""Unit and HTTP API tests for the interactive browser live simulator."""
from __future__ import annotations
import json
import threading
import unittest
import urllib.error
import urllib.request

from scripts.live_web import LiveSimEngine, _UI_HTML_PATH, make_server


class TestLiveSimEngine(unittest.TestCase):
    def test_step_and_live_parameter_updates(self) -> None:
        eng = LiveSimEngine()
        for _ in range(5):
            eng.step_once()

        snap = eng.snapshot()
        self.assertEqual(snap["step"], 5)
        self.assertGreater(len(snap["mpc_pred"]), 5)
        self.assertIn(snap["qp"]["status"], ("solved", "solved inaccurate"))
        self.assertEqual(len(snap["uavs"]["mpc"]["trail"]), 6)

        # Live interactive mutations: flip CW -> CCW, move center, change R, gust, weights
        eng.apply_control({
            "cw": False,
            "circle_C": [20.0, -30.0],
            "circle_R": 120.0,
            "alt_ref": 75.0,
            "bank_limit_deg": 50.0,
            "slew_limit_deg_s": 25.0,
            "wind_speed": 6.5,
            "wind_dir_deg": 90.0,
            "wind_mode": "gust",
            "sensor_noise_level": "low",
            "w_et": 5.0,
            "w_echi": 3.0,
            "w_du": 250.0,
            "action": "gust",
        })
        eng.step_once()
        snap2 = eng.snapshot()
        self.assertFalse(snap2["circle"]["cw"])
        self.assertEqual(snap2["circle"]["cn"], 20.0)
        self.assertEqual(snap2["circle"]["ce"], -30.0)
        self.assertEqual(snap2["circle"]["r"], 120.0)
        self.assertEqual(snap2["alt_ref"], 75.0)
        self.assertEqual(snap2["bank_limit_deg"], 50.0)
        self.assertEqual(snap2["slew_limit_deg_s"], 25.0)
        self.assertIn("h", snap2["charts"])
        self.assertIn("da_deg", snap2["uavs"]["mpc"])
        self.assertIn("de_deg", snap2["uavs"]["mpc"])
        self.assertEqual(snap2["l1_dir"] if "l1_dir" in snap2 else eng.l1.dir, -1)
        self.assertTrue(snap2["wind"]["gust_active"])
        self.assertEqual(snap2["sensor_noise_level"], "low")
        self.assertGreater(snap2["uavs"]["mpc"]["v_stall"], 7.5)
        self.assertEqual(snap2["mpc_weights"]["w_et"], 5.0)
        self.assertEqual(snap2["mpc_weights"]["w_du"], 250.0)
        self.assertFalse(snap2["mpc_weights"]["use_rl_tuner"])

        # Re-enable RL adaptive tuner
        eng.apply_control({"use_rl_tuner": True})
        eng.step_once()
        self.assertTrue(eng.snapshot()["mpc_weights"]["use_rl_tuner"])

        # Reset brings t and step back to 0
        eng.apply_control({"action": "reset"})
        snap3 = eng.snapshot()
        self.assertEqual(snap3["step"], 0)
        self.assertEqual(snap3["t"], 0.0)

    def test_ui_html_asset_present(self) -> None:
        html = _UI_HTML_PATH.read_text(encoding="utf-8")
        self.assertIn("MPC-nav", html)
        self.assertIn("/api/state", html)
        self.assertIn("/api/control", html)

    def test_http_endpoints(self) -> None:
        eng = LiveSimEngine()
        eng.running = False
        try:
            server = make_server(eng, host="127.0.0.1", port=0)
        except PermissionError as exc:
            self.skipTest(f"Loopback socket bind blocked by environment: {exc}")
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("MPC-nav", html)
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, PermissionError):
                    self.skipTest(f"Loopback socket connect blocked by environment: {exc}")
                raise

            with urllib.request.urlopen(f"{base}/api/state", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["step"], 0)

            req = urllib.request.Request(
                f"{base}/api/control",
                data=json.dumps({"action": "step"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                st2 = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st2["step"], 1)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

"""Mathematical and structural regression tests for LTVMPC_OSQP."""
from __future__ import annotations
import math
import unittest
import numpy as np

from mpc_nav import config, simulation
from mpc_nav.geometry import CirclePath, crosstrack_series, wrap
from mpc_nav.lateral_lqr import LateralLQR
from mpc_nav.ltv_mpc import LTVMPC_OSQP, MPCWeights


def _make_mpc(cw: bool = True, N: int = 10) -> LTVMPC_OSQP:
    path = CirclePath((0.0, 0.0), 90.0, cw=cw)
    lqr = LateralLQR()
    weights = MPCWeights(3.0, 4.0, 0.25, 1.0, 2.0, 3.0)
    return LTVMPC_OSQP(
        Ts=0.1, N=N, Va_init=21.0, tau_mu=0.25,
        bank_limit_deg=35.0, slew_limit_deg_s=80.0,
        weights=weights, path=path, w_du=300.0, w_mu_Term=4.0,
        lateral_lqr=lqr, a_p_roll=config.a_p, b_p_roll=config.b_p,
    )


class TestLTVMPCMath(unittest.TestCase):
    def test_exact_wind_compensated_mu_ss(self) -> None:
        mpc = _make_mpc(cw=True, N=10)
        Va = mpc.Va_model
        R = mpc.path.R
        # Zero wind: reduces to atan(Va^2 / (g*R))
        x_n = np.array([0.0, -R, 0.0, 0.0, 0.0])
        mu0 = mpc._mu_ss(x_n, (0.0, 0.0))
        self.assertAlmostEqual(mu0, math.atan2(Va * Va, 9.81 * R), places=8)

        # Strong crosswind (East 8 m/s while airspeed heading is North):
        # exact mu_ss must satisfy dchi_g/dt = (dchi_g/dpsi) * (g/Va) * tan(mu_ss) == Vg / R
        w = (0.0, 8.0)
        mu_w = mpc._mu_ss(x_n, w)
        vgn, vge = Va, 8.0
        Vg = math.hypot(vgn, vge)
        dchig_dpsi = (vgn * Va) / (Vg * Vg)
        chig_dot = dchig_dpsi * (9.81 / Va) * math.tan(mu_w)
        self.assertAlmostEqual(chig_dot, Vg / R, places=6)

    def test_wind_aware_output_jacobian(self) -> None:
        wind = (4.0, -3.0)
        x0 = np.array([75.0, -60.0, 1.2, 0.3, 0.05])
        eps = 1e-6

        for cw in (True, False):
            mpc = _make_mpc(cw=cw, N=10)
            _, _, C_ana, _ = mpc._et_echi_and_C(x0, wind)
            C_fd = np.zeros_like(C_ana)
            for j in range(mpc.nx):
                xp = x0.copy(); xp[j] += eps
                xm = x0.copy(); xm[j] -= eps
                etp, ecp, _, _ = mpc._et_echi_and_C(xp, wind)
                etm, ecm, _, _ = mpc._et_echi_and_C(xm, wind)
                C_fd[0, j] = (etp - etm) / (2.0 * eps)
                C_fd[1, j] = wrap(ecp - ecm) / (2.0 * eps)
                C_fd[2, j] = (xp[3] - xm[3]) / (2.0 * eps)
            max_err = float(np.max(np.abs(C_ana - C_fd)))
            self.assertLess(max_err, 1e-6, f"cw={cw} Jacobian error={max_err}")

    def test_u_nom_seq_perturbation_cost_exactness(self) -> None:
        mpc = _make_mpc(cw=True, N=10)
        wind = (4.0, -3.0)
        x0 = np.array([75.0, -60.0, 1.2, 0.3, 0.05])
        u_prev = 0.2
        u_nom_seq = np.linspace(0.15, 0.45, mpc.N)

        x_nom = np.zeros((mpc.N + 1, mpc.nx))
        x_nom[0] = x0
        for k in range(mpc.N):
            x_nom[k + 1] = mpc._rk4(x_nom[k], u_nom_seq[k], wind)

        Aks, Bks = zip(*[mpc._AB_discrete(x_nom[k]) for k in range(mpc.N)])
        P_num, q = mpc._build_cost(x_nom, u_nom_seq, u_prev, wind)

        rng = np.random.default_rng(7)
        du = rng.uniform(-0.04, 0.04, size=mpc.N)
        dx = np.zeros((mpc.N + 1, mpc.nx))
        for k in range(mpc.N):
            dx[k + 1] = Aks[k] @ dx[k] + Bks[k].ravel() * du[k]
        z = np.concatenate([dx.ravel(), du])

        P_sym = P_num + np.triu(P_num, 1).T
        qp_val = float(0.5 * z @ P_sym @ z + q @ z)

        W = mpc.W
        Wst = np.diag([W.w_et, W.w_echi, W.w_mu])
        WT = np.diag([W.w_et_T, W.w_echi_T, 0.0])
        direct_val = 0.0
        const_val = 0.0
        echi_prev = None
        for k in range(mpc.N):
            _, echi0, Ck, y0k = mpc._et_echi_and_C(x_nom[k], wind)
            echi_unw = echi0 if echi_prev is None else (echi_prev + wrap(echi0 - echi_prev))
            echi_prev = echi_unw
            y0k[1] = echi_unw
            yk = y0k + Ck @ dx[k]
            direct_val += float(yk @ Wst @ yk)
            const_val += float(y0k @ Wst @ y0k)
            mu_ss_k = mpc._mu_ss(x_nom[k], wind)
            uk = u_nom_seq[k] + du[k]
            direct_val += W.w_u * (uk - mu_ss_k) ** 2
            const_val += W.w_u * (u_nom_seq[k] - mu_ss_k) ** 2
            u_prev_k = u_prev if k == 0 else (u_nom_seq[k - 1] + du[k - 1])
            u_nom_prev_k = u_prev if k == 0 else u_nom_seq[k - 1]
            direct_val += mpc.w_du * (uk - u_prev_k) ** 2
            const_val += mpc.w_du * (u_nom_seq[k] - u_nom_prev_k) ** 2

        _, echi0_T, CT, y0T = mpc._et_echi_and_C(x_nom[mpc.N], wind)
        y0T[1] = echi_prev + wrap(echi0_T - echi_prev)
        yT = y0T + CT @ dx[mpc.N]
        direct_val += float(yT @ WT @ yT)
        const_val += float(y0T @ WT @ y0T)
        mu_ss_N = mpc._mu_ss(x_nom[mpc.N], wind)
        direct_val += mpc.w_mu_Term * (x_nom[mpc.N, 3] + dx[mpc.N, 3] - mu_ss_N) ** 2
        const_val += mpc.w_mu_Term * (x_nom[mpc.N, 3] - mu_ss_N) ** 2

        self.assertLess(abs((direct_val - const_val) - qp_val), 1e-9)

    def test_static_P_template_captures_all_nonzeros_after_axis_aligned_start(self) -> None:
        mpc = _make_mpc(cw=True, N=10)
        wind = (4.0, 0.0)
        # Step 0 is axis-aligned (sin(alpha) == 0)
        x_axis = np.array([90.0, 0.0, math.pi / 2.0, 0.4, 0.0])
        mpc.step(x_axis, wind, 0.4, V_meas=21.0)

        # Next evaluation is off-axis (n-e off-diagonals non-zero)
        x_off = np.array([75.0, -60.0, 1.2, 0.3, 0.05])
        x_nom, u_nom = mpc._build_nominal(x_off, 0.3, wind)
        P_num, _ = mpc._build_cost(x_nom, u_nom, 0.3, wind)
        P_rebuilt = mpc._P_tpl.copy()
        P_rebuilt.data[:] = mpc._gather_data_from_dense(P_num, mpc._P_tpl)
        max_drop = float(np.max(np.abs(P_num - P_rebuilt.toarray())))
        self.assertLess(max_drop, 1e-12)

    def test_high_bank_weights_have_zero_ss_radial_bias(self) -> None:
        orig_w_mu, orig_w_u, orig_T, orig_cw, orig_turb, orig_noise, orig_rl = (
            config.w_mu, config.w_u, config.T_end, config.cw,
            config.turbulence_level, config.sensor_noise_level, config.use_rl_mpc_tuner,
        )
        try:
            config.cw = True
            config.w_mu = 10.0
            config.w_u = 3.0
            config.T_end = 60.0
            config.turbulence_level = "none"
            config.sensor_noise_level = "none"
            config.use_rl_mpc_tuner = False
            path, l1g, l1o, mpc_sim, pi, pid, lqr_sim = simulation.build_controllers()
            _, MPC, _, _, _, _ = simulation.simulate(
                path, l1g, l1o, mpc_sim, pi, pid, lqr_sim
            )
            et = crosstrack_series(path, MPC["n"], MPC["e"])
            ss_mean = float(np.mean(et[300:]))
            self.assertLess(abs(ss_mean), 0.1, f"Steady-state radial bias={ss_mean:.3f} m")
        finally:
            (config.w_mu, config.w_u, config.T_end, config.cw,
             config.turbulence_level, config.sensor_noise_level, config.use_rl_mpc_tuner) = (
                orig_w_mu, orig_w_u, orig_T, orig_cw, orig_turb, orig_noise, orig_rl
            )

    def test_mid_flight_cw_ccw_reversal(self) -> None:
        from scripts.live_web import LiveSimEngine

        eng = LiveSimEngine()
        eng.apply_control({"turbulence_level": "none", "sensor_noise_level": "none"})
        eng.enabled = {"mpc": True, "l1": False, "pid": False, "pi": False}
        for _ in range(250):
            eng.step_once()
        self.assertGreater(eng.snapshot()["uavs"]["mpc"]["mu_deg"], 10.0)

        # Flip CW -> CCW mid-flight
        eng.apply_control({"cw": False})
        for _ in range(300):
            eng.step_once()
        s_ccw = eng.snapshot()["uavs"]["mpc"]
        self.assertLess(s_ccw["mu_deg"], -10.0)
        self.assertLess(abs(s_ccw["et"]), 1.0)

        # Flip CCW -> CW mid-flight
        eng.apply_control({"cw": True})
        for _ in range(300):
            eng.step_once()
        s_cw = eng.snapshot()["uavs"]["mpc"]
        self.assertGreater(s_cw["mu_deg"], 10.0)
        self.assertLess(abs(s_cw["et"]), 1.0)


if __name__ == "__main__":
    unittest.main()

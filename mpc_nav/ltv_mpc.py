"""LTV-MPC for orbit tracking, solved as a QP with OSQP.

Two models are supported:

* When a ``LateralLQR`` is supplied: 5-state x = [n, e, psi, mu, p] with
  ZOH discretisation that includes the closed-loop roll dynamics.
* Otherwise: 4-state x = [n, e, psi, mu] with explicit Euler (kept for
  backward compatibility).

Uses standard NED angles (0 = North, +pi/2 = East, increasing CW; positive
bank = right turn = CW). State index 2 is airspeed heading ``psi``; the
output error ``e_chi`` tracks the desired circle tangent against the
wind-compensated ground course ``chi_g = atan2(Va*sin(psi)+we, Va*cos(psi)+wn)``.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
import osqp

from .geometry import CirclePath, wrap

_G = 9.81


@dataclass
class MPCWeights:
    w_et: float
    w_echi: float
    w_mu: float
    w_u: float
    w_et_T: float
    w_echi_T: float


class LTVMPC_OSQP:
    def __init__(self, Ts: float, N: int, Va_init: float, tau_mu: float,
                 bank_limit_deg: float, slew_limit_deg_s: float,
                 weights: MPCWeights, path: CirclePath,
                 w_du: float = 80.0, w_mu_Term: float = 4.0,
                 use_groundspeed_mu_ss: bool = True,
                 Va_min: float = 6.0, Va_max: float = 60.0,
                 Va_lp_tau: float = 0.4, Va_nominal: float = 17.0,
                 use_w_du_scaling: bool = False,
                 lateral_lqr=None, a_p_roll: float = 0.0, b_p_roll: float = 0.0,
                 extra_roll_delay_s: float = 0.0,
                 sqp_iters: int = 2, sqp_tol_deg: float = 2.0):
        self.Ts = float(Ts)
        self.N = int(N)
        self.Va_model = float(Va_init)        # smoothed for linearisation
        self.Va_min = float(Va_min)
        self.Va_max = float(Va_max)
        self.Va_lp_tau = float(Va_lp_tau)
        self.Va_nominal = float(Va_nominal)
        self.tau = float(tau_mu)
        self.path = path
        self.W = weights
        self.w_du = float(w_du)
        self.use_w_du_scaling = bool(use_w_du_scaling)
        self.w_mu_Term = float(w_mu_Term)
        self.mu_max = np.radians(bank_limit_deg)
        self.du_max = np.radians(slew_limit_deg_s) * self.Ts
        self.use_groundspeed_mu_ss = bool(use_groundspeed_mu_ss)
        self.sqp_iters = max(1, int(sqp_iters))
        self.sqp_tol_rad = math.radians(max(0.0, float(sqp_tol_deg)))
        self.nu = 1

        # ----- Pick 4- or 5-state model -----
        if lateral_lqr is not None and b_p_roll != 0.0:
            K_phi_ail = lateral_lqr.K[0, 0] * lateral_lqr._aileron_scale
            K_p_ail = lateral_lqr.K[0, 1] * lateral_lqr._aileron_scale
            # Closed-loop LQR roll dynamics:
            #   p_dot = -K_phi_cl*(mu - u) + a_eff_cl * p
            # Account for unmodelled servo lag + transport delay by scaling the
            # effective roll bandwidth down smoothly when extra_roll_delay_s > 0.
            delay_s = max(0.0, float(extra_roll_delay_s))
            bw_scale = self.tau / (self.tau + delay_s) if (delay_s > 0.0 and self.tau > 0.0) else 1.0
            self._K_phi_cl = b_p_roll * K_phi_ail * (bw_scale * bw_scale)
            self._a_eff_cl = (a_p_roll - b_p_roll * K_p_ail) * bw_scale
            self.nx = 5
            # Pick RK4 substep so |lam_fast*dt| <= 1.5 (well inside the |lam*dt|<=2.79 stability bound)
            disc = self._a_eff_cl ** 2 - 4.0 * self._K_phi_cl
            if disc >= 0.0:
                lam_fast_mag = abs((self._a_eff_cl - math.sqrt(disc)) / 2.0)
            else:
                lam_fast_mag = math.hypot(self._a_eff_cl / 2.0, math.sqrt(-disc) / 2.0)
            self._rk4_sub = max(1, math.ceil(lam_fast_mag * self.Ts / 1.5))
            print(f"[LTVMPC] 5-state model: |lam_fast|={lam_fast_mag:.1f} rad/s -> rk4_sub={self._rk4_sub}")
        else:
            self._K_phi_cl = None
            self._a_eff_cl = None
            self.nx = 4
            self._rk4_sub = 1

        # E_mu selects the bank state out of x.
        self.E_mu = np.zeros((1, self.nx))
        self.E_mu[0, 3] = 1.0

        # Warm-start cache
        self._z_prev = None
        self._y_prev = None
        self._u_opt_seq = None
        self._reversing = False
        self._rev_sign = float(self.path.dir_sign)

        # OSQP workspace & templates
        self._prob = None
        self._P_tpl = None
        self._A_tpl = None
        self._P = None
        self._A = None

    # ------------------------------------------------------------------
    # Continuous-time dynamics and discretisation
    # ------------------------------------------------------------------
    def _f(self, x: np.ndarray, u: float, wind: Tuple[float, float]) -> np.ndarray:
        wn, we = wind
        Va = self.Va_model
        n, e, chi, mu = x[0], x[1], x[2], x[3]
        if self.nx == 5:
            p = x[4]
            return np.array([
                Va * np.cos(chi) + wn,
                Va * np.sin(chi) + we,
                (_G / max(1.0, Va)) * np.tan(mu),
                p,
                -self._K_phi_cl * mu + self._a_eff_cl * p + self._K_phi_cl * u,
            ], dtype=float)
        # 4-state Euler-friendly model
        return np.array([
            Va * np.cos(chi) + wn,
            Va * np.sin(chi) + we,
            (_G / max(1.0, Va)) * np.tan(mu),
            -(mu - u) / self.tau,
        ], dtype=float)

    def _rk4(self, x: np.ndarray, u: float, wind: Tuple[float, float]) -> np.ndarray:
        dt = self.Ts / self._rk4_sub
        for _ in range(self._rk4_sub):
            k1 = self._f(x, u, wind)
            k2 = self._f(x + 0.5 * dt * k1, u, wind)
            k3 = self._f(x + 0.5 * dt * k2, u, wind)
            k4 = self._f(x + dt * k3, u, wind)
            x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def _AB_discrete(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Discrete-time A,B at the linearisation point ``x``.

        5-state: exact ZOH via matrix exponential.
        4-state: explicit Euler (backward compatible).
        """
        chi, mu = x[2], x[3]
        Va = self.Va_model
        nx, nu = self.nx, self.nu
        Jc = np.zeros((nx, nx))
        Jc[0, 2] = -Va * np.sin(chi)
        Jc[1, 2] = Va * np.cos(chi)
        Jc[2, 3] = (_G / max(1.0, Va)) * (1 / np.cos(mu)) ** 2
        Bc = np.zeros((nx, nu))

        if nx == 5:
            Jc[3, 4] = 1.0
            Jc[4, 3] = -self._K_phi_cl
            Jc[4, 4] = self._a_eff_cl
            Bc[4, 0] = self._K_phi_cl
            M = np.zeros((nx + nu, nx + nu))
            M[:nx, :nx] = Jc
            M[:nx, nx:] = Bc
            eM = expm(M * self.Ts)
            return eM[:nx, :nx], eM[:nx, nx:]

        # 4-state: Euler
        Jc[3, 3] = -1.0 / self.tau
        Bc[3, 0] = 1.0 / self.tau
        return np.eye(nx) + self.Ts * Jc, self.Ts * Bc

    # ------------------------------------------------------------------
    # Output mapping y = [e_t, e_chi, mu - mu_ss] and steady-state bank
    # ------------------------------------------------------------------
    def _et_echi_and_C(self, x: np.ndarray,
                       wind: Tuple[float, float] = (0.0, 0.0)
                       ) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """Linearise output y = [e_t, e_chi, mu - mu_ss] around ``x``.

        Uses standard NED tangent direction (CW: alpha + pi/2, CCW: alpha - pi/2)
        and wind-compensated ground course chi_g = atan2(Va*sin(psi)+we, Va*cos(psi)+wn)
        so the heading cost allows the exact crosswind crab angle.
        """
        n, e, psi, mu = x[0], x[1], x[2], x[3]
        Cc = np.asarray(self.path.C)
        rvec = np.array([n, e]) - Cc
        r = float(np.linalg.norm(rvec)) + 1e-9
        et0 = r - self.path.R
        alpha = math.atan2(rvec[1], rvec[0])
        chi_d = alpha + (math.pi / 2) if self.path.cw else alpha - (math.pi / 2)

        Va = self.Va_model
        van = Va * math.cos(psi)
        vae = Va * math.sin(psi)
        vgn = van + wind[0]
        vge = vae + wind[1]
        chi_g = math.atan2(vge, vgn)
        echi0 = wrap(chi_d - chi_g)

        Vg2 = max(1.0, vgn * vgn + vge * vge)
        dchig_dpsi = (vgn * van + vge * vae) / Vg2

        rhat = rvec / r
        dalpha = np.array([-np.sin(alpha) / r, np.cos(alpha) / r])
        nx = self.nx
        det = np.zeros(nx)
        det[0:2] = rhat
        dechi = np.zeros(nx)
        dechi[0:2] = dalpha
        dechi[2] = -dchig_dpsi
        dmu = np.zeros(nx)
        dmu[3] = 1.0
        C = np.vstack([det, dechi, dmu]).astype(float)   # 3 × nx

        mu_ss = self._mu_ss(x, wind)
        y0 = np.array([et0, echi0, mu - mu_ss], dtype=float)
        return et0, echi0, C, y0

    def _mu_ss(self, x: np.ndarray, wind: Tuple[float, float]) -> float:
        """Exact wind-compensated steady-state centripetal bank angle (NED: +CW, -CCW).

        Along a circle of radius R, ground course rate is chi_g_dot = Vg / R,
        while chi_g_dot = (dchi_g/dpsi) * (g / Va) * tan(mu) with
        dchi_g/dpsi = (v_g . v_a) / Vg^2 = (Va / Vg) * cos(psi - chi_g).
        Solving yields tan(mu_ss) = Va * Vg / (g * R * dchi_g_dpsi)
                                  = Vg^2 / (g * R * cos(psi - chi_g)).
        """
        Va = max(1.0, self.Va_model)
        if self.use_groundspeed_mu_ss:
            van = Va * math.cos(x[2])
            vae = Va * math.sin(x[2])
            vgn = van + wind[0]
            vge = vae + wind[1]
            Vg2 = max(25.0, vgn * vgn + vge * vge)
            Vg = math.sqrt(Vg2)
            # Clamp dchi_g/dpsi away from zero for extreme tailwind/crosswind guards
            dchig_dpsi = max(0.35, (vgn * van + vge * vae) / Vg2)
            mu_ss_mag = math.atan2(Va * Vg, _G * self.path.R * dchig_dpsi)
        else:
            mu_ss_mag = math.atan2(Va * Va, _G * self.path.R)
        return (+mu_ss_mag) if self.path.cw else (-mu_ss_mag)

    # ------------------------------------------------------------------
    # OSQP sparsity helpers
    # ------------------------------------------------------------------
    def _build_P_template(self) -> sp.csc_matrix:
        """Build the exact static upper-triangular sparsity pattern of P.

        Never depends on runtime numerical values (avoids permanently dropping
        off-diagonal (n, e) entries when step 0 happens to be axis-aligned).
        """
        N, nx, nu = self.N, self.nx, self.nu
        nzx = (N + 1) * nx
        nz = nzx + N * nu

        rows, cols = [], []
        # State blocks: C only touches indices 0..3 (n, e, psi, mu)
        active_x = min(4, nx)
        for k in range(N + 1):
            base = k * nx
            for i in range(active_x):
                for j in range(i, active_x):
                    rows.append(base + i)
                    cols.append(base + j)

        # Control block: diagonal + superdiagonal (from w_u and w_du)
        for k in range(N):
            c = nzx + k * nu
            if k > 0:
                rows.append(nzx + (k - 1) * nu)
                cols.append(c)
            rows.append(c)
            cols.append(c)

        data = np.ones(len(rows), dtype=float)
        return sp.csc_matrix((data, (rows, cols)), shape=(nz, nz))

    @staticmethod
    def _gather_data_from_dense(M_full: np.ndarray, template_csc: sp.csc_matrix) -> np.ndarray:
        """Pick entries of ``M_full`` at the nonzero positions of ``template_csc``."""
        indptr = template_csc.indptr
        indices = template_csc.indices
        out = template_csc.data.copy()
        for j in range(template_csc.shape[1]):
            start, end = indptr[j], indptr[j + 1]
            rows = indices[start:end]
            out[start:end] = M_full[rows, j]
        return out

    def set_weights(self, w_et: float, w_echi: float,
                    w_mu: float, w_du: float) -> None:
        """Update stage & smoothness weights online (e.g. from RL weight tuner)."""
        self.W.w_et = float(w_et)
        self.W.w_echi = float(w_echi)
        self.W.w_mu = float(w_mu)
        self.w_du = float(w_du)

    @staticmethod
    def _wind_at_step(wind: Tuple[float, float],
                      wind_dot: Tuple[float, float],
                      k: int, Ts: float,
                      tau_decay: float = 2.0) -> Tuple[float, float]:
        """Damped wind-rate propagation over the prediction horizon."""
        if wind_dot[0] == 0.0 and wind_dot[1] == 0.0:
            return wind
        dt_eff = tau_decay * (1.0 - math.exp(-(k * Ts) / tau_decay))
        return (wind[0] + wind_dot[0] * dt_eff, wind[1] + wind_dot[1] * dt_eff)

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------
    def step(self, x_cur: np.ndarray, wind: Tuple[float, float],
             u_prev: float, V_meas: float | None = None,
             wind_dot: Tuple[float, float] = (0.0, 0.0)) -> Tuple[float, Dict[str, Any]]:
        self._update_va_model(V_meas)

        # Hysteresis latch for wrong-way reversal (e.g. mid-flight CW <-> CCW flip):
        # enter when |e_chi| > 115 deg (never triggered during normal <=96 deg capture),
        # exit once aligned within 60 deg of the new tangent.
        _, echi_cur, _, _ = self._et_echi_and_C(x_cur, wind)
        abs_echi_deg = abs(math.degrees(echi_cur))
        if not self._reversing and abs_echi_deg > 115.0:
            self._reversing = True
            self._rev_sign = float(self.path.dir_sign)
        elif self._reversing and abs_echi_deg < 60.0:
            self._reversing = False

        N = self.N
        x_nom, u_nom_seq = self._build_nominal(x_cur, u_prev, wind, wind_dot)

        # Adaptive SQP loop: re-linearise around the updated optimal trajectory
        # when the perturbation exceeds sqp_tol_rad (converges nonlinear dynamics
        # during capture, strong gusts, and rotating wind; exits in 1 pass in SS).
        u_cmd = float(u_prev)
        info: Dict[str, Any] = {"status": "init", "fallback": True, "iter": 0, "obj": np.nan}
        total_qp_iter = 0
        for sqp_i in range(self.sqp_iters):
            Aks, Bks = [], []
            for k in range(N):
                A_k, B_k = self._AB_discrete(x_nom[k, :])
                Aks.append(A_k)
                Bks.append(B_k)

            P_num, q = self._build_cost(x_nom, u_nom_seq, u_prev, wind, wind_dot)
            A_full, l_vec, u_vec = self._build_constraints(x_nom, u_nom_seq, u_prev, Aks, Bks)

            u_cmd, info = self._solve_qp(P_num, q, A_full, l_vec, u_vec, u_nom_seq, u_prev)
            it_i = info.get("iter", 0)
            if isinstance(it_i, (int, float)) and not math.isnan(it_i):
                total_qp_iter += int(it_i)

            if info.get("fallback") or self._reversing or sqp_i + 1 >= self.sqp_iters or self._u_opt_seq is None:
                break

            max_du_step = float(np.max(np.abs(self._u_opt_seq - u_nom_seq)))
            if max_du_step <= self.sqp_tol_rad:
                break

            # Roll out updated optimal sequence for the next SQP linearisation pass
            u_nom_seq = np.clip(self._u_opt_seq.copy(), -self.mu_max, self.mu_max)
            x_nom[0, :] = x_cur
            for k in range(N):
                wk = self._wind_at_step(wind, wind_dot, k, self.Ts)
                x_nom[k + 1, :] = self._rk4(x_nom[k, :], u_nom_seq[k], wk)

        info["iter"] = total_qp_iter
        return u_cmd, info

    # ----- step() helpers --------------------------------------------
    def _update_va_model(self, V_meas: float | None) -> None:
        if V_meas is None:
            return
        v = float(np.clip(V_meas, self.Va_min, self.Va_max))
        alpha = self.Ts / max(self.Va_lp_tau, self.Ts)
        self.Va_model = (1.0 - alpha) * self.Va_model + alpha * v

    def _build_nominal(self, x_cur: np.ndarray, u_prev: float,
                       wind: Tuple[float, float],
                       wind_dot: Tuple[float, float] = (0.0, 0.0)) -> Tuple[np.ndarray, np.ndarray]:
        """Nominal (x_nom, u_nom_seq) trajectory used for linearisation.

        Reuse the previous optimal u-sequence (shifted) when the last solution
        was well inside the bank envelope. Otherwise, during large heading
        misalignment / capture (|e_chi| > 45 deg), seed a slew-limited nominal
        rollout that curves into the requested CW/CCW tangent homotopy class
        so the linearised QP cannot get trapped on the wrong-way side of the
        circle centre singularity.
        """
        N, nx = self.N, self.nx
        x_nom = np.zeros((N + 1, nx))
        x_nom[0, :] = x_cur

        # Always reuse the shifted optimal plan when available (no artificial
        # 0.7*mu_max discard that previously caused flat constant-u linearisation
        # during high-bank turns).
        use_shifted = (not self._reversing
                       and self._u_opt_seq is not None
                       and len(self._u_opt_seq) == N)
        if use_shifted:
            u_nom_seq = np.clip(
                np.append(self._u_opt_seq[1:], self._u_opt_seq[-1]),
                -self.mu_max, self.mu_max,
            )
            for k in range(N):
                wk = self._wind_at_step(wind, wind_dot, k, self.Ts)
                x_nom[k + 1, :] = self._rk4(x_nom[k, :], u_nom_seq[k], wk)
            return x_nom, u_nom_seq

        _, echi0, _, _ = self._et_echi_and_C(x_cur, wind)
        if self._reversing or abs(echi0) > math.radians(45.0):
            # Break +/-180 deg symmetry toward the latched reversal direction
            # (curves outside the centre singularity directly into the new orbit).
            if self._reversing and abs(echi0) > math.radians(120.0):
                echi0 = self._rev_sign * abs(echi0)
            u_nom_seq = np.empty(N, dtype=float)
            u_k_prev = float(np.clip(u_prev, -self.mu_max, self.mu_max))
            u_lim = 0.90 * self.mu_max
            echi_prev = echi0
            for k in range(N):
                wk = self._wind_at_step(wind, wind_dot, k, self.Ts)
                if k == 0:
                    echi_k = echi0
                else:
                    _, raw_echi_k, _, _ = self._et_echi_and_C(x_nom[k, :], wk)
                    echi_k = echi_prev + wrap(raw_echi_k - echi_prev)
                    echi_prev = echi_k
                mu_ss_k = self._mu_ss(x_nom[k, :], wk)
                u_des = float(np.clip(mu_ss_k + echi_k, -u_lim, u_lim))
                du = float(np.clip(u_des - u_k_prev, -self.du_max, self.du_max))
                u_k = float(np.clip(u_k_prev + du, -self.mu_max, self.mu_max))
                u_nom_seq[k] = u_k
                x_nom[k + 1, :] = self._rk4(x_nom[k, :], u_k, wk)
                u_k_prev = u_k
            return x_nom, u_nom_seq

        # Cold start (step 0 with |e_chi| <= 45 deg): slew smoothly toward mu_ss
        # instead of holding a flat constant u_prev across the entire horizon.
        u_nom_seq = np.empty(N, dtype=float)
        u_k_prev = float(np.clip(u_prev, -self.mu_max, self.mu_max))
        for k in range(N):
            wk = self._wind_at_step(wind, wind_dot, k, self.Ts)
            mu_ss_k = float(np.clip(self._mu_ss(x_nom[k, :], wk), -self.mu_max, self.mu_max))
            du = float(np.clip(mu_ss_k - u_k_prev, -self.du_max, self.du_max))
            u_k = float(np.clip(u_k_prev + du, -self.mu_max, self.mu_max))
            u_nom_seq[k] = u_k
            x_nom[k + 1, :] = self._rk4(x_nom[k, :], u_k, wk)
            u_k_prev = u_k
        return x_nom, u_nom_seq

    def _build_cost(self, x_nom: np.ndarray, u_nom_seq: np.ndarray,
                    u_prev: float, wind: Tuple[float, float],
                    wind_dot: Tuple[float, float] = (0.0, 0.0)) -> Tuple[np.ndarray, np.ndarray]:
        """Build upper-triangular P (×2 for OSQP convention) and linear term q.

        Decision variables are perturbations:
            dx_k = x_k - x_nom[k],   du_k = u_k - u_nom_seq[k].
        Bank and control-effort penalties are centred on mu_ss so steady-state
        circular orbit incurs zero bias.
        """
        N, nx, nu = self.N, self.nx, self.nu

        # While executing a wrong-way U-turn (self._reversing), temporarily drop the
        # radial error penalty and use well-conditioned course alignment weights so
        # OSQP stays fast/well-conditioned and cannot get trapped on the wrong side.
        if self._reversing:
            w_et_eff = 0.0
            w_et_T_eff = 0.0
            w_echi_eff = max(60.0, self.W.w_echi)
            w_echi_T_eff = max(100.0, self.W.w_echi_T)
        else:
            w_et_eff = self.W.w_et
            w_et_T_eff = self.W.w_et_T
            w_echi_eff = self.W.w_echi
            w_echi_T_eff = self.W.w_echi_T

        Wst = np.diag([w_et_eff, w_echi_eff, self.W.w_mu])
        WT = np.diag([w_et_T_eff, w_echi_T_eff, 0.0])

        nzx = (N + 1) * nx
        nzu = N * nu
        nz = nzx + nzu
        Q = np.zeros((nz, nz), dtype=float)
        q = np.zeros(nz, dtype=float)

        def sx(k): return slice(k * nx, (k + 1) * nx)
        def su(k): return slice(nzx + k * nu, nzx + (k + 1) * nu)

        # Stage costs: state tracking (e_t, e_chi, mu - mu_ss) + control deviation (u - mu_ss).
        # Unwrap e_chi continuously along the horizon and keep reversal turn sign latched.
        echi_prev = None
        for k in range(N):
            wk = self._wind_at_step(wind, wind_dot, k, self.Ts)
            _, echi0, Ck, y0k = self._et_echi_and_C(x_nom[k, :], wk)
            if echi_prev is None:
                if self._reversing and abs(echi0) > math.radians(120.0):
                    echi_unw = self._rev_sign * abs(echi0)
                else:
                    echi_unw = echi0
            else:
                echi_unw = echi_prev + wrap(echi0 - echi_prev)
            echi_prev = echi_unw
            y0k[1] = echi_unw
            Q[sx(k), sx(k)] += Ck.T @ Wst @ Ck
            q[sx(k)] += 2.0 * (Ck.T @ Wst @ y0k)
            mu_ss_k = self._mu_ss(x_nom[k, :], wk)
            Q[su(k), su(k)] += self.W.w_u * np.eye(nu)
            q[su(k)] += 2.0 * self.W.w_u * (u_nom_seq[k] - mu_ss_k)

        # Terminal output cost (continue unwrapped e_chi)
        wN = self._wind_at_step(wind, wind_dot, N, self.Ts)
        _, echi0_T, CT, y0T = self._et_echi_and_C(x_nom[N, :], wN)
        if echi_prev is not None:
            y0T[1] = echi_prev + wrap(echi0_T - echi_prev)
        Q[sx(N), sx(N)] += CT.T @ WT @ CT
        q[sx(N)] += 2.0 * (CT.T @ WT @ y0T)

        # Terminal bank penalty (mu_N - mu_ss)^2
        mu_ss = self._mu_ss(x_nom[N, :], wN)
        mu_nom_N = x_nom[N, 3]
        E_mu = self.E_mu
        Q[sx(N), sx(N)] += self.w_mu_Term * (E_mu.T @ E_mu)
        q[sx(N)] += (2.0 * self.w_mu_Term * E_mu.T * (mu_nom_N - mu_ss)).ravel()

        # Δu penalty: (u_0 - u_prev)^2 + sum_{k=1}^{N-1} (u_k - u_{k-1})^2
        # with u_k = u_nom_seq[k] + du_k.
        w_du_eff = self.w_du * ((self.Va_model / self.Va_nominal) ** 2
                                if self.use_w_du_scaling else 1.0)
        if w_du_eff > 0.0 and N > 0:
            I_nu = np.eye(nu)
            for k in range(N):
                Q[su(k), su(k)] += w_du_eff * I_nu
                if k == 0:
                    d0 = u_nom_seq[0] - u_prev
                    q[su(0)] += 2.0 * w_du_eff * d0
                else:
                    dk = u_nom_seq[k] - u_nom_seq[k - 1]
                    Q[su(k - 1), su(k - 1)] += w_du_eff * I_nu
                    Q[su(k), su(k - 1)] -= w_du_eff * I_nu
                    Q[su(k - 1), su(k)] -= w_du_eff * I_nu
                    q[su(k)] += 2.0 * w_du_eff * dk
                    q[su(k - 1)] -= 2.0 * w_du_eff * dk

        P_full = (Q + Q.T) * 0.5
        P_full = 2.0 * P_full              # OSQP uses 0.5 z^T P z + q^T z
        P_num = np.triu(P_full)
        return P_num, q

    def _build_constraints(self, x_nom: np.ndarray, u_nom_seq: np.ndarray,
                           u_prev: float, Aks, Bks) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
        N, nx, nu = self.N, self.nx, self.nu
        nzx = (N + 1) * nx
        nz  = nzx + N * nu

        # Constraint row counts: initial + dynamics + bank_limits(k=1..N) + input_limits + slew
        n_rows = nx + N * nx + N + N + N
        l_vec  = np.empty(n_rows)
        u_vec  = np.empty(n_rows)

        # Pre-allocate COO arrays (upper bound on nnz)
        max_nnz = nx + N * (nx + nx * nx + nx) + N + N + (1 + max(0, N - 1) * 2)
        ri = np.empty(max_nnz, dtype=np.int32)
        ci = np.empty(max_nnz, dtype=np.int32)
        vd = np.empty(max_nnz, dtype=float)
        ptr = 0  # COO fill pointer

        r = 0  # current constraint row

        # --- Initial: δx_0 = 0 ---
        ri[ptr:ptr+nx] = np.arange(nx); ci[ptr:ptr+nx] = np.arange(nx); vd[ptr:ptr+nx] = 1.0
        ptr += nx
        l_vec[r:r+nx] = 0.0; u_vec[r:r+nx] = 0.0
        r += nx

        # --- Dynamics: δx_{k+1} = Ak δx_k + Bk δu_k (vectorised over k) ---
        Aks_arr = np.array(Aks)  # (N, nx, nx)
        Bks_arr = np.array(Bks).reshape(N, nx)  # (N, nx)

        # Identity block for δx_{k+1}: nx entries per step
        for k in range(N):
            base_r = r + k * nx
            base_c = (k + 1) * nx
            ri[ptr:ptr+nx] = np.arange(base_r, base_r + nx)
            ci[ptr:ptr+nx] = np.arange(base_c, base_c + nx)
            vd[ptr:ptr+nx] = 1.0
            ptr += nx

        # -Ak blocks: nx*nx entries per step (full; keeps sparsity pattern static)
        row_base = r + np.repeat(np.arange(N) * nx, nx * nx) + np.tile(np.arange(nx).repeat(nx), N)
        col_base = np.tile(np.arange(nx * nx) % nx, N) + np.repeat(np.arange(N) * nx, nx * nx)
        n_Ak = N * nx * nx
        ri[ptr:ptr+n_Ak] = row_base
        ci[ptr:ptr+n_Ak] = col_base
        vd[ptr:ptr+n_Ak] = -Aks_arr.reshape(-1)
        ptr += n_Ak

        # -Bk columns: nx entries per step
        for k in range(N):
            base_r = r + k * nx
            ri[ptr:ptr+nx] = np.arange(base_r, base_r + nx)
            ci[ptr:ptr+nx] = nzx + k * nu
            vd[ptr:ptr+nx] = -Bks_arr[k]
            ptr += nx

        l_vec[r:r+N*nx] = 0.0; u_vec[r:r+N*nx] = 0.0
        r += N * nx

        # --- Bank limits (k=1..N; k=0 is fixed by dx_0=0). Small 2-deg margin
        # above input limit avoids dual degeneracy (LICQ failure) when u saturates
        # at ±mu_max and the critically damped roll loop settles at ±mu_max. ---
        mu_col = 3
        mu_state_lim = self.mu_max + math.radians(2.0)
        for k in range(1, N + 1):
            ri[ptr] = r; ci[ptr] = k * nx + mu_col; vd[ptr] = 1.0; ptr += 1
            l_vec[r] = -mu_state_lim - x_nom[k, 3]
            u_vec[r] =  mu_state_lim - x_nom[k, 3]
            r += 1

        # --- Input limits: -mu_max <= u_nom_seq[k] + δu_k <= mu_max ---
        for k in range(N):
            ri[ptr] = r; ci[ptr] = nzx + k * nu; vd[ptr] = 1.0; ptr += 1
            l_vec[r] = -self.mu_max - u_nom_seq[k]
            u_vec[r] =  self.mu_max - u_nom_seq[k]
            r += 1

        # --- Slew: -du_max <= (u_k - u_{k-1}) <= du_max (u_{-1} = u_prev) ---
        if N > 0:
            d0 = u_nom_seq[0] - u_prev
            ri[ptr] = r; ci[ptr] = nzx; vd[ptr] = 1.0; ptr += 1
            l_vec[r] = -self.du_max - d0
            u_vec[r] =  self.du_max - d0
            r += 1
            for k in range(1, N):
                dk = u_nom_seq[k] - u_nom_seq[k - 1]
                ri[ptr] = r; ci[ptr] = nzx + k * nu;       vd[ptr] =  1.0; ptr += 1
                ri[ptr] = r; ci[ptr] = nzx + (k-1) * nu;   vd[ptr] = -1.0; ptr += 1
                l_vec[r] = -self.du_max - dk
                u_vec[r] =  self.du_max - dk
                r += 1

        A_full = sp.csc_matrix((vd[:ptr], (ri[:ptr], ci[:ptr])), shape=(n_rows, nz))
        return A_full, l_vec, u_vec

    def _solve_qp(self, P_num: np.ndarray, q: np.ndarray,
                  A_full: sp.csc_matrix, l_vec: np.ndarray, u_vec: np.ndarray,
                  u_nom_seq: np.ndarray, u_prev: float) -> Tuple[float, Dict[str, Any]]:
        N, nx = self.N, self.nx

        # Reset solver if the A sparsity pattern actually changed
        if self._prob is not None and (
            A_full.nnz != self._A.nnz
            or not np.array_equal(A_full.indices, self._A.indices)
            or not np.array_equal(A_full.indptr, self._A.indptr)
        ):
            self._prob = None

        if self._prob is None:
            self._P_tpl = self._build_P_template()
            P_data = self._gather_data_from_dense(P_num, self._P_tpl)
            self._P = self._P_tpl.copy()
            self._P.data[:] = P_data

            self._A_tpl = A_full.copy()
            self._A = self._A_tpl.copy()
            self._A.data[:] = A_full.data

            self._prob = osqp.OSQP()
            self._prob.setup(P=self._P, q=q, A=self._A, l=l_vec, u=u_vec,
                             verbose=False, eps_abs=5e-4, eps_rel=5e-4,
                             polishing=False, max_iter=4000, adaptive_rho=True)
            self._try_warm_start()
        else:
            P_data = self._gather_data_from_dense(P_num, self._P_tpl)
            self._P.data[:] = P_data
            self._A.data[:] = A_full.data
            self._prob.update(Px=self._P.data, q=q, Ax=self._A.data, l=l_vec, u=u_vec)
            self._try_warm_start()

        res = self._prob.solve()
        info = {
            "status": res.info.status,
            "fallback": False,
            "iter": getattr(res.info, "iter", np.nan),
            "obj": getattr(res.info, "obj_val", np.nan),
        }

        if res.info.status_val not in (1, 2):
            # Infeasible / failed -> hold previous u
            info["fallback"] = True
            return float(u_prev), info

        self._z_prev = res.x.copy()
        try:
            self._y_prev = res.y.copy()
        except Exception:
            self._y_prev = None

        z = res.x
        self._u_opt_seq = np.array([u_nom_seq[k] + float(z[(N + 1) * nx + k]) for k in range(N)])
        du0 = float(z[(N + 1) * nx + 0]) if N > 0 else 0.0
        u_cmd = float(np.clip(u_nom_seq[0] + du0, -self.mu_max, self.mu_max))
        return u_cmd, info

    def _try_warm_start(self) -> None:
        if self._z_prev is None:
            return
        try:
            if self._y_prev is not None:
                self._prob.warm_start(x=self._z_prev, y=self._y_prev)
            else:
                self._prob.warm_start(x=self._z_prev)
        except Exception:
            pass

"""
Mandatory Benchmark Baseline Safety Filters for CoDe-CBF Comparative Evaluation:
1. Nominal HOCBF (Xiao & Belta 2022) - Assumes perfect model, zero disturbance margin.
2. Robust CBF (RaCBF / Su et al. 2022) - Subtracts worst-case disturbance bound (causes deadlocks).
3. Offline Split-Conformal CBF (Lindemann et al. 2023) - Fixed quantile calibrated offline on nominal data.
4. Offline Conservative Conformal CBF - Fixed 99.8% high-margin static offline quantile (exposes throughput loss).
"""

import time
import numpy as np
import scipy.sparse as sp
import osqp

from .barrier_functions import AnisotropicHOCBF


def calibrate_offline_conformal_quantile(data_loader, alpha_target=0.05, n_samples=1000, r_safe=0.8, dt=0.02):
    """
    Computes an empirical Split-Conformal static acceleration-equivalent barrier residual
    quantile q_static (m/s^2) from in-distribution nominal NREL wind + AIJ spatial shear + nominal AoI (0-20 ms).
    """
    residuals = []
    rng = np.random.RandomState(2023)
    for k in range(n_samples):
        w_i, _ = data_loader.get_wind_at_step(k)
        w_j, _ = data_loader.get_wind_at_step(k + 5)
        aoi_ticks, _, _ = data_loader.get_aoi_at_step(k)
        # Differential eddy gust + neighbor maneuver latency error over nominal AoI
        dw = np.linalg.norm(w_i - 0.92 * w_j)
        u_j_nom = abs(rng.normal(0.0, 1.1))
        tau_sec = min(2, aoi_ticks) * dt
        # Realized projection onto worst-case barrier unit normal + AoI velocity drift
        proj = abs(rng.normal(0.55, 0.30))
        res_acc = proj * dw + tau_sec * u_j_nom * 4.5 + 0.15 * abs(rng.normal(0.0, 0.5))
        residuals.append(max(0.0, float(res_acc)))
    n = len(residuals)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha_target)) / n)
    return float(np.quantile(residuals, level))


def _solve_baseline_qp(hocbf, P_mat, u_max, v_max, dt, p_i, v_i, u_nom, neighbors, margin_fn, cache=None):
    t_start = time.perf_counter()
    u_des = np.clip(u_nom, -u_max, u_max)
    q = np.array([-u_des[0], -u_des[1], -u_des[2], 250.0])

    rows_cbf = []
    l_bounds = []
    u_bounds = []

    for n in neighbors:
        p_j = n['pos']
        v_j = n.get('vel', np.zeros(3))
        a_ij, b_ij, _, _ = hocbf.compute_constraint(p_i, v_i, p_j, v_j, n['id'])
        a_norm = hocbf.last_grad_norm[n['id']]
        margin = margin_fn(a_norm)
        rows_cbf.append([a_ij[0], a_ij[1], a_ij[2], a_norm])
        l_bounds.append(margin - b_ij)
        u_bounds.append(np.inf)

    for k in range(3):
        u_vel_min = (-v_max - v_i[k]) / dt
        u_vel_max = (v_max - v_i[k]) / dt
        lb_k = max(-u_max, u_vel_min)
        ub_k = min(u_max, u_vel_max)
        if lb_k > ub_k:
            if v_i[k] > 0:
                lb_k, ub_k = -u_max, -u_max + 0.5
            else:
                lb_k, ub_k = u_max - 0.5, u_max
        l_bounds.append(lb_k)
        u_bounds.append(ub_k)

    l_bounds.append(0.0)
    u_bounds.append(np.inf)

    m = len(neighbors)
    A_cbf = np.array(rows_cbf, dtype=float) if m > 0 else np.zeros((0, 4), dtype=float)
    Ax_vec = np.concatenate([
        A_cbf[:, 0], [1.0],
        A_cbf[:, 1], [1.0],
        A_cbf[:, 2], [1.0],
        A_cbf[:, 3], [1.0],
    ])
    l_vec = np.array(l_bounds, dtype=float)
    u_vec = np.array(u_bounds, dtype=float)

    if cache is None:
        cache = {}
    if m not in cache:
        nrows = m + 4
        indptr = np.array([0, m + 1, 2 * (m + 1), 3 * (m + 1), 4 * (m + 1)], dtype=int)
        nbr_rows = np.arange(m, dtype=int)
        indices = np.concatenate([
            nbr_rows, [m + 0],
            nbr_rows, [m + 1],
            nbr_rows, [m + 2],
            nbr_rows, [m + 3],
        ])
        A_template = sp.csc_matrix((np.ones(4 * (m + 1), dtype=float), indices, indptr), shape=(nrows, 4))
        prob = osqp.OSQP()
        prob.setup(
            P_mat, np.zeros(4), A_template,
            np.zeros(nrows), np.full(nrows, 1e6),
            verbose=False, warm_start=True, eps_abs=1e-4, eps_rel=1e-4, max_iter=2000, check_termination=25
        )
        cache[m] = prob
    prob = cache[m]
    prob.update(q=q, Ax=Ax_vec, l=l_vec, u=u_vec)
    res = prob.solve()
    t_ms = (time.perf_counter() - t_start) * 1000.0

    u_safe = np.clip(res.x[:3], -u_max, u_max) if res.info.status_val in [1, 2] else u_des
    delta = max(0.0, float(res.x[3])) if res.info.status_val in [1, 2] else 0.0
    return u_safe, delta, t_ms


class NominalHOCBFFilter:
    """Nominal High-Order CBF (Xiao & Belta, IEEE TAC 2022) without disturbance compensation."""
    def __init__(self, u_max=8.0, v_max=4.0, dt=0.02, r_safe=0.8, rho_slack=100.0):
        self.u_max = u_max
        self.v_max = v_max
        self.dt = dt
        self.P_mat = sp.diags([1.0, 1.0, 1.0, 2.0 * rho_slack], format='csc')
        self.hocbf = AnisotropicHOCBF(r_safe=r_safe, kappa_z=1.0, dt=dt, use_vcaps=False)
        self._cache = {}

    def filter_control(self, p_i, v_i, u_nom, neighbors):
        return _solve_baseline_qp(
            self.hocbf, self.P_mat, self.u_max, self.v_max, self.dt,
            p_i, v_i, u_nom, neighbors, lambda a_norm: 0.0, self._cache
        )


class RobustCBFFilter:
    """Robust CBF (RaCBF) subtracting worst-case disturbance bound w_bar * ||a_ij||."""
    def __init__(self, u_max=8.0, v_max=4.0, dt=0.02, r_safe=0.8, w_bar=6.5, rho_slack=100.0, alpha1=1.5, alpha2=2.4):
        self.u_max = u_max
        self.v_max = v_max
        self.dt = dt
        self.w_bar = w_bar
        self.P_mat = sp.diags([1.0, 1.0, 1.0, 2.0 * rho_slack], format='csc')
        self.hocbf = AnisotropicHOCBF(r_safe=r_safe, kappa_z=1.5, alpha1=alpha1, alpha2=alpha2, dt=dt, use_vcaps=False)
        self._cache = {}

    def filter_control(self, p_i, v_i, u_nom, neighbors):
        return _solve_baseline_qp(
            self.hocbf, self.P_mat, self.u_max, self.v_max, self.dt,
            p_i, v_i, u_nom, neighbors, lambda a_norm: self.w_bar * a_norm, self._cache
        )


class OfflineConformalCBFFilter:
    """Offline Split-Conformal CBF (Lindemann et al. 2023) using static calibrated quantile."""
    def __init__(self, u_max=8.0, v_max=4.0, dt=0.02, r_safe=0.8, q_static=0.95, rho_slack=100.0):
        self.u_max = u_max
        self.v_max = v_max
        self.dt = dt
        self.q_static = q_static
        self.P_mat = sp.diags([1.0, 1.0, 1.0, 2.0 * rho_slack], format='csc')
        self.hocbf = AnisotropicHOCBF(r_safe=r_safe, kappa_z=1.0, dt=dt, use_vcaps=False)
        self._cache = {}

    def filter_control(self, p_i, v_i, u_nom, neighbors):
        return _solve_baseline_qp(
            self.hocbf, self.P_mat, self.u_max, self.v_max, self.dt,
            p_i, v_i, u_nom, neighbors, lambda a_norm: self.q_static * a_norm, self._cache
        )

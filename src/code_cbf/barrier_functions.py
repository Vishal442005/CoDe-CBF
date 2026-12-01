"""
High-Order Control Barrier Function (HOCBF) with Dynamic Wake-Deflected Downwash Metric
and Velocity-Closing Adaptive Pole Scaling (V-CAPS).
"""

import numpy as np


class AnisotropicHOCBF:
    def __init__(
        self,
        r_safe=0.8,              # Minimum lateral safe Euclidean radius (m)
        kappa_z=2.0,             # Vertical downwash clearance inflation factor
        alpha1=6.0,              # Base first-order HOCBF class-K pole
        alpha2=6.5,              # Base second-order HOCBF class-K pole
        dt=0.02,                 # 50 Hz control interval
        v_induced=4.5,           # Rotor induced hover velocity (m/s) for x500
        kappa_v=0.65,            # V-CAPS closing-velocity braking expansion gain
        v_max=4.0,               # Reference max speed for V-CAPS normalization
        use_vcaps=True           # Enable V-CAPS adaptive pole scaling
    ):
        self.r_safe = r_safe
        self.kappa_z = kappa_z
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.dt = dt
        self.v_induced = v_induced
        self.kappa_v = kappa_v
        self.v_max = v_max
        self.use_vcaps = use_vcaps

        # State memory for adaptive poles, wake frame, and neighbor acceleration estimator
        self.last_alpha1 = {}
        self.last_grad_norm = {}
        self.last_E_mat = {}
        self.prev_v_nbr = {}
        self.est_a_nbr = {}

    def estimate_neighbor_acc(self, neighbor_id, v_raw, aoi_ticks):
        """Causal second-order neighbor acceleration estimate from received odometry velocity."""
        if aoi_ticks > 2:
            # Under burst AoI staleness, decay stale acceleration prior conservatively to zero
            self.prev_v_nbr[neighbor_id] = v_raw.copy()
            self.est_a_nbr[neighbor_id] = np.zeros(3)
            return np.zeros(3)
        if neighbor_id not in self.prev_v_nbr:
            self.prev_v_nbr[neighbor_id] = v_raw.copy()
            self.est_a_nbr[neighbor_id] = np.zeros(3)
            return np.zeros(3)
        a_est = (v_raw - self.prev_v_nbr[neighbor_id]) / self.dt
        self.prev_v_nbr[neighbor_id] = v_raw.copy()
        a_est = np.clip(a_est, -6.0, 6.0)
        # Mild low-pass smoothing
        a_smooth = 0.6 * self.est_a_nbr.get(neighbor_id, np.zeros(3)) + 0.4 * a_est
        self.est_a_nbr[neighbor_id] = a_smooth
        return a_smooth

    def compute_adaptive_poles(self, dp, dv):
        """
        Velocity-Closing Adaptive Pole Scaling (V-CAPS):
        Reduces class-K poles smoothly under high head-on closing speed v_rel > 0
        so braking initiates outside kinetic stopping distance, keeping slack delta* = 0.
        alpha1(v_rel) = alpha1_0 / (1 + kappa_v * max(0, v_rel) / v_max)
        alpha2(v_rel) = alpha2_0 / (1 + 0.8 * kappa_v * max(0, v_rel) / v_max)
        """
        if not self.use_vcaps:
            return self.alpha1, self.alpha2
        dist = float(np.linalg.norm(dp))
        if dist < 1e-4:
            return self.alpha1, self.alpha2
        v_rel = max(0.0, -float(np.dot(dp, dv)) / dist)
        ratio = min(1.5, v_rel / max(1e-3, self.v_max))
        a1 = self.alpha1 / (1.0 + self.kappa_v * ratio)
        a2 = self.alpha2 / (1.0 + 0.8 * self.kappa_v * ratio)
        return a1, a2

    def compute_dynamic_wake_metric(self, v_neighbor):
        """
        Computes the smooth velocity-deflected dynamic downwash metric tensor E_j(v_j).
        E_j = I + (1/kappa_z^2 - 1) * (n_wake * n_wake^T)
        """
        v_horiz = np.array([v_neighbor[0], v_neighbor[1], 0.0], dtype=float)
        speed_horiz = float(np.linalg.norm(v_horiz))

        if speed_horiz < 1e-6:
            return np.diag([1.0, 1.0, 1.0 / (self.kappa_z**2)])

        theta_wake = min(np.arctan2(speed_horiz, self.v_induced), np.pi / 4.0)
        unit_horiz = v_horiz / speed_horiz
        n_wake = -np.cos(theta_wake) * np.array([0.0, 0.0, 1.0]) - np.sin(theta_wake) * unit_horiz
        n_wake = n_wake / np.linalg.norm(n_wake)

        alpha_e = (1.0 / (self.kappa_z**2)) - 1.0
        return np.eye(3) + alpha_e * np.outer(n_wake, n_wake)

    def evaluate_h(self, p_i, p_j, v_j=None):
        """Calculates the ellipsoidal barrier value h_ij(p_i, p_j)."""
        dp = p_i - p_j
        if v_j is not None:
            E_mat = self.compute_dynamic_wake_metric(v_j)
        else:
            E_mat = np.diag([1.0, 1.0, 1.0 / (self.kappa_z**2)])
        return float(dp.T @ E_mat @ dp) - (self.r_safe**2)

    def reconstruct_stale_state(self, p_delayed, v_delayed, aoi_ticks):
        """Extrapolates neighbor state over Age-of-Information."""
        tau_seconds = aoi_ticks * self.dt
        p_hat = p_delayed + tau_seconds * v_delayed
        v_hat = v_delayed.copy()
        return p_hat, v_hat

    def compute_constraint(self, p_i, v_i, p_j_stale, v_j_stale, neighbor_id):
        """
        Computes continuous-time unit-consistent HOCBF affine inequality:
        a_ij^T u_i + b_ij >= eta_ij * ||a_ij|| * (q_hat - delta_i)
        All terms have exact units m^2 / s^2.
        """
        dp = p_i - p_j_stale
        dv = v_i - v_j_stale
        E_mat = self.compute_dynamic_wake_metric(v_j_stale)
        self.last_E_mat[neighbor_id] = E_mat

        h_curr = float(dp.T @ E_mat @ dp) - (self.r_safe**2)
        h_dot = 2.0 * float(dp.T @ E_mat @ dv)

        a1, a2 = self.compute_adaptive_poles(dp, dv)
        self.last_alpha1[neighbor_id] = a1

        psi1_curr = h_dot + a1 * h_curr

        a_ij = 2.0 * (E_mat @ dp)
        self.last_grad_norm[neighbor_id] = max(0.5, float(np.linalg.norm(a_ij)))

        # ddot(h)_homog + (a1 + a2) * dot(h) + a1 * a2 * h
        b_ij = (
            2.0 * float(dv.T @ E_mat @ dv)
            + (a1 + a2) * h_dot
            + a1 * a2 * h_curr
        )
        return a_ij, b_ij, psi1_curr, h_curr

    def compute_nominal_predicted_psi1(self, p_i, v_i, u_i_safe, p_j_stale, v_j_stale, neighbor_id=None, a_j_est=None):
        """Predicts one-step-ahead analytical psi1 under the realized QP setpoint u_safe."""
        a_j = a_j_est if a_j_est is not None else np.zeros(3)
        p_i_next = p_i + self.dt * v_i + 0.5 * (self.dt**2) * u_i_safe
        v_i_next = v_i + self.dt * u_i_safe
        p_j_next = p_j_stale + self.dt * v_j_stale + 0.5 * (self.dt**2) * a_j
        v_j_next = v_j_stale + self.dt * a_j

        dp_next = p_i_next - p_j_next
        dv_next = v_i_next - v_j_next
        E_mat = self.last_E_mat.get(neighbor_id, self.compute_dynamic_wake_metric(v_j_stale))
        h_next = float(dp_next.T @ E_mat @ dp_next) - (self.r_safe**2)
        h_dot_next = 2.0 * float(dp_next.T @ E_mat @ dv_next)
        a1 = self.last_alpha1.get(neighbor_id, self.alpha1) if neighbor_id is not None else self.alpha1
        return h_dot_next + a1 * h_next

    def compute_realized_residual(self, psi1_predicted, p_i_real, v_i_real, p_j_real, v_j_real, neighbor_id):
        """
        Computes distance-invariant acceleration-equivalent nonconformity score (m/s^2):
        r_{ij,k} = max(0, psi1_pred - psi1_real) / (dt * ||a_ij||)
        Evaluated in the step-k wake metric frame E_j so rotational frame drift at far distances
        never inflates residual estimates.
        """
        dp_real = p_i_real - p_j_real
        dv_real = v_i_real - v_j_real
        E_frame = self.last_E_mat.get(neighbor_id, self.compute_dynamic_wake_metric(v_j_real))
        h_real = float(dp_real.T @ E_frame @ dp_real) - (self.r_safe**2)
        h_dot_real = 2.0 * float(dp_real.T @ E_frame @ dv_real)
        a1 = self.last_alpha1.get(neighbor_id, self.alpha1)
        psi1_real = h_dot_real + a1 * h_real

        grad_norm = self.last_grad_norm.get(neighbor_id, max(0.5, 2.0 * float(np.linalg.norm(dp_real))))
        denom = max(1e-3, self.dt * grad_norm)
        raw_residual = max(0.0, (psi1_predicted - psi1_real)) / denom
        raw_residual = min(raw_residual, 12.0)
        return raw_residual, psi1_real

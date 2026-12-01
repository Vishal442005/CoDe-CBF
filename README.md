# CoDe-CBF: Conformalized Delay-Aware Control Barrier Functions for Decentralized Multi-UAV Swarms

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![ROS 2](https://img.shields.io/badge/ROS_2-Humble_LTS-green.svg)](https://docs.ros.org/en/humble/)
[![OSQP](https://img.shields.io/badge/Solver-OSQP_50Hz-orange.svg)](https://osqp.org/)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-2%2C060_Runs-brightgreen.svg)]()

> **CoDe-CBF:** Conformalized Delay-Aware Control Barrier Functions for Decentralized Multi-UAV Swarms under Non-Stationary Disturbances.  
> **Author:** Vishal Chandel (Department of Electronics and Communication Engineering, Jawaharlal Nehru Government Engineering College Sundernagar, Mandi, Himachal Pradesh, 175018, India; `chandelvishal445@gmail.com`)  
> **Status:** Preprint / Submitted to IEEE Robotics and Automation Letters (RA-L)

---

## Overview & Core Innovation

Decentralized multi-UAV swarms operating in confined corridors encounter coupled physical and cyber-physical failure modes:
1. **Non-Stationary Aerodynamic Disturbances:** Non-Gaussian turbulent wind shear ($3\times$ gusts) and inter-rotor downwash wake deficit fields ($-4.24\text{ m/s}^2$ downward acceleration shock).
2. **Cyber-Physical Network Staleness:** Peer-to-peer ROS 2 DDS links suffer stochastic Age-of-Information (AoI) latency and mid-flight RF jamming bursts ($220\text{--}260\text{ ms}$).
3. **Asymmetric Actuator Degradation:** Unmodeled rotor/thrust loss ($22\%$) and 6-DoF rigid-body attitude lag.

**CoDe-CBF** couples wake-deflected High-Order CBFs with AoI-coupled Adaptive Conformal Inference (ACI), V-CAPS braking-horizon scaling, A-DABS asymmetric barrier sharing, and $L_1$+$L_2$ slack-regularized convex QPs.

```
                   Decentralized Drone Swarm (50 Hz Control Loop)
                                         │
        ┌────────────────────────────────┴────────────────────────────────┐
        ▼                                                                 ▼
[Physical Plant & 6-DoF SE(3)]                                 [ROS 2 DDS Link]
• Real NREL/AIJ sonic wind + shear                             • Real ROS 2 DDS latency trace
• Tilted slipstream wake tensor E_j(v_j)                       • Stochastic AoI τ_ij(t) (up to 260 ms)
        │                                                                 │
        └────────────────────────────────┬────────────────────────────────┘
                                         ▼
            Distance-Invariant Nonconformity Score (m/s^2)
              r_t = max(0, ψ1_pred - ψ1_real) / (Δt · ||a_ij||)
              s_t = r_t / (1 + λ_aoi · τ_ij · Δt)
                                         │
                                         ▼
              Adaptive Conformal Inference (ACI) & Attribution
               q̂_t = q_phys + q_net = (1 + λ_aoi · τ_ij · Δt) q̃_t
               α_(t+1) = Proj[α_t + γ(α_target - err_t)]
                                         │
                                         ▼
            Exact L1+L2 Regularized Convex QP (Cached OSQP < 0.20 ms)
             min ½ ||u_i - (u_nom + u_rot)||^2 + λ_1·δ_i + ρ_slack·δ_i^2
             s.t. a_ij^T u_i + η_ij ||a_ij|| δ_i ≥ η_ij ||a_ij|| q̂_t - b_ij
```

---

## Theoretical Guarantees

* **Lemma 1 (Parameter Invariance):** Euclidean projection confines $\alpha_t \in [\alpha_{\min}, \alpha_{\max}]$ for all $t \ge 0$.
* **Theorem 1 (Distribution-Free Regret & Asymptotic Coverage):** Over any non-stationary sequence of wind gusts, faults, and packet drops on horizon $T$:
  $$|\mathcal{R}_T| \le \frac{\alpha_{\max} - \alpha_{\min}}{\gamma} + V_{\mathrm{shift}}(T), \qquad \frac{1}{T}\sum_{t=1}^T \mathrm{err}_t^{(i,j)} \to \alpha_{\mathrm{target}}$$
* **Theorem 2 (KKT Zero-Slack Forward Invariance & Comparison-Lemma Overshoot Bound):** The $L_1$+$L_2$ QP guarantees unconditional feasibility, exact zero slack ($\delta_i^* = 0$) whenever $\max_{j \in \mathcal{A}_i} r_{ij} \le u_{\max}\sigma_{\min}(\mathcal{A}_i)$ and $\sum_j \mu_j \eta_{ij}\|a_{ij}\|_2 \le \lambda_1$, and under saturation yields explicit Euclidean separation lower bound:
  $$d_{\min} \ge \sqrt{\max\left(0,\; r_{\mathrm{safe}}^2 - \frac{\bar{\epsilon}_s}{\alpha_1 \alpha_2}\right)}$$

---

## Empirical Benchmark Results (2,060 Executed Simulations)

### 1. Tier-A Nominal Suite (1,000 Runs = 5 Scenarios × 40 Seeds × 5 Controllers, 13 s Horizon)

| Controller Framework | Mean $d_{\min}$ (m) | Worst $d$ (m) | ESV (%) | Enc. ESV (%) | Breach Runs (%) | Comp. (%) | Mean Time (s) | Control Effort | Solve (ms) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **CoDe-CBF (Proposed)** | $0.98 \pm 0.21$ | $0.789$ | **0.001%** | **0.009%** | **1.0%** | $97.8\%$ | $6.10$ | **13.74** | $0.190$ |
| Offline Conformal (Lindemann 2023) | $0.88 \pm 0.12$ | $0.781$ | $0.034\%$ | $0.124\%$ | $9.0\%$ | $98.1\%$ | $6.24$ | $14.76$ | $0.109$ |
| Offline Conformal (WC) | $0.96 \pm 0.08$ | $0.887$ | $0.000\%$ | $0.000\%$ | $0.0\%$ | $97.4\%$ | $6.47$ | $14.34$ | $0.113$ |
| Robust CBF (RaCBF, Su 2022) | $1.06 \pm 0.12$ | $0.901$ | $0.000\%$ | $0.000\%$ | $0.0\%$ | $98.4\%$ | **5.87** | $16.03$ | **0.109** |
| Nominal HOCBF (Xiao 2022) | $0.86 \pm 0.13$ | $0.760$ | $0.540\%$ | $1.866\%$ | $48.5\%$ | $98.5\%$ | $6.16$ | $14.89$ | $0.115$ |

### 2. Tier-B Non-Stationary OOD Stress Suite (900 Runs) & 13-State 6-DoF SE(3) Cascade (160 Runs)

| Stress Regime | Method | Breach Runs (%) | Enc. ESV (%) | Worst $d_{\min}$ (m) | Mean Time (s) | Control Effort / Max Tilt |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **3× Wind Shear Surge** (OOD) | **CoDe-CBF** | **0.0%** | **0.00%** | **0.811** | $8.37$ | **25.14** |
| | Offline Conformal | $42.2\%$ | $1.01\%$ | $0.754$ | $6.61$ | $28.26$ |
| **260 ms RF Jamming AoI** (OOD) | **CoDe-CBF** | **0.0%** | **0.00%** | **0.853** | $7.52$ | **14.45** |
| | Offline Conformal | $40.0\%$ | $1.89\%$ | $0.229$ | $6.67$ | $15.75$ |
| **Asymmetric 22% Thrust Loss** (OOD) | **CoDe-CBF** | **2.2%** | **0.01%** | **0.800** | $7.82$ | **22.69** |
| | Offline Conformal | $20.0\%$ | $0.44\%$ | $0.778$ | $6.40$ | $26.40$ |
| **Combined OOD** (Wind + Jam + Thrust) | **CoDe-CBF** | **20.0%** | **0.37%** | $0.170$ | $10.19$ | **36.08** |
| | Offline Conformal | $66.7\%$ | $4.98\%$ | $0.173$ | $8.32$ | $37.44$ |
| | RaCBF | $75.6\%$ | $7.92\%$ | $0.088$ | $10.48$ | $37.84$ |
| **6-DoF SE(3) Cascade (Nominal / Jam)** | **CoDe-CBF** | **0.0% / 5.0%** | **0.00% / 0.02%** | $0.815 / 0.735$ | $5.60 / 6.44$ | $45.9^\circ / 52.2^\circ$ |
| | Offline Conformal | $25.0\% / 70.0\%$ | $0.10\% / 2.00\%$ | $0.745 / 0.041$ | $5.21 / 6.74$ | $74.9^\circ / 55.1^\circ$ |

---

## Quickstart & Reproduction

```bash
# 1. Unit & Theorem 1-2 KKT / 6-DoF verification
python3 tests/test_phase1_data_pipeline.py
python3 tests/test_phase2_cbf_engine.py

# 2. Tier-A (1,000 runs), Tier-B OOD Stress (900 runs), and 6-DoF SE(3) (160 runs)
python3 benchmarks/run_tier_a_benchmarks.py
python3 benchmarks/run_tier_b_ood_benchmarks.py
python3 benchmarks/run_6dof_benchmarks.py

# 3. Live ROS 2 Humble 50 Hz closed-loop verification
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
python3 tests/test_phase4_ros2_flight_stack.py
```

---

## Repository Directory Layout

```
CoDe-CBF/
├── benchmarks/              # Tier-A (1000), Tier-B OOD (900), and 6-DoF SE(3) (160) suites
├── data/
│   ├── raw_wind/            # Real sonic anemometer & AIJ wind tunnel series
│   ├── raw_network/         # Real ROS 2 DDS latency & AoI traces
│   └── processed/           # Executed CSV benchmark summaries & raw logs
├── figures/                 # Publication figures (PNG, 300 DPI)
├── manuscript/              # IEEE RA-L 6-page LaTeX source & compiled PDF
├── ros2_ws/                 # ROS 2 Humble colcon package (code_cbf_ros2)
├── src/
│   ├── code_cbf/            # CoDe-CBF QP, V-CAPS, A-DABS, ACI, and Baselines
│   └── simulation/          # Data loaders, SwarmSimulator, and 13-state 6-DoF SE(3) model
└── tests/                   # Unit, KKT, 6-DoF, and ROS 2 closed-loop verification
```

---

## Citation & License

Licensed under the MIT License. If you use CoDe-CBF in your research, please cite the preprint:

```bibtex
@misc{chandel2026code_cbf,
  title={CoDe-CBF: Conformalized Delay-Aware Control Barrier Functions for Decentralized Multi-UAV Swarms under Non-Stationary Disturbances},
  author={Chandel, Vishal},
  year={2026},
  howpublished={GitHub preprint / submitted to IEEE Robotics and Automation Letters (RA-L)},
  url={https://github.com/Vishal442005/CoDe-CBF}
}
```

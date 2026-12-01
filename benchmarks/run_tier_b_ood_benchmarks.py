"""
Tier-B Non-Stationary Out-of-Distribution (OOD) Stress Benchmarking Suite.
Evaluates:
1. wind_shift_3x: Abrupt 3.0x canyon wind-shear regime shift mid-flight.
2. rf_jamming_aoi: Mid-corridor RF jamming inflating DDS AoI to 220-280 ms bursts.
3. thrust_loss_20pct: Asymmetric 22% thrust/mass loss & inertial drag deficit mid-flight.
4. combined_ood: Simultaneous wind shear, RF jamming, and actuator degradation.
"""

import sys
sys.path.append("/home/jarvis/Drones_CoDe_CBF")

import time
import numpy as np
import pandas as pd
from src.simulation.data_loader import RealAerodynamicDataLoader
from src.simulation.scenarios import ScenarioGenerator
from src.simulation.swarm_simulator import MultiUAVSwarmSimulator
from src.code_cbf.baselines import calibrate_offline_conformal_quantile


def run_ood_benchmarks():
    print("=" * 72)
    print("   STARTING TIER-B NON-STATIONARY OOD STRESS BENCHMARK SUITE          ")
    print("=" * 72)

    loader = RealAerodynamicDataLoader()
    q_id = calibrate_offline_conformal_quantile(loader, alpha_target=0.05, r_safe=0.8, dt=0.02)
    q_wc = min(4.8, max(3.6, calibrate_offline_conformal_quantile(loader, alpha_target=0.001, r_safe=0.8, dt=0.02) * 3.5))
    print(f"Split-Conformal Static Quantiles: nominal(95%)={q_id:.3f} m/s^2, conservative-WC={q_wc:.3f} m/s^2")

    ood_modes = ["wind_shift_3x", "rf_jamming_aoi", "thrust_loss_20pct", "combined_ood"]
    controllers = ["code_cbf", "nominal_hocbf", "racbf", "offline_conformal", "offline_conformal_wc"]
    scenarios = [1, 2, 4]
    n_seeds = 15  # 4 OOD x 5 controllers x 3 scenarios x 15 seeds = 900 OOD Stress Runs

    results = []
    t0 = time.time()
    run_idx = 0
    total_runs = len(ood_modes) * len(controllers) * len(scenarios) * n_seeds

    for ood in ood_modes:
        for ctl in controllers:
            q_off = q_id if ctl == "offline_conformal" else (q_wc if ctl == "offline_conformal_wc" else None)
            for sc_id in scenarios:
                for seed in range(n_seeds):
                    run_idx += 1
                    cfg = ScenarioGenerator.get_scenario(sc_id, seed=seed)
                    wind_offset = (seed * 53 + sc_id * 131) % (len(loader.wind_3d) - 700)
                    sim = MultiUAVSwarmSimulator(
                        agents_config=cfg,
                        controller_type=ctl,
                        r_safe=0.8,
                        kappa_z=2.0,
                        dt=0.02,
                        data_loader=loader,
                        q_offline=q_off
                    )
                    res = sim.run_simulation(max_steps=650, wind_offset=wind_offset, ood_mode=ood, shift_step=35)
                    results.append({
                        "run_id": run_idx,
                        "ood_mode": ood,
                        "controller": ctl,
                        "scenario_id": sc_id,
                        "seed": seed,
                        "min_distance_m": res["min_distance_m"],
                        "safety_violation_rate": res["safety_violation_rate"],
                        "encounter_esv_rate": res["encounter_esv_rate"],
                        "collision_occurred": res["collision_occurred"],
                        "completion_pct": res["completion_pct"],
                        "all_completed": res["all_completed"],
                        "mean_completion_time_s": res["mean_completion_time_s"],
                        "flight_time_s": res["flight_time_s"],
                        "control_effort": res["control_effort"],
                        "solve_time_ms": res["mean_solve_time_ms"]
                    })
        print(f"  Completed OOD Regime [{ood}] ({run_idx}/{total_runs} runs, elapsed={time.time()-t0:.1f}s)")

    df = pd.DataFrame(results)
    out_csv = "/home/jarvis/Drones_CoDe_CBF/data/processed/tier_b_ood_stress_results.csv"
    df.to_csv(out_csv, index=False)

    summary = df.groupby(["ood_mode", "controller"]).agg(
        esv_pct=("safety_violation_rate", lambda x: np.mean(x) * 100.0),
        enc_esv_pct=("encounter_esv_rate", lambda x: np.mean(x) * 100.0),
        collision_pct=("collision_occurred", lambda x: np.mean(x) * 100.0),
        min_dist_mean=("min_distance_m", "mean"),
        min_dist_worst=("min_distance_m", "min"),
        completion_pct=("completion_pct", "mean"),
        completion_time_s=("mean_completion_time_s", "mean"),
        control_effort=("control_effort", "mean"),
        solve_ms=("solve_time_ms", "mean"),
    ).reset_index()
    sum_csv = "/home/jarvis/Drones_CoDe_CBF/data/processed/tier_b_ood_summary.csv"
    summary.to_csv(sum_csv, index=False)

    print("\n" + "=" * 72)
    print("               TIER-B OOD STRESS STATISTICAL SUMMARY                    ")
    print("=" * 72)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_ood_benchmarks()

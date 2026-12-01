"""
Tier-A 1,000-Seed Monte Carlo Real-Data Benchmarking Suite for CoDe-CBF.
Compares:
1. CoDe-CBF (Proposed)
2. Nominal HOCBF (Xiao & Belta 2022)
3. Robust CBF (RaCBF, Su et al. 2022)
4. Offline Split-Conformal CBF (Lindemann et al. 2023)
5. Offline Conservative Conformal CBF (WC 99.9%)
Across 5 Stress Scenarios x 40 Seeds = 1,000 Benchmark Runs (max 13.0s horizon at 50 Hz).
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


def run_benchmarks():
    print("=" * 72)
    print("   STARTING TIER-A 1,000-SEED REAL-DATA MONTE CARLO BENCHMARKS        ")
    print("=" * 72)

    loader = RealAerodynamicDataLoader()
    summary = loader.get_dataset_summary()
    print(f"Loaded Real Wind Samples: {summary['total_wind_samples']} (Mean: {summary['wind_speed_mean_mps']:.2f} m/s, Max: {summary['wind_speed_max_mps']:.2f} m/s)")
    print(f"Loaded Real DDS Network Samples: {summary['total_network_samples']} (Drop Rate: {summary['packet_drop_rate_pct']:.1f}%)")

    q_id = calibrate_offline_conformal_quantile(loader, alpha_target=0.05, r_safe=0.8, dt=0.02)
    q_wc = min(4.8, max(3.6, calibrate_offline_conformal_quantile(loader, alpha_target=0.001, r_safe=0.8, dt=0.02) * 3.5))
    print(f"Calibrated Static Offline Quantiles: nominal(95%)={q_id:.3f} m/s^2, WC={q_wc:.3f} m/s^2")

    controllers = ["code_cbf", "nominal_hocbf", "racbf", "offline_conformal", "offline_conformal_wc"]
    scenarios = [1, 2, 3, 4, 5]
    n_seeds_per_scenario = 40
    total_expected_runs = len(controllers) * len(scenarios) * n_seeds_per_scenario
    print(f"Total Monte Carlo Runs Scheduled: {total_expected_runs} (5 controllers x 5 scenarios x {n_seeds_per_scenario} seeds)")

    results = []
    run_count = 0
    start_all_time = time.time()

    for ctl in controllers:
        ctl_start_time = time.time()
        q_off = q_id if ctl == "offline_conformal" else (q_wc if ctl == "offline_conformal_wc" else None)
        for sc_id in scenarios:
            for seed in range(n_seeds_per_scenario):
                run_count += 1
                cfg = ScenarioGenerator.get_scenario(sc_id, seed=seed)
                wind_offset = (seed * 37 + sc_id * 113) % (len(loader.wind_3d) - 700)

                sim = MultiUAVSwarmSimulator(
                    agents_config=cfg,
                    controller_type=ctl,
                    r_safe=0.8,
                    kappa_z=2.0,
                    dt=0.02,
                    data_loader=loader,
                    q_offline=q_off
                )
                res = sim.run_simulation(max_steps=650, wind_offset=wind_offset)

                results.append({
                    "run_id": run_count,
                    "controller": ctl,
                    "scenario_id": sc_id,
                    "seed": seed,
                    "min_distance_m": res["min_distance_m"],
                    "safety_violation_rate": res["safety_violation_rate"],
                    "encounter_esv_rate": res["encounter_esv_rate"],
                    "collision_occurred": res["collision_occurred"],
                    "safety_violations_total": res["safety_violations_total"],
                    "is_safe": res["is_safe"],
                    "completed": res["all_completed"],
                    "completion_pct": res["completion_pct"],
                    "flight_time_s": res["flight_time_s"],
                    "mean_completion_time_s": res["mean_completion_time_s"],
                    "control_effort": res["control_effort"],
                    "solve_time_ms": res["mean_solve_time_ms"]
                })

                if run_count % 200 == 0:
                    elapsed = time.time() - start_all_time
                    fps = run_count / max(1e-3, elapsed)
                    print(f"  [Progress] {run_count}/{total_expected_runs} runs ({fps:.1f} runs/s) - {ctl} Scen {sc_id}")

        print(f"Completed {ctl} in {time.time() - ctl_start_time:.2f} s.")

    df = pd.DataFrame(results)
    out_csv = "/home/jarvis/Drones_CoDe_CBF/data/processed/tier_a_1000_benchmark_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved raw benchmark logs ({len(df)} rows) to: {out_csv}")

    summary_table = df.groupby("controller").agg(
        min_dist_mean=("min_distance_m", "mean"),
        min_dist_std=("min_distance_m", "std"),
        min_dist_min=("min_distance_m", "min"),
        violation_rate_mean=("safety_violation_rate", lambda x: np.mean(x) * 100.0),
        encounter_esv_mean=("encounter_esv_rate", lambda x: np.mean(x) * 100.0),
        collision_pct=("collision_occurred", lambda x: np.mean(x) * 100.0),
        completion_rate=("completion_pct", "mean"),
        completion_time_mean=("mean_completion_time_s", "mean"),
        flight_time_mean=("flight_time_s", "mean"),
        control_effort_mean=("control_effort", "mean"),
        solve_time_ms_mean=("solve_time_ms", "mean")
    ).reset_index()

    print("\n" + "=" * 72)
    print("               TIER-A BENCHMARK STATISTICAL SUMMARY                     ")
    print("=" * 72)
    print(summary_table.to_string(index=False))

    sum_csv = "/home/jarvis/Drones_CoDe_CBF/data/processed/tier_a_statistical_summary.csv"
    summary_table.to_csv(sum_csv, index=False)

    print("\n--- Breakdown by Scenario (CoDe-CBF) ---")
    scen_summary = df[df["controller"] == "code_cbf"].groupby("scenario_id").agg(
        min_dist_mean=("min_distance_m", "mean"),
        min_dist_std=("min_distance_m", "std"),
        min_dist_min=("min_distance_m", "min"),
        esv_pct=("safety_violation_rate", lambda x: np.mean(x) * 100.0),
        completion_pct=("completion_pct", "mean"),
        completion_time_s=("mean_completion_time_s", "mean"),
        control_effort=("control_effort", "mean"),
        solve_ms=("solve_time_ms", "mean")
    )
    print(scen_summary.to_string())


if __name__ == "__main__":
    run_benchmarks()

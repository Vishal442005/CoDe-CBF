"""
6-DoF Nonlinear SE(3) Rigid-Body Multi-Quadrotor Validation Benchmark.
Evaluates closed-loop CoDe-CBF (50 Hz) driving 250 Hz geometric SO(3) attitude control,
per-rotor thrust mixing, ESC lag, real wind, downwash, and non-stationary OOD shifts.
"""

import sys
sys.path.append("/home/jarvis/Drones_CoDe_CBF")

import time
import numpy as np
import pandas as pd
from src.simulation.data_loader import RealAerodynamicDataLoader
from src.simulation.scenarios import ScenarioGenerator
from src.simulation.quadrotor_6dof import Swarm6DoFSimulator


def run_6dof_benchmarks():
    print("=" * 72)
    print("   STARTING 13-STATE 6-DoF SE(3) CLOSED-LOOP VALIDATION SUITE         ")
    print("=" * 72)

    loader = RealAerodynamicDataLoader()
    regimes = [None, "wind_shift_3x", "rf_jamming_aoi", "thrust_loss_20pct"]
    controllers = ["code_cbf", "offline_conformal"]
    scenarios = [1, 2, 3, 4]
    n_seeds = 5

    rows = []
    t0 = time.time()
    for ood in regimes:
        regime_name = "nominal_id" if ood is None else ood
        for ctl in controllers:
            for sc_id in scenarios:
                for seed in range(n_seeds):
                    w_off = (seed * 73 + sc_id * 113) % (len(loader.wind_3d) - 700)
                    sim = Swarm6DoFSimulator(ScenarioGenerator.get_scenario(sc_id, seed=seed), ctl, data_loader=loader)
                    res = sim.run(max_steps=650, wind_offset=w_off, ood_mode=ood, shift_step=35)
                    rows.append({
                        "regime": regime_name,
                        "controller": ctl,
                        "scenario_id": sc_id,
                        "seed": seed,
                        "esv_pct": res["esv_pct"],
                        "min_distance_m": res["min_distance_m"],
                        "collision_occurred": res["min_distance_m"] < 0.8,
                        "completion_pct": res["completion_pct"],
                        "mean_completion_time_s": res["mean_completion_time_s"],
                        "max_tilt_deg": res["max_tilt_deg"],
                        "solve_time_ms": res["mean_solve_ms"],
                    })
        print(f"  Completed 6-DoF regime [{regime_name}] (elapsed={time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    out_csv = "/home/jarvis/Drones_CoDe_CBF/data/processed/quadrotor_6dof_validation_results.csv"
    df.to_csv(out_csv, index=False)

    summary = df.groupby(["regime", "controller"]).agg(
        esv_pct=("esv_pct", "mean"),
        collision_pct=("collision_occurred", lambda x: np.mean(x) * 100.0),
        min_dist_mean=("min_distance_m", "mean"),
        min_dist_worst=("min_distance_m", "min"),
        completion_pct=("completion_pct", "mean"),
        completion_time_s=("mean_completion_time_s", "mean"),
        max_tilt_deg=("max_tilt_deg", "max"),
        solve_ms=("solve_time_ms", "mean"),
    ).reset_index()
    summary.to_csv("/home/jarvis/Drones_CoDe_CBF/data/processed/quadrotor_6dof_summary.csv", index=False)
    print("\n=== 6-DoF SE(3) VALIDATION SUMMARY ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_6dof_benchmarks()

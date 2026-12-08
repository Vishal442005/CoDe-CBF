#!/usr/bin/env python3
"""
240-Run Calibrated PX4 v1.15.4 + Gazebo Harmonic Multi-Seed Benchmark.
3 Scenarios (S1_nominal, S2_jamming, S3_compound) x 4 Controllers
(code_cbf, offline_conformal, racbf, nominal_hocbf) x 20 Seeds (0..19).
Runs in clean 5-seed Gazebo chunks to prevent EKF2/wind reset drift.
Computes two-sided paired Wilcoxon p-values on min_d_m, paired exact McNemar
p-values on Safe-Goal, Safe Breach (<0.50 m), Wake Zone (<0.80 m),
Min Dist Med [IQR], Safe-Goal (%), Time (s), Effort, and Solve (ms).
"""

import json
import os
import subprocess
import time
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

REPO = "/media/jarvis/01DB55B559EC9500/Drones"
PX4_DIR = os.path.join(REPO, "PX4-Autopilot")
AGENT_BIN = os.path.join(REPO, "Micro-XRCE-DDS-Agent/build/MicroXRCEAgent")
BRIDGE_PY = os.path.join(REPO, "px4_ws/src/px4_code_cbf_bridge.py")
OUT_DIR = os.path.join(REPO, "data/px4_sitl_240")
os.makedirs(OUT_DIR, exist_ok=True)

SCENARIOS = ["S1_nominal", "S2_jamming", "S3_compound"]
CONTROLLERS = ["code_cbf", "offline_conformal", "racbf", "nominal_hocbf"]
SEEDS = list(range(20))
SEED_CHUNKS = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19]]


def run_chunk(scenario, controller, seeds):
    world_name = "default" if scenario == "S1_nominal" else "windy"
    duration = 20.0 if scenario == "S3_compound" else 15.0
    env = os.environ.copy()
    env["GZ_SIM_RESOURCE_PATH"] = f"{PX4_DIR}/Tools/simulation/gz/models:{PX4_DIR}/Tools/simulation/gz/worlds"
    env["PX4_GZ_WORLDS"] = f"{PX4_DIR}/Tools/simulation/gz/worlds"
    env["GZ_SIM_SERVER_CONFIG_PATH"] = f"{PX4_DIR}/Tools/simulation/gz/server.config"
    env["PX4_SIM_SPEED_FACTOR"] = "3"
    env["PX4_GZ_STANDALONE"] = "1"
    env["PX4_GZ_WORLD"] = world_name
    env["PX4_SIM_MODEL"] = "gz_x500"

    procs = []
    try:
        procs.append(subprocess.Popen([AGENT_BIN, "udp4", "-p", "8888"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env))
        procs.append(subprocess.Popen(
            ["gz", "sim", "-r", "-s", f"{PX4_DIR}/Tools/simulation/gz/worlds/{world_name}.sdf"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env
        ))
        for _ in range(30):
            out = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, env=env)
            if f"/world/{world_name}/clock" in out.stdout:
                break
            time.sleep(1.0)

        env1 = env.copy()
        env1["PX4_GZ_MODEL_POSE"] = "0,0,0,0,0,0"
        procs.append(subprocess.Popen(
            [f"{PX4_DIR}/build/px4_sitl_default/bin/px4", "-i", "1", "-d", f"{PX4_DIR}/build/px4_sitl_default/etc"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env1
        ))
        time.sleep(2.0)

        env2 = env.copy()
        env2["PX4_GZ_MODEL_POSE"] = "5,0,0,0,0,3.14159"
        procs.append(subprocess.Popen(
            [f"{PX4_DIR}/build/px4_sitl_default/bin/px4", "-i", "2", "-d", f"{PX4_DIR}/build/px4_sitl_default/etc"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env2
        ))
        time.sleep(3.5)

        seeds_str = ",".join(str(s) for s in seeds)
        cmd = (
            f"source /opt/ros/humble/setup.bash && "
            f"source {REPO}/px4_ws/install/setup.bash && "
            f"python3 {BRIDGE_PY} --num-drones 2 --controller {controller} "
            f"--scenario {scenario} --seeds '{seeds_str}' --out-dir {OUT_DIR} --duration {duration}"
        )
        try:
            subprocess.run(["bash", "-c", cmd], timeout=180, check=False)
        except subprocess.TimeoutExpired:
            print(f"   -> Chunk {scenario}/{controller} {seeds} timed out", flush=True)
    finally:
        for p in reversed(procs):
            try:
                p.terminate()
            except Exception:
                pass
        time.sleep(1.0)
        for p in reversed(procs):
            try:
                p.kill()
            except Exception:
                pass
        subprocess.run(["pkill", "-9", "-x", "px4"], check=False)
        subprocess.run(["pkill", "-9", "-x", "MicroXRCEAgent"], check=False)
        subprocess.run(["pkill", "-9", "-f", "gz sim -r"], check=False)
        time.sleep(0.8)


def exact_mcnemar_p(b_vec_code, b_vec_base):
    """Exact two-sided McNemar p-value on paired binary outcomes."""
    c_only = int(np.sum((b_vec_code == 1) & (b_vec_base == 0)))
    b_only = int(np.sum((b_vec_code == 0) & (b_vec_base == 1)))
    n_disc = c_only + b_only
    if n_disc == 0:
        return 1.0
    return float(binomtest(min(c_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue)


def aggregate_all():
    rows = []
    for sc in SCENARIOS:
        for ctrl in CONTROLLERS:
            for s in SEEDS:
                jp = os.path.join(OUT_DIR, f"{sc}__{ctrl}__seed{s}.json")
                if os.path.exists(jp):
                    with open(jp) as f:
                        rows.append(json.load(f))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "all_240_runs.csv"), index=False)
    print(f"\nCollected {len(df)} runs", flush=True)

    agg_rows = []
    for sc in SCENARIOS:
        sub_code = df[(df["scenario"] == sc) & (df["controller"] == "code_cbf")].sort_values("seed")
        for ctrl in CONTROLLERS:
            sub = df[(df["scenario"] == sc) & (df["controller"] == ctrl)].sort_values("seed")
            if ctrl == "code_cbf" or len(sub) != len(sub_code):
                p_wilc = np.nan
                p_mcn = np.nan
            else:
                try:
                    _, p_wilc = wilcoxon(sub_code["min_d_m"].values, sub["min_d_m"].values, alternative="two-sided")
                except Exception:
                    p_wilc = 1.0
                p_mcn = exact_mcnemar_p(
                    sub_code["safe_goal"].astype(int).values,
                    sub["safe_goal"].astype(int).values,
                )
            q25, q50, q75 = np.percentile(sub["min_d_m"], [25, 50, 75])
            row = {
                "scenario": sc,
                "controller": ctrl,
                "n_runs": len(sub),
                "safe_breach_pct": round(sub["safe_breach"].mean() * 100.0, 1),
                "wake_zone_pct": round(sub["wake_zone"].mean() * 100.0, 1),
                "min_d_mean": round(sub["min_d_m"].mean(), 3),
                "min_d_std": round(sub["min_d_m"].std(ddof=1), 3),
                "min_d_med": round(float(q50), 3),
                "min_d_iqr": round(float(q75 - q25), 3),
                "min_d_worst": round(sub["min_d_m"].min(), 3),
                "goal_pct": round(sub["goal_reached"].mean() * 100.0, 1),
                "safe_goal_pct": round(sub["safe_goal"].mean() * 100.0, 1),
                "time_mean": round(sub["mission_time_s"].mean(), 2),
                "time_std": round(sub["mission_time_s"].std(ddof=1), 2),
                "effort_mean": round(sub["control_effort"].mean(), 1),
                "effort_std": round(sub["control_effort"].std(ddof=1), 1),
                "solve_mean_ms": round(sub["mean_solve_ms"].mean(), 3),
                "max_qhat": round(sub["max_qhat"].max(), 3),
                "wilcoxon_p": round(float(p_wilc), 6) if not np.isnan(p_wilc) else np.nan,
                "mcnemar_p": round(float(p_mcn), 6) if not np.isnan(p_mcn) else np.nan,
            }
            agg_rows.append(row)
            print(row, flush=True)
    pd.DataFrame(agg_rows).to_csv(os.path.join(OUT_DIR, "aggregate_240_summary.csv"), index=False)


def main():
    t0 = time.monotonic()
    total_chunks = len(SCENARIOS) * len(CONTROLLERS) * len(SEED_CHUNKS)
    c_idx = 0
    for sc in SCENARIOS:
        for ctrl in CONTROLLERS:
            for chunk in SEED_CHUNKS:
                c_idx += 1
                print(f"\n=== [{c_idx}/{total_chunks}] {sc} | {ctrl} | seeds={chunk} ===", flush=True)
                run_chunk(sc, ctrl, chunk)
    aggregate_all()
    print(f"Completed all 240 runs in {(time.monotonic() - t0)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()

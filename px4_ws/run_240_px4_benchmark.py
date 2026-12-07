#!/usr/bin/env python3
"""
240-Run Exhaustive PX4 v1.15.4 + Gazebo Harmonic Multi-Seed Benchmark.
3 Scenarios (S1_nominal, S2_jamming, S3_compound) x 4 Controllers
(code_cbf, offline_conformal, racbf, nominal_hocbf) x 20 Seeds (0..19).
Computes paired Wilcoxon signed-rank p-values, mean +/- SD, median [IQR],
Hard Collision (<0.50 m), Envelope Breach (<0.80 m), Goal%, Time, Effort, Solve Time.
"""

import json
import os
import subprocess
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = "/media/jarvis/01DB55B559EC9500/Drones"
PX4_DIR = os.path.join(REPO, "PX4-Autopilot")
AGENT_BIN = os.path.join(REPO, "Micro-XRCE-DDS-Agent/build/MicroXRCEAgent")
BRIDGE_PY = os.path.join(REPO, "px4_ws/src/px4_code_cbf_bridge.py")
OUT_DIR = os.path.join(REPO, "data/px4_sitl_240")
os.makedirs(OUT_DIR, exist_ok=True)

SCENARIOS = ["S1_nominal", "S2_jamming", "S3_compound"]
CONTROLLERS = ["code_cbf", "offline_conformal", "racbf", "nominal_hocbf"]
SEEDS = list(range(20))


def run_batch(scenario, controller):
    world_name = "default" if scenario == "S1_nominal" else "windy"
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
        p_agent = subprocess.Popen([AGENT_BIN, "udp4", "-p", "8888"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        procs.append(p_agent)

        p_gz = subprocess.Popen(
            ["gz", "sim", "-r", "-s", f"{PX4_DIR}/Tools/simulation/gz/worlds/{world_name}.sdf"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env
        )
        procs.append(p_gz)

        for _ in range(30):
            out = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, env=env)
            if f"/world/{world_name}/clock" in out.stdout:
                break
            time.sleep(1.0)

        env1 = env.copy()
        env1["PX4_GZ_MODEL_POSE"] = "0,0,0,0,0,0"
        p1 = subprocess.Popen(
            [f"{PX4_DIR}/build/px4_sitl_default/bin/px4", "-i", "1", "-d", f"{PX4_DIR}/build/px4_sitl_default/etc"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env1
        )
        procs.append(p1)
        time.sleep(2.0)

        env2 = env.copy()
        env2["PX4_GZ_MODEL_POSE"] = "5,0,0,0,0,3.14159"
        p2 = subprocess.Popen(
            [f"{PX4_DIR}/build/px4_sitl_default/bin/px4", "-i", "2", "-d", f"{PX4_DIR}/build/px4_sitl_default/etc"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env2
        )
        procs.append(p2)
        time.sleep(3.5)

        seeds_str = ",".join(str(s) for s in SEEDS)
        cmd = (
            f"source /opt/ros/humble/setup.bash && "
            f"source {REPO}/px4_ws/install/setup.bash && "
            f"python3 {BRIDGE_PY} --num-drones 2 --controller {controller} "
            f"--scenario {scenario} --seeds '{seeds_str}' --out-dir {OUT_DIR} --duration 15.0"
        )
        try:
            subprocess.run(["bash", "-c", cmd], timeout=360, check=False)
        except subprocess.TimeoutExpired:
            print(f"   -> Batch {scenario}/{controller} timed out cleanly", flush=True)
    finally:
        for p in reversed(procs):
            try:
                p.terminate()
            except Exception:
                pass
        time.sleep(1.5)
        for p in reversed(procs):
            try:
                p.kill()
            except Exception:
                pass
        time.sleep(1.0)


def main():
    t0 = time.monotonic()
    total_batches = len(SCENARIOS) * len(CONTROLLERS)
    b_idx = 0
    for sc in SCENARIOS:
        for ctrl in CONTROLLERS:
            b_idx += 1
            if sc == "S1_nominal" and ctrl in ("code_cbf", "offline_conformal", "nominal_hocbf"):
                print(f"\n=== [{b_idx}/{total_batches}] Skipping completed {sc} | {ctrl} (20 seeds) ===", flush=True)
                continue
            print(f"\n=== [{b_idx}/{total_batches}] Batch {sc} | {ctrl} (20 seeds) ===", flush=True)
            run_batch(sc, ctrl)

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
    print(f"\nCollected {len(df)} runs in {time.monotonic() - t0:.1f}s")

    agg_rows = []
    for sc in SCENARIOS:
        sub_code = df[(df["scenario"] == sc) & (df["controller"] == "code_cbf")].sort_values("seed")
        for ctrl in CONTROLLERS:
            sub = df[(df["scenario"] == sc) & (df["controller"] == ctrl)].sort_values("seed")
            if ctrl == "code_cbf" or len(sub) != len(sub_code):
                p_val = np.nan
            else:
                try:
                    stat, p_val = wilcoxon(sub_code["min_d_m"].values, sub["min_d_m"].values, alternative="greater")
                except Exception:
                    p_val = 1.0
            q25, q50, q75 = np.percentile(sub["min_d_m"], [25, 50, 75])
            row = {
                "scenario": sc,
                "controller": ctrl,
                "n_runs": len(sub),
                "hard_coll_pct": round(sub["hard_collision"].mean() * 100.0, 1),
                "env_breach_pct": round(sub["env_breach"].mean() * 100.0, 1),
                "min_d_mean": round(sub["min_d_m"].mean(), 3),
                "min_d_std": round(sub["min_d_m"].std(ddof=1), 3),
                "min_d_med": round(float(q50), 3),
                "min_d_iqr": round(float(q75 - q25), 3),
                "min_d_worst": round(sub["min_d_m"].min(), 3),
                "goal_pct": round(sub["goal_reached"].mean() * 100.0, 1),
                "time_mean": round(sub["mission_time_s"].mean(), 2),
                "time_std": round(sub["mission_time_s"].std(ddof=1), 2),
                "effort_mean": round(sub["control_effort"].mean(), 1),
                "effort_std": round(sub["control_effort"].std(ddof=1), 1),
                "solve_mean_ms": round(sub["mean_solve_ms"].mean(), 3),
                "max_qhat": round(sub["max_qhat"].max(), 3),
                "wilcoxon_p": round(float(p_val), 6) if not np.isnan(p_val) else np.nan,
            }
            agg_rows.append(row)
            print(row)
    pd.DataFrame(agg_rows).to_csv(os.path.join(OUT_DIR, "aggregate_240_summary.csv"), index=False)


if __name__ == "__main__":
    main()

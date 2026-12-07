#!/usr/bin/env python3
"""
Exhaustive Multi-Scenario, Multi-Seed PX4 v1.15.4 + Gazebo Harmonic (windy.sdf) Benchmark.
Evaluates CoDe-CBF vs. Offline Split-Conformal across S1 (Nominal), S2 (260ms Jamming),
and S3 (Compound 260ms Jamming + Wind Gust + 20% Thrust Deficit) with N=5 seeds each.
"""

import json
import os
import signal
import subprocess
import time
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

REPO = "/media/jarvis/01DB55B559EC9500/Drones"
PX4_DIR = os.path.join(REPO, "PX4-Autopilot")
AGENT_BIN = os.path.join(REPO, "Micro-XRCE-DDS-Agent/build/MicroXRCEAgent")
BRIDGE_PY = os.path.join(REPO, "px4_ws/src/px4_code_cbf_bridge.py")
OUT_DIR = os.path.join(REPO, "data/px4_sitl_exhaustive")
os.makedirs(OUT_DIR, exist_ok=True)

SCENARIOS = ["S1_nominal", "S2_jamming", "S3_compound"]
CONTROLLERS = ["code_cbf", "offline_conformal"]
SEEDS = [0, 1, 2, 3, 4]


def run_single(scenario, controller, seed):
    tag = f"{scenario}__{controller}__seed{seed}"
    csv_path = os.path.join(OUT_DIR, f"{tag}.csv")
    json_path = os.path.join(OUT_DIR, f"{tag}.json")

    env = os.environ.copy()
    env["GZ_SIM_RESOURCE_PATH"] = f"{PX4_DIR}/Tools/simulation/gz/models:{PX4_DIR}/Tools/simulation/gz/worlds"
    env["PX4_GZ_WORLDS"] = f"{PX4_DIR}/Tools/simulation/gz/worlds"
    env["GZ_SIM_SERVER_CONFIG_PATH"] = f"{PX4_DIR}/Tools/simulation/gz/server.config"
    env["PX4_GZ_STANDALONE"] = "1"
    world_name = "default" if scenario == "S1_nominal" else "windy"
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
        time.sleep(2.5)

        env2 = env.copy()
        env2["PX4_GZ_MODEL_POSE"] = "5,0,0,0,0,3.14159"
        p2 = subprocess.Popen(
            [f"{PX4_DIR}/build/px4_sitl_default/bin/px4", "-i", "2", "-d", f"{PX4_DIR}/build/px4_sitl_default/etc"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env2
        )
        procs.append(p2)
        time.sleep(4.0)

        cmd = (
            f"source /opt/ros/humble/setup.bash && "
            f"source {REPO}/px4_ws/install/setup.bash && "
            f"python3 {BRIDGE_PY} --num-drones 2 --controller {controller} "
            f"--scenario {scenario} --seed {seed} "
            f"--log-path {csv_path} --summary-json {json_path} --duration 17.5"
        )
        try:
            subprocess.run(["bash", "-c", cmd], timeout=80, check=False)
        except subprocess.TimeoutExpired:
            print("   -> Bridge subprocess timed out cleanly", flush=True)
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

    if os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)
    return None


def main():
    results = []
    total = len(SCENARIOS) * len(CONTROLLERS) * len(SEEDS)
    idx = 0
    for sc in SCENARIOS:
        for ctrl in CONTROLLERS:
            for s in SEEDS:
                idx += 1
                print(f"[{idx}/{total}] Running {sc} | {ctrl} | seed={s}", flush=True)
                res = run_single(sc, ctrl, s)
                if res:
                    results.append(res)
                    print(f"   -> min_d={res['min_d_m']:.3f}m breach={res['breach']} time={res['mission_time_s']:.2f}s effort={res['control_effort']:.1f}", flush=True)
                else:
                    print("   -> FAILED/TIMEOUT", flush=True)

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "all_runs_summary.csv"), index=False)

    print("\n=== AGGREGATE MULTI-SEED SUMMARY ===")
    agg_rows = []
    for sc in SCENARIOS:
        sub_c = df[(df["scenario"] == sc) & (df["controller"] == "code_cbf")]
        sub_o = df[(df["scenario"] == sc) & (df["controller"] == "offline_conformal")]
        p_val = float(mannwhitneyu(sub_c["min_d_m"], sub_o["min_d_m"], alternative="greater").pvalue) if len(sub_c) > 0 and len(sub_o) > 0 else 1.0
        for ctrl, sub in [("code_cbf", sub_c), ("offline_conformal", sub_o)]:
            row = {
                "scenario": sc,
                "controller": ctrl,
                "n_runs": len(sub),
                "breach_pct": round(sub["breach"].mean() * 100.0, 1),
                "min_d_mean": round(sub["min_d_m"].mean(), 3),
                "min_d_std": round(sub["min_d_m"].std(ddof=1), 3),
                "min_d_worst": round(sub["min_d_m"].min(), 3),
                "goal_pct": round(sub["goal_reached"].mean() * 100.0, 1),
                "time_mean": round(sub["mission_time_s"].mean(), 2),
                "time_std": round(sub["mission_time_s"].std(ddof=1), 2),
                "effort_mean": round(sub["control_effort"].mean(), 2),
                "effort_std": round(sub["control_effort"].std(ddof=1), 2),
                "solve_mean_ms": round(sub["mean_solve_ms"].mean(), 3),
                "max_qhat": round(sub["max_qhat"].max(), 3),
                "p_val_min_d": round(p_val, 4),
            }
            agg_rows.append(row)
            print(row)
    pd.DataFrame(agg_rows).to_csv(os.path.join(OUT_DIR, "aggregate_summary.csv"), index=False)


if __name__ == "__main__":
    main()

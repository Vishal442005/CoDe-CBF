#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = "/media/jarvis/01DB55B559EC9500/Drones"
sys.path.insert(0, os.path.join(REPO, "px4_ws"))
from run_240_px4_benchmark import PX4_DIR, AGENT_BIN, BRIDGE_PY, OUT_DIR, SCENARIOS, CONTROLLERS, SEEDS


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
            print(row, flush=True)
    pd.DataFrame(agg_rows).to_csv(os.path.join(OUT_DIR, "aggregate_240_summary.csv"), index=False)

REPAIR_JOBS = [
    ("S2_jamming", "nominal_hocbf", [18]),
    ("S3_compound", "code_cbf", [17, 18, 19]),
    ("S3_compound", "offline_conformal", [16, 18]),
    ("S3_compound", "nominal_hocbf", [5, 6, 7, 8, 9]),
    ("S3_compound", "nominal_hocbf", [10, 11, 12, 13, 14]),
    ("S3_compound", "nominal_hocbf", [15, 16, 17, 18, 19]),
]


def run_chunk(scenario, controller, seeds):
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
            f"--scenario {scenario} --seeds '{seeds_str}' --out-dir {OUT_DIR} --duration 15.0"
        )
        subprocess.run(["bash", "-c", cmd], timeout=180, check=False)
    finally:
        for p in reversed(procs):
            try:
                p.terminate()
            except Exception:
                pass
        time.sleep(1.2)
        for p in reversed(procs):
            try:
                p.kill()
            except Exception:
                pass
        subprocess.run(["pkill", "-9", "-x", "px4"], check=False)
        subprocess.run(["pkill", "-9", "-x", "MicroXRCEAgent"], check=False)
        subprocess.run(["pkill", "-9", "-f", "gz sim -r"], check=False)
        time.sleep(1.0)


if __name__ == "__main__":
    for i, (sc, ctrl, seeds) in enumerate(REPAIR_JOBS, 1):
        print(f"\n=== Repair [{i}/{len(REPAIR_JOBS)}] {sc} | {ctrl} | seeds={seeds} ===", flush=True)
        run_chunk(sc, ctrl, seeds)
    aggregate_all()

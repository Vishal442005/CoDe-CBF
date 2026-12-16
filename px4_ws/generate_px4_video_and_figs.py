#!/usr/bin/env python3
"""
Generate exhaustive vector PDF supplementary figures (px4_sitl_validation.pdf,
px4_sitl_multiseed_pareto.pdf) with subcaptions below panels and large fonts,
plus the 1080p IEEE Xplore Multimedia Video (CoDe_CBF_PX4_SITL_Video.mp4)
from the 240-run PX4 v1.15.4 + Gazebo Harmonic benchmark (data/px4_sitl_240).
"""

import os
import subprocess
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO = "/media/jarvis/01DB55B559EC9500/Drones"
EX_DIR = os.path.join(REPO, "data/px4_sitl_240")
OUT_FIG1 = os.path.join(REPO, "figures/px4_sitl_validation.pdf")
OUT_FIG1_MS = os.path.join(REPO, "manuscript/figures/px4_sitl_validation.pdf")
OUT_FIG2 = os.path.join(REPO, "figures/px4_sitl_multiseed_pareto.pdf")
OUT_FIG2_MS = os.path.join(REPO, "manuscript/figures/px4_sitl_multiseed_pareto.pdf")
OUT_VID = os.path.join(REPO, "submission_package/05_MULTIMEDIA_AND_DATA_STATEMENT/CoDe_CBF_PX4_SITL_Video.mp4")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 13.5,
    "axes.titlesize": 14.5,
    "axes.labelsize": 14.0,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 9.8,
    "mathtext.fontset": "dejavusans",
})


def load_run(path):
    df = pd.read_csv(path)
    d1 = df[df["drone_id"] == 1].reset_index(drop=True)
    d2 = df[df["drone_id"] == 2].reset_index(drop=True)
    n = min(len(d1), len(d2))
    return d1.iloc[:n], d2.iloc[:n]


def make_trace_figure(d1_c, d2_c, d1_o, d2_o):
    fig = plt.figure(figsize=(16.0, 5.4), dpi=300)
    gs = GridSpec(1, 3, width_ratios=[1.12, 1.08, 1.0], wspace=0.28)

    # Panel (a): XY Trajectories over real Gazebo Harmonic (ogre2) top-down arena
    ax_a = fig.add_subplot(gs[0, 0])
    gz_3a = np.asarray(Image.open("/tmp/gazebo_previews/raw_supp3a_topdown.png").convert("RGB"))
    ax_a.imshow(gz_3a, extent=[-0.35, 6.00, -0.95, 2.25], aspect="auto", alpha=0.88, zorder=0)
    ax_a.plot(d1_c["px"], d1_c["py"], color="#1f77b4", lw=2.4, label="CoDe-CBF UAV 1")
    ax_a.plot(d2_c["px"], d2_c["py"], color="#27ae60", lw=2.4, label="CoDe-CBF UAV 2")
    ax_a.plot(d1_o["px"], d1_o["py"], color="#c0392b", lw=1.8, ls="--", alpha=0.88, label="Offline UAV 1")
    ax_a.plot(d2_o["px"], d2_o["py"], color="#e67e22", lw=1.8, ls="--", alpha=0.88, label="Offline UAV 2")
    ax_a.scatter([d1_c["px"].iloc[0], d2_c["px"].iloc[0]], [d1_c["py"].iloc[0], d2_c["py"].iloc[0]],
                 c="black", s=55, zorder=5, label="Start")
    ax_a.set_xlim(-0.35, 6.00)
    ax_a.set_ylim(-0.95, 2.25)
    ax_a.set_title(r"PX4 SITL XY Paths ($\mathrm{windy.sdf}$, S3 Seed 0)", pad=10, fontweight="bold")
    ax_a.set_xlabel("East $X$ (m)")
    ax_a.set_ylabel("North $Y$ (m)")
    ax_a.grid(False)
    ax_a.legend(loc="upper left", fontsize=8.8, framealpha=0.93, ncol=2)

    # Panel (b): Inter-UAV Separation d_min(t)
    ax_b = fig.add_subplot(gs[0, 1])
    t_c = d1_c["t_sim"].values
    t_o = d1_o["t_sim"].values
    ax_b.axvspan(0.3, 5.0, color="#f1c40f", alpha=0.22, label=r"260 ms RF Jamming ($\tau_{ij}$)")
    ax_b.axhline(0.80, color="#d35400", ls=":", lw=2.0, label=r"Wake Zone $0.80$ m")
    ax_b.axhline(0.50, color="#c0392b", ls="--", lw=1.8, label=r"Safe Limit $r_{\mathrm{safe}}=0.50$ m")
    ax_b.plot(t_c, d1_c["d_min"], color="#1e8449", lw=2.6,
              label=f"CoDe-CBF (min={d1_c['d_min'].min():.2f} m)")
    ax_b.plot(t_o, d1_o["d_min"], color="#c0392b", lw=2.2, ls="-.",
              label=f"Offline (min={d1_o['d_min'].min():.2f} m)")
    ax_b.set_title(r"Center-to-Center Separation $d_{\min}(t)$", pad=10, fontweight="bold")
    ax_b.set_xlabel("Mission Time (s)")
    ax_b.set_ylabel(r"Separation $d_{\min}$ (m)")
    ax_b.set_ylim(0.0, 5.8)
    ax_b.grid(True, ls="--", alpha=0.4)
    ax_b.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # Panel (c): Online Margin q_hat(t)
    ax_c = fig.add_subplot(gs[0, 2])
    q_c = np.maximum(d1_c["q_hat"].values, d2_c["q_hat"].values)
    q_o = np.maximum(d1_o["q_hat"].values, d2_o["q_hat"].values)
    ax_c.axvspan(0.3, 5.0, color="#f1c40f", alpha=0.22)
    ax_c.plot(t_c, q_c, color="#2980b9", lw=2.5, label=r"CoDe-CBF $\hat{q}_t$ (Online ACI)")
    ax_c.plot(t_o, q_o, color="#c0392b", lw=2.2, ls="--", label=r"Offline Static $q=1.024$")
    ax_c.set_title(r"Adaptive Margin $\hat{q}_t$ & QP Latency", pad=10, fontweight="bold")
    ax_c.set_xlabel("Mission Time (s)")
    ax_c.set_ylabel(r"Safety Margin $\hat{q}_t$ ($\mathrm{m/s^2}$)")
    ax_c.grid(True, ls="--", alpha=0.4)
    ax_c.legend(loc="upper right", fontsize=9.2, framealpha=0.92)
    ax_c.text(
        0.52, 0.63,
        f"Mean QP Solve: {d1_c['solve_ms'].mean():.2f} ms\n(50 Hz / 20 ms Budget)",
        transform=ax_c.transAxes, ha="center", va="center", fontsize=10.0, fontweight="bold",
        color="#1b4f72", bbox=dict(boxstyle="round,pad=0.32", fc="#ebf5fb", ec="#2980b9", lw=1.1),
    )

    ax_a.text(0.5, -0.25, "(a) EKF2 XY Trajectories (S3).", transform=ax_a.transAxes, ha="center", va="top", fontsize=13.5, fontweight="bold")
    ax_b.text(0.5, -0.25, "(b) Separation vs. Safety Limits.", transform=ax_b.transAxes, ha="center", va="top", fontsize=13.5, fontweight="bold")
    ax_c.text(0.5, -0.25, "(c) Online Margin Inflation.", transform=ax_c.transAxes, ha="center", va="top", fontsize=13.5, fontweight="bold")

    fig.subplots_adjust(top=0.90, bottom=0.21, left=0.06, right=0.985, wspace=0.28)
    for p in (OUT_FIG1, OUT_FIG1_MS):
        fig.savefig(p, dpi=300)
    plt.close(fig)
    print("Saved:", OUT_FIG1)


def make_multiseed_figure(agg_df):
    fig = plt.figure(figsize=(16.5, 5.5), dpi=300)
    gs = GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.0], wspace=0.30)

    sc_order = ["S1_nominal", "S2_jamming", "S3_compound"]
    sc_labels = ["S1: Nominal\n(20 ms AoI)", "S2: RF Jam\n(260 ms AoI)", "S3: Compound\n(Jam+Gust+20%)"]
    ctrls = [
        ("code_cbf", "CoDe-CBF (Prop.)", "#27ae60", ""),
        ("offline_conformal", "Offline Conf.", "#2980b9", "//"),
        ("racbf", "RaCBF (Robust)", "#e67e22", "\\\\"),
        ("nominal_hocbf", "Nominal HOCBF", "#c0392b", ".."),
    ]
    x = np.arange(len(sc_order))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    def get_vals(ctrl, col):
        return [float(agg_df[(agg_df["scenario"] == s) & (agg_df["controller"] == ctrl)][col].iloc[0]) for s in sc_order]

    # Panel (a): Safe Breach Rate (<0.50 m, target <= 5%)
    ax_a = fig.add_subplot(gs[0, 0])
    for (c_id, c_lbl, col, hatch), off in zip(ctrls, offsets):
        vals = get_vals(c_id, "safe_breach_pct")
        bars = ax_a.bar(x + off, vals, width=w, color=col, edgecolor="#1a252f", lw=0.9, hatch=hatch, label=c_lbl)
        for bar in bars:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_a.axhline(5.0, color="#1e8449", ls="--", lw=1.4, label=r"$\alpha_{\mathrm{target}}=5\%$")
    ax_a.set_xticks(x); ax_a.set_xticklabels(sc_labels, fontsize=10.5)
    ax_a.set_ylabel("Safe Breach (<0.50 m, %)")
    ax_a.set_ylim(0, 114)
    ax_a.set_title("Safe Breach Rate (<0.50 m, N=20)", pad=10, fontweight="bold")
    ax_a.grid(True, ls="--", alpha=0.4)
    ax_a.legend(loc="upper left", fontsize=8.4, framealpha=0.92, ncol=2)

    # Panel (b): Median Min Separation (m)
    ax_b = fig.add_subplot(gs[0, 1])
    for (c_id, c_lbl, col, hatch), off in zip(ctrls, offsets):
        meds = get_vals(c_id, "min_d_med")
        iqrs = [v / 2.0 for v in get_vals(c_id, "min_d_iqr")]
        ax_b.bar(x + off, meds, yerr=iqrs, width=w, color=col, edgecolor="#1a252f", lw=0.9, hatch=hatch, capsize=2.5, label=c_lbl)
    ax_b.axhline(0.80, color="#d35400", ls="--", lw=1.8, label=r"Wake $0.80$ m")
    ax_b.axhline(0.50, color="#7f0000", ls=":", lw=1.8, label=r"$r_{\mathrm{safe}}=0.50$ m")
    ax_b.set_xticks(x); ax_b.set_xticklabels(sc_labels, fontsize=10.5)
    ax_b.set_ylabel(r"Median Min Separation $d_{\min}$ (m)")
    ax_b.set_ylim(0, 1.45)
    ax_b.set_title(r"Min Separation (Median $\pm$ IQR/2)", pad=10, fontweight="bold")
    ax_b.grid(True, ls="--", alpha=0.4)
    ax_b.legend(loc="upper right", fontsize=8.4, framealpha=0.92, ncol=2)

    # Panel (c): Safe-Goal Completion (%)
    ax_c = fig.add_subplot(gs[0, 2])
    for (c_id, c_lbl, col, hatch), off in zip(ctrls, offsets):
        sg = get_vals(c_id, "safe_goal_pct")
        bars = ax_c.bar(x + off, sg, width=w, color=col, edgecolor="#1a252f", lw=0.9, hatch=hatch, label=c_lbl)
        for bar in bars:
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_c.set_xticks(x); ax_c.set_xticklabels(sc_labels, fontsize=10.5)
    ax_c.set_ylabel("Safe-Goal Completion (%)")
    ax_c.set_ylim(0, 118)
    ax_c.set_title("Safe-Goal Success Rate (%)", pad=10, fontweight="bold")
    ax_c.grid(True, ls="--", alpha=0.4)
    ax_c.legend(loc="lower left", fontsize=8.4, framealpha=0.92, ncol=2)

    ax_a.text(0.5, -0.27, "(a) Safe Breach vs. 5% Budget.", transform=ax_a.transAxes, ha="center", va="top", fontsize=13.5, fontweight="bold")
    ax_b.text(0.5, -0.27, "(b) Median Separation & Wilcoxon p.", transform=ax_b.transAxes, ha="center", va="top", fontsize=13.5, fontweight="bold")
    ax_c.text(0.5, -0.27, "(c) Safe-Goal Success Rate.", transform=ax_c.transAxes, ha="center", va="top", fontsize=13.5, fontweight="bold")

    fig.subplots_adjust(top=0.90, bottom=0.22, left=0.055, right=0.985, wspace=0.30)
    for p in (OUT_FIG2, OUT_FIG2_MS):
        fig.savefig(p, dpi=300)
    plt.close(fig)
    print("Saved:", OUT_FIG2)


def draw_quadrotor_3d(ax, p, color, label):
    x, y, z = p
    arm = 0.28
    ax.plot([x - arm, x + arm], [y - arm, y + arm], [z, z], color=color, lw=2.8)
    ax.plot([x - arm, x + arm], [y + arm, y - arm], [z, z], color=color, lw=2.8)
    for dx, dy in [(arm, arm), (-arm, -arm), (arm, -arm), (-arm, arm)]:
        ax.scatter([x + dx], [y + dy], [z], color=color, s=30, depthshade=False)
    ax.text(x, y, z + 0.35, label, color=color, fontsize=10.5, fontweight="bold", ha="center")


def _render_replay_pass(frames_dir, frame_idx, sc_title, base_label, d1_c, d2_c, d1_b, d2_b, base_q_label, sample_save_path=None):
    t_c = d1_c["t_sim"].values
    t_b = d1_b["t_sim"].values
    q_c = np.maximum(d1_c["q_hat"].values, d2_c["q_hat"].values)
    q_b = np.maximum(d1_b["q_hat"].values, d2_b["q_hat"].values)
    eff_c = np.cumsum((d1_c["ux"]**2 + d1_c["uy"]**2 + d1_c["uz"]**2 + d2_c["ux"]**2 + d2_c["uy"]**2 + d2_c["uz"]**2) * 0.02 * 0.5)
    eff_b = np.cumsum((d1_b["ux"]**2 + d1_b["uy"]**2 + d1_b["uz"]**2 + d2_b["ux"]**2 + d2_b["uy"]**2 + d2_b["uz"]**2) * 0.02 * 0.5)

    n_steps = max(len(d1_c), len(d1_b))
    t_max = max(float(t_c[-1]), float(t_b[-1]))
    step_indices = list(range(0, n_steps, 3))
    if step_indices[-1] != n_steps - 1:
        step_indices.append(n_steps - 1)

    for idx_pos, k in enumerate(step_indices):
        kc = min(k, len(d1_c) - 1)
        kb = min(k, len(d1_b) - 1)

        fig = plt.figure(figsize=(16, 9), dpi=120)
        fig.patch.set_facecolor("#f8fafc")
        gs = GridSpec(2, 2, height_ratios=[1.55, 1.0], hspace=0.32, wspace=0.18,
                      left=0.06, right=0.96, top=0.87, bottom=0.08)

        t_now = max(float(t_c[kc]), float(t_b[kb]))
        aoi_now = d1_c["aoi_ms"].iloc[kc]
        jam_str = "260 ms RF JAMMING BURST (tau_ij = 260 ms)" if aoi_now > 100 else "20 ms Nominal DDS Link"
        jam_color = "#d97706" if aoi_now > 100 else "#059669"

        fig.suptitle(f"{sc_title}   |   t = {t_now:4.2f} s", fontsize=15.5, fontweight="bold", color="#0f172a", y=0.96)
        fig.text(0.5, 0.915, jam_str, ha="center", va="center", fontsize=11.5,
                 fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.25", fc=jam_color, ec="none"))

        # Left 3D: CoDe-CBF
        ax_l3 = fig.add_subplot(gs[0, 0], projection="3d")
        d_c_now = d1_c["d_min"].iloc[kc]
        ax_l3.set_title(f"CoDe-CBF (Proposed)  |  d_min = {d_c_now:.2f} m  |  Effort = {eff_c.iloc[kc]:.0f}",
                        fontweight="bold", color="#065f46", pad=6, fontsize=12.5)
        ax_l3.plot(d1_c["px"].iloc[:kc+1], d1_c["py"].iloc[:kc+1], d1_c["pz"].iloc[:kc+1], color="#2563eb", lw=2.2, alpha=0.85)
        ax_l3.plot(d2_c["px"].iloc[:kc+1], d2_c["py"].iloc[:kc+1], d2_c["pz"].iloc[:kc+1], color="#059669", lw=2.2, alpha=0.85)
        draw_quadrotor_3d(ax_l3, [d1_c["px"].iloc[kc], d1_c["py"].iloc[kc], d1_c["pz"].iloc[kc]], "#1d4ed8", "UAV 1")
        draw_quadrotor_3d(ax_l3, [d2_c["px"].iloc[kc], d2_c["py"].iloc[kc], d2_c["pz"].iloc[kc]], "#047857", "UAV 2")
        ax_l3.set_xlim(-0.5, 6.2); ax_l3.set_ylim(-2.2, 2.2); ax_l3.set_zlim(0.0, 3.2)
        ax_l3.set_xlabel("East X (m)"); ax_l3.set_ylabel("North Y (m)"); ax_l3.set_zlabel("Alt Z (m)")
        ax_l3.view_init(elev=22, azim=-62)

        # Right 3D: Baseline
        ax_r3 = fig.add_subplot(gs[0, 1], projection="3d")
        d_b_now = d1_b["d_min"].iloc[kb]
        d_b_min_sofar = float(d1_b["d_min"].iloc[:kb+1].min())
        if d_b_min_sofar < 0.50:
            r_title = f"{base_label}  |  SAFE BREACH (<0.50 m)! min d = {d_b_min_sofar:.2f} m"
            r_col = "#991b1b"
        elif d_b_min_sofar < 0.80:
            r_title = f"{base_label}  |  WAKE ENTRY (<0.80 m) | min d = {d_b_min_sofar:.2f} m"
            r_col = "#b45309"
        else:
            r_title = f"{base_label}  |  d_min = {d_b_now:.2f} m  |  Effort = {eff_b.iloc[kb]:.0f}"
            r_col = "#334155"
        ax_r3.set_title(r_title, fontweight="bold", color=r_col, pad=6, fontsize=12.5)
        ax_r3.plot(d1_b["px"].iloc[:kb+1], d1_b["py"].iloc[:kb+1], d1_b["pz"].iloc[:kb+1], color="#dc2626", lw=2.2, alpha=0.85)
        ax_r3.plot(d2_b["px"].iloc[:kb+1], d2_b["py"].iloc[:kb+1], d2_b["pz"].iloc[:kb+1], color="#ea580c", lw=2.2, alpha=0.85)
        draw_quadrotor_3d(ax_r3, [d1_b["px"].iloc[kb], d1_b["py"].iloc[kb], d1_b["pz"].iloc[kb]], "#b91c1c", "UAV 1")
        draw_quadrotor_3d(ax_r3, [d2_b["px"].iloc[kb], d2_b["py"].iloc[kb], d2_b["pz"].iloc[kb]], "#c2410c", "UAV 2")
        ax_r3.set_xlim(-0.5, 6.2); ax_r3.set_ylim(-2.2, 2.2); ax_r3.set_zlim(0.0, 3.2)
        ax_r3.set_xlabel("East X (m)"); ax_r3.set_ylabel("North Y (m)"); ax_r3.set_zlabel("Alt Z (m)")
        ax_r3.view_init(elev=22, azim=-62)

        # Bottom Left: d_min(t)
        ax_bl = fig.add_subplot(gs[1, 0])
        ax_bl.axvspan(0.3, 5.2, color="#fde68a", alpha=0.45, label="260 ms Jamming")
        ax_bl.axhline(0.80, color="#d97706", ls="--", lw=1.8, label="Wake Limit (0.80 m)")
        ax_bl.axhline(0.50, color="#991b1b", ls=":", lw=1.8, label="Safety Limit (0.50 m)")
        ax_bl.plot(t_c[:kc+1], d1_c["d_min"].iloc[:kc+1], color="#059669", lw=2.6, label="CoDe-CBF (Safe)")
        ax_bl.plot(t_b[:kb+1], d1_b["d_min"].iloc[:kb+1], color="#dc2626", lw=2.2, ls="-.", label=base_label)
        ax_bl.set_xlim(0, t_max); ax_bl.set_ylim(0, 5.8)
        ax_bl.set_xlabel("Mission Time (s)"); ax_bl.set_ylabel(r"Separation $d_{\min}$ (m)")
        ax_bl.grid(True, ls="--", alpha=0.35)
        ax_bl.legend(loc="upper right", fontsize=8.8, framealpha=0.94, ncol=2)

        # Bottom Right: q_hat(t)
        ax_br = fig.add_subplot(gs[1, 1])
        ax_br.axvspan(0.3, 5.2, color="#fde68a", alpha=0.45, label="260 ms Jamming")
        ax_br.plot(t_c[:kc+1], q_c[:kc+1], color="#2563eb", lw=2.6, label=r"CoDe-CBF $\hat{q}_t$ (Online ACI)")
        ax_br.plot(t_b[:kb+1], q_b[:kb+1], color="#dc2626", lw=2.2, ls="--", label=base_q_label)
        ax_br.set_xlim(0, t_max); ax_br.set_ylim(0, 4.6)
        ax_br.set_xlabel("Mission Time (s)"); ax_br.set_ylabel(r"Safety Margin $\hat{q}_t$ ($\mathrm{m/s^2}$)")
        ax_br.grid(True, ls="--", alpha=0.35)
        ax_br.legend(loc="upper right", fontsize=8.8, framealpha=0.94, ncol=2)

        png_path = os.path.join(frames_dir, f"frame_{frame_idx:05d}.png")
        fig.savefig(png_path, dpi=120)
        if sample_save_path and idx_pos == len(step_indices) // 2:
            fig.savefig(sample_save_path, dpi=120)
        plt.close(fig)
        frame_idx += 1
        for _ in range(2):
            os.link(png_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png"))
            frame_idx += 1
    return frame_idx


def make_video(d1_s2c, d2_s2c, d1_s2n, d2_s2n, d1_s3c, d2_s3c, d1_s3o, d2_s3o, agg_df):
    frames_dir = "/tmp/px4_video_frames"
    os.makedirs(frames_dir, exist_ok=True)
    for f in os.listdir(frames_dir):
        os.remove(os.path.join(frames_dir, f))

    fps = 24
    frame_idx = 0

    # 1. Title Card (3.5 s = 84 frames)
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0f172a"); ax.axis("off")
    ax.text(0.5, 0.68, "CoDe-CBF: Conformalized Delay-Aware Control Barrier Functions",
            ha="center", va="center", fontsize=26, fontweight="bold", color="white")
    ax.text(0.5, 0.56, "240-Run PX4 v1.15.4 + Gazebo Harmonic (windy.sdf) SITL Validation",
            ha="center", va="center", fontsize=19, color="#38bdf8", fontweight="bold")
    ax.text(0.5, 0.39,
            "2 x Holybro x500 (gz_x500, 0.225 m arm / 0.50 m rotor span)  |  50 Hz ROS 2 Offboard (20 ms budget)\n"
            "Safety Limit r_safe = 0.50 m (alpha = 0.05)  |  Wake Limit r_wake = 0.80 m (0.30 m tip clearance)\n"
            "Pass 1: S2 RF Jamming (vs. Nominal HOCBF)  |  Pass 2: S3 Compound OOD (vs. Offline Conformal)",
            ha="center", va="center", fontsize=13.5, color="#e2e8f0", linespacing=1.65)
    ax.text(0.5, 0.16, "IEEE Robotics and Automation Letters (RA-L) — Supplementary Multimedia",
            ha="center", va="center", fontsize=12.5, color="#94a3b8")
    title_path = os.path.join(frames_dir, "title.png")
    fig.savefig(title_path, dpi=120)
    plt.close(fig)
    for _ in range(84):
        os.link(title_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png"))
        frame_idx += 1
    os.remove(title_path)

    # 2. Pass 1: S2_jamming (CoDe-CBF vs Nominal HOCBF) & Pass 2: S3_compound (CoDe-CBF vs Offline Conformal)
    frame_idx = _render_replay_pass(
        frames_dir, frame_idx,
        "Pass 1 — PX4 SITL S2: 260 ms RF Jamming (windy.sdf, Seed 0)",
        "Nominal HOCBF",
        d1_s2c, d2_s2c, d1_s2n, d2_s2n,
        r"Nominal HOCBF ($q = 0.0\ \mathrm{m/s^2}$)",
    )
    frame_idx = _render_replay_pass(
        frames_dir, frame_idx,
        "Pass 2 — PX4 SITL S3: Compound OOD (260 ms Jam + Gust + 20% Loss, Seed 0)",
        "Offline Conformal",
        d1_s3c, d2_s3c, d1_s3o, d2_s3o,
        r"Offline Static $q = 1.024\ \mathrm{m/s^2}$",
        sample_save_path="/tmp/vid_mid_check.png",
    )

    # 3. Closing 240-Run Multi-Seed Statistical Summary Card (6.0 s = 144 frames)
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0f172a"); ax.axis("off")
    ax.text(0.5, 0.89, "240-Run PX4 SITL + Gazebo Harmonic Summary (N = 20 Seeds/Scenario, 4 Controllers)",
            ha="center", va="center", fontsize=19, fontweight="bold", color="white")

    ctrl_names = {
        "code_cbf": "CoDe-CBF (Prop.)",
        "offline_conformal": "Offline Conf.",
        "racbf": "RaCBF (w=0.65)",
        "nominal_hocbf": "Nominal HOCBF",
    }
    lines = ["Scenario     Controller        SafeBr(<0.5m) Wake(<0.8m) Med d [IQR]   SafeGoal%  Time(s)    Solve(ms) p-val(Wilc.)"]
    lines.append("-" * 114)
    for _, r in agg_df.iterrows():
        cn = ctrl_names[r["controller"]]
        p_str = "--" if pd.isna(r["wilcoxon_p"]) else f"{r['wilcoxon_p']:.4g}"
        t_str = f"{r['time_mean']:.2f}±{r['time_std']:.2f}"
        med_str = f"{r['min_d_med']:.3f}[{r['min_d_iqr']:.3f}]"
        lines.append(
            f"{r['scenario']:<12} {cn:<17} {r['safe_breach_pct']:>5.1f}%        {r['wake_zone_pct']:>5.1f}%      "
            f"{med_str:<13} {r['safe_goal_pct']:>5.1f}%     {t_str:<10} {r['solve_mean_ms']:>5.3f}     {p_str:<10}"
        )
    ax.text(0.5, 0.50, "\n".join(lines), ha="center", va="center", fontsize=9.8,
            color="#e2e8f0", family="monospace", linespacing=1.58,
            bbox=dict(boxstyle="round,pad=0.65", fc="#1e293b", ec="#38bdf8", lw=1.8))
    ax.text(0.5, 0.11, "r_safe = 0.50 m physical barrier | r_wake = 0.80 m downwash buffer (0.30 m tip clear.) | 50 Hz ROS 2 Offboard",
            ha="center", va="center", fontsize=12.0, color="#94a3b8")
    end_path = os.path.join(frames_dir, "end.png")
    fig.savefig(end_path, dpi=120)
    fig.savefig("/tmp/vid_end_check.png", dpi=120)
    plt.close(fig)
    for _ in range(144):
        os.link(end_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png"))
        frame_idx += 1
    os.remove(end_path)

    os.makedirs(os.path.dirname(OUT_VID), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(frames_dir, "frame_%05d.png"),
        "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", OUT_VID
    ]
    subprocess.run(cmd, check=True)
    print(f"Saved exhaustive video: {OUT_VID} ({frame_idx / fps:.1f} s)")


if __name__ == "__main__":
    agg_df = pd.read_csv(os.path.join(EX_DIR, "aggregate_240_summary.csv"))
    d1_s2c, d2_s2c = load_run(os.path.join(EX_DIR, "S2_jamming__code_cbf__seed0.csv"))
    d1_s2n, d2_s2n = load_run(os.path.join(EX_DIR, "S2_jamming__nominal_hocbf__seed0.csv"))
    d1_s3c, d2_s3c = load_run(os.path.join(EX_DIR, "S3_compound__code_cbf__seed0.csv"))
    d1_s3o, d2_s3o = load_run(os.path.join(EX_DIR, "S3_compound__offline_conformal__seed0.csv"))
    make_trace_figure(d1_s3c, d2_s3c, d1_s3o, d2_s3o)
    make_multiseed_figure(agg_df)
    make_video(d1_s2c, d2_s2c, d1_s2n, d2_s2n, d1_s3c, d2_s3c, d1_s3o, d2_s3o, agg_df)

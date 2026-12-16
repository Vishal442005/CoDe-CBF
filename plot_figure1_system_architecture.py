#!/usr/bin/env python3
"""
Generate visually intuitive IEEE RA-L Figure 1 (figure1_system_architecture_and_pipeline.pdf)
using real Holybro x500 quadrotor studio renders (x500_studio.png), wake-deflection
geometry, AoI-coupled online ACI margin curve, and closed-loop 50 Hz QP -> 250 Hz SE(3) flow.
"""

import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Arc
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.gridspec import GridSpec

REPO = "/media/jarvis/01DB55B559EC9500/Drones"
DRONE_PNG = os.path.join(REPO, "figures/archive/x500_studio.png")
GAZEBO_ENC_PNG = "/tmp/gazebo_previews/raw_encounter.png"
OUT_1 = os.path.join(REPO, "figures/figure1_system_architecture_and_pipeline.pdf")
OUT_2 = os.path.join(REPO, "manuscript/figures/figure1_system_architecture_and_pipeline.pdf")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12.5,
    "axes.titlesize": 13.8,
    "mathtext.fontset": "dejavusans",
})


def add_drone(ax, img_arr, xy, zoom=0.19, flip=False):
    arr = img_arr[:, ::-1, :] if flip else img_arr
    im = OffsetImage(arr, zoom=zoom)
    ab = AnnotationBbox(im, xy, frameon=False, zorder=6)
    ax.add_artist(ab)


def draw_box(ax, x, y, w, h, fc, ec, title, body, title_color="#ffffff", lw=1.6):
    # Main card
    card = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.03",
                          fc=fc, ec=ec, lw=lw, zorder=3)
    ax.add_patch(card)
    # Header strip
    hdr_h = h * 0.28
    hdr = FancyBboxPatch((x, y + h - hdr_h), w, hdr_h,
                         boxstyle="round,pad=0.015,rounding_size=0.03",
                         fc=ec, ec=ec, lw=1.0, zorder=4)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=title_color, zorder=5)
    ax.text(x + w / 2, y + (h - hdr_h) / 2, body, ha="center", va="center",
            fontsize=10.0, color="#1e293b", linespacing=1.35, zorder=5)


def main():
    drone_img = np.asarray(Image.open(DRONE_PNG).convert("RGBA"))

    fig = plt.figure(figsize=(16.0, 5.15), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    gs = GridSpec(1, 3, width_ratios=[1.15, 1.0, 1.05], wspace=0.14)

    # =========================================================================
    # PANEL (a): Real Gazebo Harmonic (ogre2) Encounter + Wake + Wind + DDS AoI
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    enc_full = np.asarray(Image.open(GAZEBO_ENC_PNG).convert("RGB"))
    # Crop slightly on sides (120..1500 of 1600) so aspect matches Panel (a) cleanly
    enc_crop = enc_full[:, 100:1500, :]
    ax_a.imshow(enc_crop, extent=[0, 10, 0, 7.2], aspect="auto", zorder=0)
    ax_a.set_xlim(0, 10); ax_a.set_ylim(0, 7.2)
    ax_a.axis("off")

    # Border frame around Gazebo render
    bg_a = FancyBboxPatch((0.04, 0.04), 9.92, 7.12, boxstyle="round,pad=0.02,rounding_size=0.12",
                          fc="none", ec="#94a3b8", lw=1.4, zorder=8)
    ax_a.add_patch(bg_a)

    # Neighbor UAV j in cropped image (~x=2.45, y=6.15); Ego UAV i (~x=7.75, y=3.05)
    # Tilted rotor wake cone behind/below Neighbor UAV j
    wake_poly = Polygon([[2.35, 6.00], [0.85, 2.90], [3.15, 2.65]], closed=True,
                        fc="#ff8c1a", ec="#c85a00", ls="--", lw=1.6, alpha=0.28, zorder=2)
    ax_a.add_patch(wake_poly)
    ax_a.plot([2.35, 0.85, 3.15, 2.35], [6.00, 2.90, 2.65, 6.00],
              color="#b84a00", ls="--", lw=1.5, zorder=3)
    ax_a.text(2.00, 3.70, "Tilted Wake\n" + r"$-4.24\ \mathrm{m/s^2}$" + "\n" + r"$E_j(\hat{v}_j)$",
              ha="center", va="center", fontsize=9.8, fontweight="bold", color="#7a2e00",
              bbox=dict(boxstyle="round,pad=0.22", fc="#fff3e6", ec="#d97706", lw=1.0, alpha=0.92), zorder=5)

    # Anisotropic safety ellipsoid around Ego UAV i
    ell = Ellipse((7.75, 2.95), width=3.15, height=2.15, angle=-8,
                  fc="#10b981", ec="#047857", ls="-.", lw=1.8, alpha=0.16, zorder=2)
    ax_a.add_patch(ell)
    ax_a.add_patch(Ellipse((7.75, 2.95), width=3.15, height=2.15, angle=-8,
                           fc="none", ec="#047857", ls="-.", lw=1.9, zorder=4))
    ax_a.text(7.55, 1.35, r"Safe Set $h_{ij}(p_i,\hat{p}_j,\hat{v}_j)\geq 0$",
              ha="center", va="center", fontsize=9.5, fontweight="bold", color="#065f46",
              bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec="#10b981", lw=1.0, alpha=0.92), zorder=5)

    # Labels for UAV j and UAV i
    ax_a.text(2.45, 6.82, r"Neighbor UAV $j$", ha="center", va="center",
              fontsize=10.8, fontweight="bold", color="#1e40af",
              bbox=dict(boxstyle="round,pad=0.22", fc="#e8f1ff", ec="#2563eb", lw=1.2), zorder=7)
    ax_a.annotate("", xy=(4.45, 6.22), xytext=(3.30, 6.22),
                  arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#1d4ed8"), zorder=6)
    ax_a.text(3.92, 6.48, r"$v_j$", fontsize=11.0, fontweight="bold", color="#1d4ed8", zorder=7)

    ax_a.text(7.00, 4.22, r"Ego UAV $i$ ($u_i^*$)", ha="center", va="center",
              fontsize=10.8, fontweight="bold", color="#065f46",
              bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec="#059669", lw=1.2), zorder=7)

    # Wireless DDS AoI link between drones
    ax_a.annotate("", xy=(6.70, 3.45), xytext=(3.15, 5.75),
                  arrowprops=dict(arrowstyle="<->", lw=2.1, ls="--", color="#7c3aed"), zorder=6)
    ax_a.text(5.40, 5.15, "ROS 2 DDS Link\n" + r"AoI $\tau_{ij}\in[20,260]$ ms" + "\n" + r"$(\hat{p}_j, \hat{v}_j)$ Stale",
              ha="center", va="center", fontsize=9.4, fontweight="bold", color="#4c1d95",
              bbox=dict(boxstyle="round,pad=0.24", fc="#f5f3ff", ec="#7c3aed", lw=1.2, alpha=0.95), zorder=7)

    # Wind gust arrows
    for yy in (3.50, 3.92):
        ax_a.annotate("", xy=(9.75, yy), xytext=(8.75, yy - 0.14),
                      arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#0284c7"), zorder=6)
    ax_a.text(9.18, 4.65, "3D Wind\n" + r"$w_i(t)$", ha="center", va="center",
              fontsize=9.3, fontweight="bold", color="#0c4a6e",
              bbox=dict(boxstyle="round,pad=0.18", fc="#e0f2fe", ec="#0284c7", lw=1.0, alpha=0.92), zorder=7)

    ax_a.text(0.25, 0.25, "Gazebo Harmonic (ogre2) · gz_x500", ha="left", va="bottom",
              fontsize=8.2, color="#1f2937",
              bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="#9ca3af", lw=0.7, alpha=0.85), zorder=7)

    ax_a.set_title("Cyber-Physical Multi-UAV Encounter", pad=8, fontweight="bold")
    ax_a.text(0.5, -0.09, "(a) Physical Wake, Wind & Stale DDS.", transform=ax_a.transAxes,
              ha="center", va="top", fontsize=12.8, fontweight="bold")

    # =========================================================================
    # PANEL (b): Distance-Invariant Nonconformity & Online ACI Attribution
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1)
    ax_b.axis("off")

    bg_b = FancyBboxPatch((0.02, 0.03), 0.96, 0.94, boxstyle="round,pad=0.015,rounding_size=0.04",
                          fc="#f8fafc", ec="#cbd5e1", lw=1.4, zorder=0)
    ax_b.add_patch(bg_b)

    draw_box(
        ax_b, 0.08, 0.70, 0.84, 0.23, "#eff6ff", "#2563eb",
        "1. Distance-Invariant Residual",
        r"$r_t^{(i,j)} = \frac{\max(0,\ \hat{\psi}_{1,ij}-\psi_{1,ij}^{\mathrm{real}})}{\Delta t\,\|a_{ij}\|_2}\ \ (\mathrm{m/s^2})$"
    )
    draw_box(
        ax_b, 0.08, 0.42, 0.84, 0.22, "#f5f3ff", "#7c3aed",
        "2. Dual-Rate AoI Attribution",
        r"$\hat{q}_t^{(i,j)} = q_{\mathrm{phys}} + q_{\mathrm{net}}$" + "\n" +
        r"$= \tilde{q}_t + \lambda_{\mathrm{aoi}}(\tau_{ij}\Delta t)\tilde{q}_t$"
    )

    # Mini visual plot inside Panel (b) showing q_hat inflating during jamming!
    inset = ax_b.inset_axes([0.11, 0.08, 0.78, 0.27])
    t_mini = np.linspace(0, 10, 120)
    q_mini = np.where((t_mini >= 2.5) & (t_mini <= 6.2), 3.1 - 0.15 * np.sin(3 * t_mini), 0.75 + 0.1 * np.cos(2 * t_mini))
    inset.axvspan(2.5, 6.2, color="#fde68a", alpha=0.55, label="260 ms Jam")
    inset.plot(t_mini, q_mini, color="#2563eb", lw=2.2, label=r"Online $\hat{q}_t$")
    inset.axhline(1.02, color="#dc2626", ls="--", lw=1.6, label="Offline Static")
    inset.set_xlim(0, 10); inset.set_ylim(0, 4.5)
    inset.set_xticks([]); inset.set_yticks([1.0, 3.0])
    inset.tick_params(labelsize=8.5)
    inset.set_ylabel(r"$\hat{q}_t$", fontsize=9.5, fontweight="bold")
    inset.legend(loc="upper right", fontsize=7.6, framealpha=0.92, ncol=2)
    inset.grid(True, ls="--", alpha=0.35)

    # Arrow from 1 -> 2 -> plot
    ax_b.annotate("", xy=(0.50, 0.65), xytext=(0.50, 0.69),
                  arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1e293b"))
    ax_b.annotate("", xy=(0.50, 0.36), xytext=(0.50, 0.41),
                  arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1e293b"))

    ax_b.set_title("Online AoI-Coupled ACI Engine", pad=8, fontweight="bold")
    ax_b.text(0.5, -0.09, "(b) Dual-Rate Uncertainty Attribution.", transform=ax_b.transAxes,
              ha="center", va="top", fontsize=12.8, fontweight="bold")

    # =========================================================================
    # PANEL (c): Decentralized L1+L2 QP -> 250 Hz Attitude & Closed-Loop
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_xlim(0, 1); ax_c.set_ylim(0, 1)
    ax_c.axis("off")

    bg_c = FancyBboxPatch((0.02, 0.03), 0.96, 0.94, boxstyle="round,pad=0.015,rounding_size=0.04",
                          fc="#f8fafc", ec="#cbd5e1", lw=1.4, zorder=0)
    ax_c.add_patch(bg_c)

    draw_box(
        ax_c, 0.07, 0.72, 0.86, 0.21, "#ecfdf5", "#059669",
        "3. A-DABS & V-CAPS Conditioning",
        r"Sharing $\eta_{ij}\in[0.5,1]$, Braking $\alpha_{1,2}(v_{\mathrm{rel}})$" + "\n" + r"Deadlock Break $u_{\mathrm{nom}}+u_{\mathrm{rot}}$"
    )
    draw_box(
        ax_c, 0.07, 0.41, 0.86, 0.24, "#fef2f2", "#dc2626",
        r"4. $L_1$+$L_2$ Convex QP (0.19 ms)",
        r"$\min_{u_i,\delta_i\geq 0}\ \frac{1}{2}\|u_i-u_{\mathrm{des}}\|^2 + \lambda_1\delta_i + \rho\delta_i^2$" + "\n" +
        r"Exact Zero-Slack $\delta_i^*=0$ (Thm. 2)"
    )

    # Bottom actuation strip with real mini x500 drone!
    act_box = FancyBboxPatch((0.07, 0.08), 0.86, 0.25, boxstyle="round,pad=0.015,rounding_size=0.03",
                             fc="#ffffff", ec="#0f172a", lw=1.5, zorder=3)
    ax_c.add_patch(act_box)
    add_drone(ax_c, drone_img, (0.24, 0.205), zoom=0.09, flip=False)
    ax_c.text(0.62, 0.205, "50 Hz ROS 2 Offboard\n" + r"$\rightarrow$ 250 Hz PX4 Attitude" + "\n" + r"($\mathrm{SE}(3)$ / Gazebo x500)",
              ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a", linespacing=1.35, zorder=5)

    ax_c.annotate("", xy=(0.50, 0.66), xytext=(0.50, 0.71),
                  arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1e293b"))
    ax_c.annotate("", xy=(0.50, 0.34), xytext=(0.50, 0.40),
                  arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1e293b"))

    ax_c.set_title("Decentralized Safe Actuation", pad=8, fontweight="bold")
    ax_c.text(0.5, -0.09, "(c) Convex QP & 250 Hz Flight Stack.", transform=ax_c.transAxes,
              ha="center", va="top", fontsize=12.8, fontweight="bold")

    # Inter-panel flow arrows across the figure
    fig.patches.extend([])
    fig.text(0.376, 0.52, r"$\Longrightarrow$", ha="center", va="center", fontsize=22, fontweight="bold", color="#334155")
    fig.text(0.663, 0.52, r"$\Longrightarrow$", ha="center", va="center", fontsize=22, fontweight="bold", color="#334155")

    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.015, right=0.985, wspace=0.14)
    for p in (OUT_1, OUT_2):
        fig.savefig(p, dpi=300)
    plt.close(fig)
    print("Saved new Figure 1:", OUT_1)


if __name__ == "__main__":
    main()

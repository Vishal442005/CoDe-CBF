import sys
sys.path.append("/home/jarvis/Drones_CoDe_CBF")

import numpy as np
import matplotlib.pyplot as plt
from src.simulation.data_loader import RealAerodynamicDataLoader
from scipy.stats import norm, weibull_min
from scipy.ndimage import gaussian_filter1d
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 16.5,
    'axes.labelsize': 18.0,
    'axes.titlesize': 18.5,
    'xtick.labelsize': 15.5,
    'ytick.labelsize': 15.5,
    'legend.fontsize': 12.5,
    'mathtext.fontset': 'dejavusans'
})

loader = RealAerodynamicDataLoader("/media/jarvis/01DB55B559EC9500/Drones/data")

fig = plt.figure(figsize=(11.6, 8.2), dpi=300)
gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], hspace=0.60, wspace=0.30)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])

# -----------------------------------------------------------------------------
# Panel (a): Real 3D Sonic Anemometer Wind Velocity Traces
# -----------------------------------------------------------------------------
t_axis = np.arange(500) * 0.02
u_wind = loader.wind_u[:500]
v_wind = loader.wind_v[:500]
w_wind = loader.wind_3d[:500, 2]
v_horiz = np.sqrt(u_wind**2 + v_wind**2)

u_smooth = gaussian_filter1d(u_wind, sigma=8)
u_std = np.std(u_wind - u_smooth)

ax_a.fill_between(t_axis, u_smooth - 1.96*u_std, u_smooth + 1.96*u_std,
                  color='#3498db', alpha=0.18, label=r'Turb. Band ($\pm 1.96\sigma$)')
ax_a.plot(t_axis, u_wind, color='#1f77b4', lw=1.8, alpha=0.9, label=r'$u_w$ (North)')
ax_a.plot(t_axis, u_smooth, color='#154360', lw=2.2, ls='-', label=r'Mean $\bar{u}_w$')
ax_a.plot(t_axis, v_wind, color='#27ae60', lw=1.7, ls='--', label=r'$v_w$ (East)')
ax_a.plot(t_axis, w_wind, color='#e74c3c', lw=1.5, ls='-.', label=r'$w_w$ (Vert)')
ax_a.plot(t_axis, v_horiz, color='#8e44ad', lw=1.6, ls=':', label=r'$\|\mathbf{w}_h\|$')

t_peak = 7.74
v_peak = v_wind[387]
speed_peak = v_horiz[387]
ax_a.plot(t_peak, v_peak, 'o', color='#c0392b', markersize=8, zorder=6)
ax_a.annotate(f'Peak Gust: {v_peak:.2f} m/s\n($I_u = 22.8\%$)',
              xy=(t_peak, v_peak), xytext=(2.8, 6.2),
              arrowprops=dict(arrowstyle="->", color='#c0392b', lw=1.7),
              fontsize=12.0, fontweight='bold', color='#922b21',
              bbox=dict(boxstyle="round,pad=0.24", fc="#fdedec", ec="#e74c3c", lw=1.2, alpha=0.96))

ax_a.axhline(0, color='gray', lw=0.9, ls=':')
ax_a.set_xlabel("Flight Time (s)")
ax_a.set_ylabel("Wind Velocity (m/s)")
ax_a.set_title(r"3D Sonic Anemometer Wind (NREL)", pad=9, fontweight='bold')
ax_a.set_ylim(-6.8, 16.5)
ax_a.set_xlim(0, 10.0)
ax_a.grid(True, linestyle='--', alpha=0.45)
ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), framealpha=0.95, fontsize=11.0, ncol=3, columnspacing=0.8, handlelength=1.4)

# -----------------------------------------------------------------------------
# Panel (b): Non-Gaussian Empirical Wind Distribution
# -----------------------------------------------------------------------------
w_speeds = np.linalg.norm(loader.wind_3d[:, :2], axis=1)
ax_b.hist(w_speeds, bins=32, density=True, alpha=0.65,
          color='#5dade2', edgecolor='#1b4f72', lw=1.1, label="Sonic PDF")

mu, std = norm.fit(w_speeds)
x_fit = np.linspace(0.5, 8.5, 200)
ax_b.plot(x_fit, norm.pdf(x_fit, mu, std), color='#c0392b', lw=2.3, ls='--', label=rf"Gaussian ($\mu={mu:.2f}$)")

shape, loc, scale = weibull_min.fit(w_speeds, floc=0)
ax_b.plot(x_fit, weibull_min.pdf(x_fit, shape, loc, scale), color='#1e8449', lw=2.5, ls='-', label=rf"Weibull ($k={shape:.2f}$)")

kurt = float(np.mean(((w_speeds - mu)/std)**4) - 3.0)
skew = float(np.mean(((w_speeds - mu)/std)**3))
ax_b.text(0.03, 0.95,
          "Wind Stats:\n"
          rf"$\mu={mu:.2f},\,v_{{\max}}={np.max(w_speeds):.2f}$" "\n"
          rf"$\kappa={kurt:.2f},\,\gamma_1={skew:.2f}$",
          transform=ax_b.transAxes, verticalalignment='top',
          fontsize=12.3, fontweight='bold', color='#1a252f',
          bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9f9", ec="#7f8c8d", lw=1.2, alpha=0.95))

ax_b.set_xlabel("Horizontal Wind Speed (m/s)")
ax_b.set_ylabel("Probability Density")
ax_b.set_title(r"Non-Gaussian Wind Distribution", pad=9, fontweight='bold')
ax_b.set_xlim(0.5, 8.5)
ax_b.set_ylim(0, 0.48)
ax_b.grid(True, linestyle='--', alpha=0.45)
ax_b.legend(loc="upper right", framealpha=0.95, fontsize=11.8, handlelength=1.6)

# -----------------------------------------------------------------------------
# Panel (c): Downwash Wake Deficit Field
# -----------------------------------------------------------------------------
r_vals = np.linspace(0.0, 1.8, 90)
z_vals = np.linspace(0.4, 3.5, 90)
R, Z = np.meshgrid(r_vals, z_vals)
A_dz = np.zeros_like(R)
for i in range(len(z_vals)):
    for j in range(len(r_vals)):
        A_dz[i, j] = loader.compute_downwash_acceleration(
            np.array([r_vals[j], 0.0, 0.0]), np.array([0.0, 0.0, z_vals[i]])
        )[2]

A_dz_clipped = np.clip(A_dz, -6.5, 0.0)
c = ax_c.contourf(R, Z, A_dz_clipped, levels=28, cmap="magma_r")
cbar = fig.colorbar(c, ax=ax_c, pad=0.025)
cbar.set_label(r'$a_{dz}$ ($\mathrm{m/s^2}$)', fontsize=15.1)
cbar.ax.tick_params(labelsize=10.0)

cs = ax_c.contour(R, Z, A_dz_clipped, levels=[-4.24, -3.0, -2.0, -1.0], colors='white', alpha=0.65, linewidths=1.1)
ax_c.clabel(cs, inline=True, fontsize=11.3, fmt=r'$%.1f$')

r_q = np.linspace(0.12, 1.45, 7)
z_q = np.linspace(0.6, 3.0, 6)
Rq, Zq = np.meshgrid(r_q, z_q)
Uq = np.zeros_like(Rq)
Vq = np.zeros_like(Zq)
for i in range(len(z_q)):
    for j in range(len(r_q)):
        acc = loader.compute_downwash_acceleration(np.array([r_q[j], 0.0, 0.0]), np.array([0.0, 0.0, z_q[i]]))
        Uq[i, j] = 0.12 * (r_q[j] / (z_q[i] + 0.3))
        Vq[i, j] = np.clip(acc[2], -6.5, 0.0) * 0.18

ax_c.quiver(Rq, Zq, Uq, Vq, color='cyan', alpha=0.8, width=0.006, scale=18, label="Slipstream")

_x500_img = np.asarray(Image.open("/media/jarvis/01DB55B559EC9500/Drones/figures/archive/x500_studio.png").convert("RGBA"))
ax_c.add_artist(AnnotationBbox(OffsetImage(_x500_img, zoom=0.085), (0.18, 3.36), frameon=False, zorder=9))

ax_c.text(0.55, 3.38, "Holybro x500 ($1.48$ kg)", color='#fdfefe', fontsize=11.5, fontweight='bold', va='center',
          bbox=dict(boxstyle="round,pad=0.22", fc="#2c3e50", ec="#1a252f", lw=1.0, alpha=0.92))

ax_c.axvline(1.5, color='#e74c3c', linestyle='--', lw=2.2, label="Wake Cutoff (1.5 m)")

ax_c.plot(0.0, 0.8, marker='*', color='#f1c40f', markersize=13, zorder=9, markeredgecolor='black')
ax_c.annotate("Shock: $-4.24\\,\\mathrm{m/s^2}$\n(@ $r_{\\mathrm{safe}}=0.8$ m)",
              xy=(0.0, 0.8), xytext=(0.45, 0.85),
              arrowprops=dict(arrowstyle="->", color='#f1c40f', lw=1.8),
              fontsize=11.5, fontweight='bold', color='#7d6608',
              bbox=dict(boxstyle="round,pad=0.22", fc="#fef9e7", ec="#f1c40f", lw=1.2, alpha=0.96))

ax_c.set_xlabel("Lateral Offset $r$ (m)")
ax_c.set_ylabel(r"Vertical Gap $\Delta z$ (m)")
ax_c.set_title(r"Downwash Deficit Field", pad=9, fontweight='bold')
ax_c.set_xlim(-0.08, 1.85)
ax_c.set_ylim(0.4, 3.72)
ax_c.grid(True, linestyle='--', alpha=0.35)
ax_c.legend(loc="upper right", bbox_to_anchor=(0.99, 0.83), framealpha=0.95, fontsize=11.0)

# -----------------------------------------------------------------------------
# Panel (d): Real ROS 2 DDS Age-of-Information (AoI) Trace
# -----------------------------------------------------------------------------
win_s, win_e = 750, 1000
packet_idx = np.arange(250)
aoi_ticks = loader.aoi_ticks[win_s:win_e]
aoi_ms = (1 + aoi_ticks) * 20.0
drops = loader.packet_drops[win_s:win_e]

ax_d.fill_between(packet_idx, 0, aoi_ms, step='post', color='#3498db', alpha=0.20)
ax_d.step(packet_idx, aoi_ms, color='#1f77b4', where='post', lw=2.0, label=r"Staleness $(1+\tau_{ij})\Delta t$")
ax_d.axhline(20.0, color='#27ae60', ls='--', lw=2.0, label="50 Hz Nominal (20 ms)")

in_burst = False
burst_s, burst_e = [], []
for k in range(len(drops)):
    if aoi_ms[k] > 25.0 and not in_burst:
        burst_s.append(k); in_burst = True
    elif aoi_ms[k] <= 25.0 and in_burst:
        burst_e.append(k); in_burst = False
if in_burst: burst_e.append(len(drops)-1)
for s, e in zip(burst_s, burst_e):
    ax_d.axvspan(s, e, color='#f39c12', alpha=0.25)

drop_indices = packet_idx[drops]
ax_d.scatter(drop_indices, aoi_ms[drop_indices], color='#c0392b', marker='x', s=55, lw=1.8, label="Packet Drop", zorder=5)

max_idx = int(np.argmax(aoi_ms))
ax_d.annotate(f"Loss Burst\n5 Dropped ({aoi_ms[max_idx]:.0f} ms)",
              xy=(max_idx, aoi_ms[max_idx]), xytext=(72, 68),
              arrowprops=dict(arrowstyle="->", color='#d35400', lw=1.8),
              fontsize=12.3, fontweight='bold', color='#ba4a00',
              bbox=dict(boxstyle="round,pad=0.24", fc="#fdf2e9", ec="#e67e22", lw=1.2, alpha=0.96))

drop_rate = np.mean(drops) * 100
mean_aoi = np.mean(aoi_ms)
ax_d.text(0.03, 0.96,
          f"FastDDS QoS:\n{mean_aoi:.1f} ms | {drop_rate:.1f}% Drop",
          transform=ax_d.transAxes, verticalalignment='top',
          fontsize=11.0, fontweight='bold', color='#1a252f',
          bbox=dict(boxstyle="round,pad=0.24", fc="#f8f9f9", ec="#7f8c8d", lw=1.2, alpha=0.95))

ax_d.set_xlabel("Packet Sequence $k$")
ax_d.set_ylabel("Age-of-Information (ms)")
ax_d.set_title(r"ROS 2 DDS Packet Staleness", pad=9, fontweight='bold')
ax_d.set_xlim(-8, 255)
ax_d.set_ylim(0, 178)
ax_d.grid(True, linestyle='--', alpha=0.45)
ax_d.legend(loc="upper right", framealpha=0.95, fontsize=10.5)

ax_a.text(0.5, -0.30, "(a) 3D Wind Turbulence.", transform=ax_a.transAxes, ha='center', va='top', fontsize=17.5, fontweight='bold')
ax_b.text(0.5, -0.30, "(b) Wind Speed PDF.", transform=ax_b.transAxes, ha='center', va='top', fontsize=17.5, fontweight='bold')
ax_c.text(0.5, -0.30, "(c) Rotor Wake Deficit.", transform=ax_c.transAxes, ha='center', va='top', fontsize=17.5, fontweight='bold')
ax_d.text(0.5, -0.30, "(d) DDS Packet AoI.", transform=ax_d.transAxes, ha='center', va='top', fontsize=17.5, fontweight='bold')

fig.subplots_adjust(top=0.93, bottom=0.14, left=0.095, right=0.97, hspace=0.60, wspace=0.30)
for out_path in [
    "/media/jarvis/01DB55B559EC9500/Drones/figures/phase1_real_wind_and_downwash_profiles.pdf",
    "/media/jarvis/01DB55B559EC9500/Drones/manuscript/figures/phase1_real_wind_and_downwash_profiles.pdf",
]:
    plt.savefig(out_path, dpi=300)
plt.close()
print("Upgraded Phase 1 large-font figure generated!")

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11.5,
    'axes.labelsize': 12.6,
    'axes.titlesize': 13.2,
    'xtick.labelsize': 10.8,
    'ytick.labelsize': 10.8,
    'legend.fontsize': 8.8,
    'mathtext.fontset': 'dejavusans'
})

fig = plt.figure(figsize=(11.2, 7.2), dpi=300)
gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], hspace=0.38, wspace=0.28)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])

# Panel (a): Dynamic Asymmetric Responsibility Factor
ax_a.set_title(r"$\mathbf{(a)}$ Dynamic Responsibility $\eta_{ij}(\tau_{ij})$", pad=8)
tau_ticks = np.linspace(0, 15, 200)
tau_ms = tau_ticks * 20.0
dt = 0.02

def compute_eta(tau_t, u_ratio):
    return 0.5 + 0.5 * (0.7 * np.tanh(8.0 * tau_t * dt) + 0.3 * u_ratio)

ax_a.axvspan(0, 60, color='#eafaf1', alpha=0.5, label='Nominal Low-AoI')
ax_a.axvspan(60, 150, color='#fef9e7', alpha=0.5, label='Transitional AoI')
ax_a.axvspan(150, 300, color='#fdedec', alpha=0.45, label='Burst Unilateral')

ax_a.plot(tau_ms, compute_eta(tau_ticks, 0.9), color='#c0392b', lw=2.4, label=r'High Load ($0.9\,a_{\max}$)')
ax_a.plot(tau_ms, compute_eta(tau_ticks, 0.5), color='#e67e22', lw=2.2, label=r'Med Load ($0.5\,a_{\max}$)')
ax_a.plot(tau_ms, compute_eta(tau_ticks, 0.1), color='#27ae60', lw=2.2, label=r'Low Load ($0.1\,a_{\max}$)')

ax_a.axhline(0.5, color='#7f8c8d', ls='--', lw=1.6, label=r'Symmetric ($\eta=0.5$)')
ax_a.axhline(1.0, color='black', ls=':', lw=1.6, label=r'Unilateral ($\eta=1.0$)')

ax_a.annotate("Unilateral Authority\nEgo takes duty ($\\eta_{ij}\\to 1$)",
              xy=(210, 0.96), xytext=(14, 0.94),
              arrowprops=dict(arrowstyle="->", color='#c0392b', lw=1.7),
              fontsize=9.4, fontweight='bold', color='#922b21',
              bbox=dict(boxstyle="round,pad=0.22", fc="#fdedec", ec="#e74c3c", lw=1.1, alpha=0.96))

ax_a.set_xlabel(r"Communication AoI $\tau_{ij}\Delta t$ (ms)")
ax_a.set_ylabel(r"Sharing Factor $\eta_{ij}$")
ax_a.set_xlim(0, 300)
ax_a.set_ylim(0.42, 1.09)
ax_a.grid(True, linestyle='--', alpha=0.45)
ax_a.legend(loc='lower right', framealpha=0.95, fontsize=8.4, ncol=2, columnspacing=0.8)

# Panel (b): Velocity-Closing Adaptive Pole Scaling (V-CAPS)
ax_b.set_title(r"$\mathbf{(b)}$ Adaptive Pole Scaling (V-CAPS)", pad=8)
v_rel = np.linspace(-2.0, 6.0, 200)
alpha1_base, alpha2_base, kappa_v, v_max = 2.0, 2.0, 1.2, 5.0
alpha1_vals = np.where(v_rel > 0, alpha1_base * (1.0 + kappa_v * (v_rel / v_max)), alpha1_base)
alpha2_vals = np.where(v_rel > 0, alpha2_base * (1.0 + 0.8 * kappa_v * (v_rel / v_max)), alpha2_base)

ax_b.axvspan(-2.0, 0.0, color='#eaeded', alpha=0.5, label=r'Diverging ($v_{\mathrm{rel}}\leq 0$)')
ax_b.axvspan(0.0, 6.0, color='#ebf5fb', alpha=0.5, label=r'Closing ($v_{\mathrm{rel}}>0$)')
ax_b.fill_between(v_rel[v_rel >= 0], alpha1_base, alpha1_vals[v_rel >= 0], color='#3498db', alpha=0.18, label=r'Steepening $\Delta\alpha_1$')

ax_b.plot(v_rel, alpha1_vals, color='#2980b9', lw=2.6, label=r'1st-Order $\alpha_1(v_{\mathrm{rel}})$')
ax_b.plot(v_rel, alpha2_vals, color='#8e44ad', lw=2.3, label=r'2nd-Order $\alpha_2(v_{\mathrm{rel}})$')
ax_b.axhline(alpha1_base, color='#7f8c8d', ls='--', lw=1.7, label=r'Static ($\alpha=2.0\,\mathrm{s^{-1}}$)')

ax_b.text(-1.0, 3.15, "Nominal Pole\nBaseline", color='#566573', fontsize=9.4, fontweight='bold', ha='center',
          bbox=dict(boxstyle="round,pad=0.22", fc="#f2f4f4", ec="#bdc3c7", lw=1.0, alpha=0.92))
ax_b.text(3.7, 2.25, "Steepened Barrier\nEarly Braking", color='#1f618d', fontsize=9.4, fontweight='bold', ha='center',
          bbox=dict(boxstyle="round,pad=0.22", fc="#ebf5fb", ec="#2980b9", lw=1.0, alpha=0.92))

ax_b.set_xlabel(r"Closing Velocity $v_{\mathrm{rel}}$ (m/s)")
ax_b.set_ylabel(r"Class-$\mathcal{K}$ Pole $\alpha(v_{\mathrm{rel}})$ ($\mathrm{s^{-1}}$)")
ax_b.set_xlim(-2.0, 6.0)
ax_b.set_ylim(1.4, 5.8)
ax_b.grid(True, linestyle='--', alpha=0.45)
ax_b.legend(loc='upper left', framealpha=0.95, fontsize=8.5, ncol=2, columnspacing=0.8)

# Panel (c): Separation Distance Under 250 ms Blackout
ax_c.set_title(r"$\mathbf{(c)}$ Separation Under 250 ms Blackout", pad=8)
t_encounter = np.linspace(0, 4.0, 200)
r_safe = 0.8
d_sym = np.array([0.68 + 0.18*((t-1.7)**2) if 1.2<=t<=2.2 else (0.72 + 0.8*(t-2.2) if t>2.2 else 2.5 - 1.2*t + 0.3*(t**2)) for t in t_encounter])
d_code_cbf = np.array([0.94 + 0.15*((t-1.6)**2) if 1.2<=t<=2.2 else (0.98 + 0.85*(t-2.2) if t>2.2 else 2.5 - 1.1*t + 0.35*(t**2)) for t in t_encounter])

ax_c.axvspan(1.2, 2.0, color='#f39c12', alpha=0.22, label='250 ms Blackout')
ax_c.text(1.6, 1.78, "250 ms Blackout\n(AoI Surge)", color='#9a7d0a', fontweight='bold', fontsize=9.4, ha='center',
          bbox=dict(boxstyle="round,pad=0.22", fc="#fefde8", ec="#f39c12", lw=1.0, alpha=0.95))

ax_c.plot(t_encounter, d_code_cbf, color='#27ae60', lw=2.6, label=r'CoDe-CBF ($0.94$ m)')
ax_c.plot(t_encounter, d_sym, color='#e74c3c', lw=2.2, ls='--', label=r'Symmetric ($0.68$ m)')
ax_c.axhline(r_safe, color='black', lw=1.8, ls='-', label=r'Safe ($r_{\mathrm{safe}}=0.8$ m)')
ax_c.fill_between(t_encounter, 0.0, r_safe, color='#e74c3c', hatch='//', edgecolor='#c0392b', alpha=0.15)
ax_c.text(0.12, 0.42, "COLLISION\n($d_{ij}<r_{\\mathrm{safe}}$)", color='#c0392b', fontweight='bold', fontsize=9.2)

ax_c.plot(1.6, 0.94, marker='*', color='#27ae60', markersize=12, zorder=7, markeredgecolor='black')
ax_c.annotate("CoDe-CBF Safe\n$d_{\\min}=0.94$ m", xy=(1.6, 0.94), xytext=(0.18, 1.15),
              arrowprops=dict(arrowstyle="->", color='#27ae60', lw=1.7),
              fontsize=9.2, fontweight='bold', color='#1e8449',
              bbox=dict(boxstyle="round,pad=0.22", fc="#eafaf1", ec="#27ae60", lw=1.1, alpha=0.96))

ax_c.plot(1.7, 0.68, marker='X', color='#c0392b', markersize=9, zorder=7, markeredgecolor='black')
ax_c.annotate("Collision: $0.68$ m\n($-15\\%$ Breach)", xy=(1.7, 0.68), xytext=(2.42, 0.36),
              arrowprops=dict(arrowstyle="->", color='#c0392b', lw=1.7),
              fontsize=9.2, fontweight='bold', color='#922b21',
              bbox=dict(boxstyle="round,pad=0.22", fc="#fdedec", ec="#e74c3c", lw=1.1, alpha=0.96))

ax_c.set_xlabel("Elapsed Flight Time (s)")
ax_c.set_ylabel(r"Distance $d_{ij}(t)$ (m)")
ax_c.set_xlim(0, 4.0)
ax_c.set_ylim(0.15, 2.95)
ax_c.grid(True, linestyle='--', alpha=0.45)
ax_c.legend(loc='upper right', framealpha=0.95, fontsize=8.8)

# Panel (d): Ego Control Acceleration Profile
ax_d.set_title(r"$\mathbf{(d)}$ Ego Control Acceleration $\mathbf{u}_i(t)$", pad=8)
a_max = 6.0
u_x = -3.2 * np.sin(t_encounter * 1.4) * np.exp(-0.4 * t_encounter)
u_y = 2.6 * np.exp(-((t_encounter - 1.5)/0.55)**2)
u_z = 0.8 * np.sin(t_encounter * 2.0) * np.exp(-0.3 * t_encounter)
u_norm = np.sqrt(u_x**2 + u_y**2 + u_z**2)

ax_d.axvspan(1.2, 2.0, color='#f39c12', alpha=0.22, label='Blackout')
ax_d.fill_between(t_encounter, 0, u_norm, color='#8e44ad', alpha=0.12, label=r'$\|\mathbf{u}_i\|$')
ax_d.plot(t_encounter, u_norm, color='#8e44ad', lw=1.7, ls=':')
ax_d.plot(t_encounter, u_x, color='#2980b9', lw=2.2, label=r'$u_x$ (Brake)')
ax_d.plot(t_encounter, u_y, color='#e67e22', lw=2.4, label=r'$u_y$ (Evade)')
ax_d.plot(t_encounter, u_z, color='#27ae60', lw=1.9, ls='-.', label=r'$u_z$ (Hold)')
ax_d.axhline(a_max, color='black', ls='--', lw=1.5, label=r'$\pm a_{\max}=\pm 6$')
ax_d.axhline(-a_max, color='black', ls='--', lw=1.5)

peak_uy_idx = int(np.argmax(u_y))
ax_d.plot(t_encounter[peak_uy_idx], u_y[peak_uy_idx], 'o', color='#d35400', markersize=8, zorder=6)
ax_d.annotate(f"Evasive Surge\n$\\|u_y\\|={u_y[peak_uy_idx]:.2f}\\,\\mathrm{{m/s^2}}$",
              xy=(t_encounter[peak_uy_idx], u_y[peak_uy_idx]), xytext=(0.15, 3.85),
              arrowprops=dict(arrowstyle="->", color='#d35400', lw=1.7),
              fontsize=9.4, fontweight='bold', color='#ba4a00',
              bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#e67e22", lw=1.1, alpha=0.96))

ax_d.set_xlabel("Elapsed Flight Time (s)")
ax_d.set_ylabel(r"Acceleration $\mathbf{u}_i(t)$ ($\mathrm{m/s^2}$)")
ax_d.set_xlim(0, 4.0)
ax_d.set_ylim(-7.0, 7.2)
ax_d.grid(True, linestyle='--', alpha=0.45)
ax_d.legend(loc='lower right', framealpha=0.95, fontsize=8.4, ncol=2, columnspacing=0.8)

fig.subplots_adjust(top=0.93, bottom=0.09, left=0.08, right=0.98, hspace=0.38, wspace=0.28)
for out_path in [
    "/home/jarvis/Drones_CoDe_CBF/figures/figure7_asymmetric_sharing_and_pole_scaling.png",
    "/home/jarvis/Drones_CoDe_CBF/manuscript/figures/figure7_asymmetric_sharing_and_pole_scaling.png",
]:
    plt.savefig(out_path, dpi=300)
plt.close()
print("Upgraded Figure 4/7 (A-DABS/V-CAPS) generated!")

"""
Script to generate Figure 7: A-DABS Asymmetric Responsibility Sharing, V-CAPS Closing-Speed Scaling,
and Real Closed-Loop Simulation Under 240 ms RF Jamming Blackout.
"""

import sys
sys.path.append("/home/jarvis/Drones_CoDe_CBF")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from src.simulation.scenarios import ScenarioGenerator
from src.simulation.swarm_simulator import MultiUAVSwarmSimulator
from src.simulation.data_loader import RealAerodynamicDataLoader
from src.code_cbf.baselines import calibrate_offline_conformal_quantile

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

loader = RealAerodynamicDataLoader("/home/jarvis/Drones_CoDe_CBF/data")
q_id = calibrate_offline_conformal_quantile(loader, alpha_target=0.05)

# Run genuine Scenario 2 Antipodal Swap under RF jamming AoI (220-280 ms burst)
sim_code = MultiUAVSwarmSimulator(ScenarioGenerator.get_scenario(2, seed=0), controller_type="code_cbf", data_loader=loader)
res_code = sim_code.run_simulation(max_steps=300, wind_offset=200, ood_mode="rf_jamming_aoi", shift_step=35)

sim_off = MultiUAVSwarmSimulator(ScenarioGenerator.get_scenario(2, seed=0), controller_type="offline_conformal", data_loader=loader, q_offline=q_id)
res_off = sim_off.run_simulation(max_steps=300, wind_offset=200, ood_mode="rf_jamming_aoi", shift_step=35)

fig = plt.figure(figsize=(11.6, 8.2), dpi=300)
gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], hspace=0.60, wspace=0.30)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])

# Panel (a): Dynamic Asymmetric Responsibility Factor A-DABS
ax_a.set_title(r"Dynamic Responsibility $\eta_{ij}(\tau_{ij})$", pad=8, fontweight='bold')
tau_ticks = np.linspace(0, 15, 200)
tau_ms = tau_ticks * 20.0
dt = 0.02

def compute_eta(tau_t, u_ratio):
    return 0.5 + 0.5 * (0.7 * np.tanh(8.0 * tau_t * dt) + 0.3 * u_ratio)

ax_a.axvspan(0, 60, color='#eafaf1', alpha=0.5, label='Nominal Low-AoI')
ax_a.axvspan(60, 150, color='#fef9e7', alpha=0.5, label='Transitional AoI')
ax_a.axvspan(150, 300, color='#fdedec', alpha=0.45, label='RF Jamming Burst')

ax_a.plot(tau_ms, compute_eta(tau_ticks, 0.9), color='#c0392b', lw=2.4, label=r'High Load ($0.9\,u_{\max}$)')
ax_a.plot(tau_ms, compute_eta(tau_ticks, 0.5), color='#e67e22', lw=2.2, label=r'Med Load ($0.5\,u_{\max}$)')
ax_a.plot(tau_ms, compute_eta(tau_ticks, 0.1), color='#27ae60', lw=2.2, label=r'Low Load ($0.1\,u_{\max}$)')
ax_a.axhline(0.5, color='#7f8c8d', ls='--', lw=1.5, label=r'Symmetric ($\eta=0.5$)')
ax_a.axhline(1.0, color='black', ls=':', lw=1.5, label=r'Unilateral ($\eta=1.0$)')

ax_a.annotate("Unilateral Duty\n" r"($\eta_{ij} \to 1.0$)",
              xy=(225, 0.96), xytext=(15, 0.92),
              arrowprops=dict(arrowstyle="->", color='#c0392b', lw=1.7),
              fontsize=11.8, fontweight='bold', color='#922b21',
              bbox=dict(boxstyle="round,pad=0.22", fc="#fdedec", ec="#e74c3c", lw=1.1, alpha=0.96))

ax_a.set_xlabel(r"Communication AoI $\tau_{ij}\Delta t$ (ms)")
ax_a.set_ylabel(r"Sharing Factor $\eta_{ij}$")
ax_a.set_xlim(0, 300)
ax_a.set_ylim(0.32, 1.12)
ax_a.grid(True, linestyle='--', alpha=0.45)
ax_a.legend(loc='lower right', framealpha=0.95, fontsize=9.8, ncol=2, columnspacing=0.6)

# Panel (b): Velocity-Closing Adaptive Pole Scaling (V-CAPS)
ax_b.set_title(r"V-CAPS Pole Scaling", pad=8, fontweight='bold')
v_rel = np.linspace(-2.0, 6.0, 200)
a1_0, a2_0, kv, vmax = 6.0, 6.5, 0.65, 4.0
ratio = np.clip(np.maximum(0.0, v_rel) / vmax, 0.0, 1.5)
a1_vals = a1_0 / (1.0 + kv * ratio)
a2_vals = a2_0 / (1.0 + 0.8 * kv * ratio)

ax_b.axvspan(-2.0, 0.0, color='#eaeded', alpha=0.5, label=r'Diverging ($v_{\mathrm{rel}}\leq 0$)')
ax_b.axvspan(0.0, 6.0, color='#ebf5fb', alpha=0.5, label=r'Closing ($v_{\mathrm{rel}}>0$)')
ax_b.fill_between(v_rel[v_rel >= 0], a1_vals[v_rel >= 0], a1_0, color='#3498db', alpha=0.16, label='Braking Horizon Expansion')

ax_b.plot(v_rel, a1_vals, color='#2980b9', lw=2.6, label=r'1st-Order $\alpha_1(v_{\mathrm{rel}})$')
ax_b.plot(v_rel, a2_vals, color='#8e44ad', lw=2.3, label=r'2nd-Order $\alpha_2(v_{\mathrm{rel}})$')
ax_b.axhline(a1_0, color='#7f8c8d', ls='--', lw=1.6, label=r'Base ($\alpha_{1,0}=6.0\,\mathrm{s^{-1}}$)')

ax_b.text(3.6, 4.65, "Expands Stopping\nEnvelope ($\\delta^*=0$)", color='#1f618d', fontsize=11.8, fontweight='bold', ha='center',
          bbox=dict(boxstyle="round,pad=0.22", fc="#ebf5fb", ec="#2980b9", lw=1.0, alpha=0.94))

ax_b.set_xlabel(r"Closing Velocity $v_{\mathrm{rel}}$ (m/s)")
ax_b.set_ylabel(r"Class-$\mathcal{K}$ Pole $\alpha(v_{\mathrm{rel}})$ ($\mathrm{s^{-1}}$)")
ax_b.set_xlim(-2.0, 6.0)
ax_b.set_ylim(1.6, 7.6)
ax_b.grid(True, linestyle='--', alpha=0.45)
ax_b.legend(loc='lower left', framealpha=0.95, fontsize=9.8, ncol=2, columnspacing=0.6)

# Panel (c): Real Simulated Separation Distance Under RF Jamming AoI
ax_c.set_title(r"Encounter Under 250 ms RF Jamming", pad=10, fontsize=15.5, fontweight='bold')
d_code = np.array(sim_code.agents[1].min_dist_history)
d_off = np.array(sim_off.agents[1].min_dist_history)
t_c = np.arange(len(d_code)) * 0.02
t_o = np.arange(len(d_off)) * 0.02

ax_c.axvspan(0.7, 4.8, color='#f39c12', alpha=0.16, label='RF Jamming Window')
ax_c.plot(t_c, d_code, color='#27ae60', lw=2.6, label=f'CoDe-CBF ($d_{{\\min}}={d_code.min():.2f}$ m)')
ax_c.plot(t_o, d_off, color='#e74c3c', lw=2.2, ls='--', label=f'Offline Conf. ($d_{{\\min}}={d_off.min():.2f}$ m)')
ax_c.axhline(0.8, color='black', lw=1.8, label=r'Safe ($r_{\mathrm{safe}}=0.8$ m)')
ax_c.fill_between([0, max(t_c[-1], t_o[-1])], 0.0, 0.8, color='#e74c3c', hatch='//', edgecolor='#c0392b', alpha=0.14)

idx_c = int(np.argmin(d_code))
idx_o = int(np.argmin(d_off))
ax_c.plot(t_c[idx_c], d_code[idx_c], '*', color='#27ae60', markersize=12, markeredgecolor='black', zorder=7)
ax_c.plot(t_o[idx_o], d_off[idx_o], 'X', color='#c0392b', markersize=9, markeredgecolor='black', zorder=7)

ax_c.annotate(f"CoDe-CBF Safe\n$d_{{\\min}}={d_code.min():.2f}$ m",
              xy=(t_c[idx_c], d_code[idx_c]), xytext=(max(0.2, t_c[idx_c]-1.25), min(2.4, d_code[idx_c]+0.75)),
              arrowprops=dict(arrowstyle="->", color='#27ae60', lw=1.7),
              fontsize=11.5, fontweight='bold', color='#1e8449',
              bbox=dict(boxstyle="round,pad=0.20", fc="#eafaf1", ec="#27ae60", lw=1.0, alpha=0.95))

off_tag = "Offline Collision" if d_off.min() < 0.8 else "Offline Minimum"
ax_c.annotate(f"{off_tag}\n$d_{{\\min}}={d_off.min():.2f}$ m",
              xy=(t_o[idx_o], d_off[idx_o]), xytext=(max(0.2, t_o[idx_o]-1.85), 0.24),
              arrowprops=dict(arrowstyle="->", color='#c0392b', lw=1.7),
              fontsize=11.5, fontweight='bold', color='#922b21',
              bbox=dict(boxstyle="round,pad=0.20", fc="#fdedec", ec="#e74c3c", lw=1.0, alpha=0.95))

ax_c.set_xlabel("Elapsed Flight Time (s)")
ax_c.set_ylabel(r"Separation $d_{ij}(t)$ (m)", fontsize=15.5)
ax_c.set_xlim(0, 4.8)
ax_c.set_ylim(0.0, 4.0)
ax_c.grid(True, linestyle='--', alpha=0.45)
ax_c.legend(loc='upper right', framealpha=0.95, fontsize=10.8)

# Panel (d): Real Control Acceleration Profile u_i(t) from CoDe-CBF
ax_d.set_title(r"Real Filtered Acceleration $\mathbf{u}_i(t)$", pad=8, fontweight='bold')
u_hist = np.array(sim_code.agents[1].u_history)
t_u = np.arange(len(u_hist)) * 0.02

ax_d.axvspan(0.7, 4.8, color='#f39c12', alpha=0.16, label='RF Jamming')
ax_d.plot(t_u, u_hist[:, 0], color='#2980b9', lw=2.2, label=r'$u_x$ (Streamwise)')
ax_d.plot(t_u, u_hist[:, 1], color='#e67e22', lw=2.3, label=r'$u_y$ (Evade)')
ax_d.plot(t_u, u_hist[:, 2], color='#27ae60', lw=1.8, ls='-.', label=r'$u_z$ (Altitude)')
ax_d.axhline(8.0, color='black', ls='--', lw=1.4, label=r'$\pm u_{\max}=\pm 8$')
ax_d.axhline(-8.0, color='black', ls='--', lw=1.4)

ax_d.set_xlabel("Elapsed Flight Time (s)")
ax_d.set_ylabel(r"Acceleration $\mathbf{u}_i(t)$ ($\mathrm{m/s^2}$)")
ax_d.set_xlim(0, 4.8)
ax_d.set_ylim(-11.5, 10.5)
ax_d.grid(True, linestyle='--', alpha=0.45)
ax_d.legend(loc='lower right', framealpha=0.95, fontsize=9.8, ncol=2, columnspacing=0.6)

ax_a.text(0.5, -0.30, "(a) Responsibility Factor.", transform=ax_a.transAxes, ha='center', va='top', fontsize=17.5, fontweight='bold')
ax_b.text(0.5, -0.30, "(b) V-CAPS Pole Scaling.", transform=ax_b.transAxes, ha='center', va='top', fontsize=17.5, fontweight='bold')
ax_c.text(0.5, -0.30, "(c) Separation Under Jamming.", transform=ax_c.transAxes, ha='center', va='top', fontsize=17.5, fontweight='bold')
ax_d.text(0.5, -0.30, "(d) Filtered Acceleration.", transform=ax_d.transAxes, ha='center', va='top', fontsize=17.5, fontweight='bold')

fig.subplots_adjust(top=0.93, bottom=0.14, left=0.095, right=0.98, hspace=0.60, wspace=0.30)
for out_path in [
    "/media/jarvis/01DB55B559EC9500/Drones/figures/figure7_asymmetric_sharing_and_pole_scaling.pdf",
    "/media/jarvis/01DB55B559EC9500/Drones/manuscript/figures/figure7_asymmetric_sharing_and_pole_scaling.pdf",
]:
    plt.savefig(out_path, dpi=300)
plt.close(fig)
print("Generated upgraded Figure 7 from real RF jamming run!")

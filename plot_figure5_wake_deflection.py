import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle, Arc, Polygon
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 13.5,
    'axes.labelsize': 14.5,
    'axes.titlesize': 14.5,
    'xtick.labelsize': 12.0,
    'ytick.labelsize': 12.0,
    'legend.fontsize': 10.2,
    'mathtext.fontset': 'dejavusans'
})

fig = plt.figure(figsize=(11.6, 8.2), dpi=300)
gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.0], hspace=0.52, wspace=0.28)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])

r_safe = 0.8
kappa_z = 2.0
v_induced = 4.5
v_forward = 3.5

def draw_drone(ax, x, y, tilt_deg=0.0, scale=1.0, body_color='#2c3e50', arm_color='#34495e', rotor_color='#e74c3c'):
    rad = np.radians(tilt_deg)
    cos_t, sin_t = np.cos(rad), np.sin(rad)
    w_b, h_b = 0.32 * scale, 0.10 * scale
    body_pts = np.array([[-w_b/2, -h_b/2], [w_b/2, -h_b/2], [w_b/2, h_b/2], [-w_b/2, h_b/2]])
    R_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    body_rot = (R_mat @ body_pts.T).T + np.array([x, y])
    ax.add_patch(Polygon(body_rot, facecolor=body_color, edgecolor='#1a252f', lw=1.4, zorder=8))
    ax.add_patch(Circle((x - 0.02*sin_t, y + 0.02*cos_t), 0.06*scale, facecolor='#3498db', edgecolor='#1b4f72', lw=1.1, zorder=9))
    arm_len = 0.44 * scale
    for side in [-1, 1]:
        arm_x = side * arm_len * cos_t
        arm_y = side * arm_len * sin_t
        ax.plot([x, x + arm_x], [y, y + arm_y], color=arm_color, lw=3.0*scale, solid_capstyle='round', zorder=7)
        pod_center = np.array([x + arm_x, y + arm_y])
        ax.plot([pod_center[0] - 0.03*sin_t, pod_center[0] + 0.03*sin_t],
                [pod_center[1] + 0.03*cos_t, pod_center[1] - 0.03*cos_t], color='#1a252f', lw=2.0, zorder=8)
        ax.add_patch(Ellipse((pod_center[0], pod_center[1]), 0.28*scale, 0.07*scale, angle=tilt_deg,
                             facecolor=rotor_color, edgecolor='#922b21', lw=1.1, alpha=0.82, zorder=9))

# Panel (a): Hover Condition
ax_a.set_title(r"Hover: Static Wake ($\mathbf{v}_j = \mathbf{0}$)", pad=8, fontweight='bold')
ax_a.add_patch(Circle((0, 0), r_safe, fill=False, edgecolor='#7f8c8d', linestyle='--', lw=2.0, label=r'Isotropic ($r_{\mathrm{safe}}=0.8$ m)'))
ax_a.add_patch(Ellipse((0, 0), width=2*r_safe, height=2*kappa_z*r_safe, angle=0,
                       facecolor='#e74c3c', alpha=0.22, edgecolor='#c0392b', lw=2.2, label=r'Static ($\kappa_z=2.0$)'))

for x_pos in [-0.32, 0.0, 0.32]:
    ax_a.annotate('', xy=(x_pos, -1.45), xytext=(x_pos, -0.15),
                  arrowprops=dict(arrowstyle="-|>", color='#c0392b', lw=1.9, ls=':', mutation_scale=12))

ax_a.text(0.45, -1.05, "Downwash $\\mathbf{w}_{\\mathrm{down}}$\n($v_{\\mathrm{ind}}=4.5$ m/s)",
          color='#c0392b', fontsize=9.4, fontweight='bold', ha='left',
          bbox=dict(boxstyle="round,pad=0.20", fc="#fdfefe", ec="#e74c3c", lw=1.0, alpha=0.94))
draw_drone(ax_a, 0, 0, tilt_deg=0.0, scale=0.9)
ax_a.text(0.0, 0.28, "Lead UAV $j$", ha='center', va='bottom',
          fontsize=10.0, fontweight='bold', color='#1a252f',
          bbox=dict(boxstyle="round,pad=0.22", fc="#fdfefe", ec="#2c3e50", lw=1.1, alpha=0.95))

ax_a.set_xlim(-2.05, 2.05)
ax_a.set_ylim(-2.05, 1.85)
ax_a.set_xlabel(r"Lateral Offset $\Delta x_{ij}$ (m)")
ax_a.set_ylabel(r"Vertical Offset $\Delta z_{ij}$ (m)")
ax_a.grid(True, linestyle='--', alpha=0.45)
ax_a.legend(loc='upper right', framealpha=0.95, fontsize=8.8)
ax_a.set_aspect('equal')

# Panel (b): Dynamic Tilt-Aware Wake Deflection
theta_wake_rad = np.arctan2(v_forward, v_induced)
theta_wake_deg = np.degrees(theta_wake_rad)
ax_b.set_title(r"Forward Flight: Wake $\mathbf{E}_j(\mathbf{v}_j)$", pad=8, fontweight='bold')

ax_b.add_patch(Ellipse((0, 0), width=2*r_safe, height=2*kappa_z*r_safe, angle=0,
                       facecolor='none', edgecolor='#95a5a6', linestyle=':', lw=2.0, label='Static (Unaligned)'))
ax_b.add_patch(Ellipse((0, 0), width=2*r_safe, height=2*kappa_z*r_safe, angle=-theta_wake_deg,
                       facecolor='#27ae60', alpha=0.25, edgecolor='#1e8449', lw=2.4, label=r'Dynamic $\mathbf{E}_j(\mathbf{v}_j)$'))

y_s = np.linspace(-0.1, -1.55, 50)
for x0 in [-0.22, 0.0, 0.22]:
    xs = x0 - (v_forward / v_induced) * np.abs(y_s)**1.08
    ax_b.plot(xs, y_s, color='#1e8449', ls='--', lw=1.7, alpha=0.85)
    ax_b.annotate('', xy=(xs[-1], y_s[-1]), xytext=(xs[-5], y_s[-5]),
                  arrowprops=dict(arrowstyle="-|>", color='#1e8449', lw=1.7, mutation_scale=11))

wake_len = 1.6
n_wake_x = -wake_len * np.sin(theta_wake_rad)
n_wake_z = -wake_len * np.cos(theta_wake_rad)
ax_b.annotate('', xy=(n_wake_x, n_wake_z), xytext=(0, 0),
              arrowprops=dict(arrowstyle="-|>", color='#d35400', lw=2.4, ls='-', mutation_scale=13))

arc = Arc((0, 0), 1.4, 1.4, angle=0, theta1=270 - theta_wake_deg, theta2=270, color='#d35400', lw=1.9)
ax_b.add_patch(arc)
ax_b.text(-0.35, -0.78, rf"$\theta={theta_wake_deg:.1f}^\circ$", color='#ba4a00', fontweight='bold', fontsize=9.8, ha='center',
          bbox=dict(boxstyle="round,pad=0.20", fc="#fdf2e9", ec="#e67e22", lw=1.0, alpha=0.96))

draw_drone(ax_b, 0, 0, tilt_deg=-12.0, scale=0.9)
ax_b.annotate('', xy=(1.45, 0.0), xytext=(0.2, 0.0), arrowprops=dict(arrowstyle="-|>", color='#2980b9', lw=2.5, mutation_scale=13))
ax_b.text(0.85, 0.20, r"$\mathbf{v}_j=3.5$ m/s", color='#1f618d', fontweight='bold', fontsize=10.0, ha='center')
ax_b.text(-1.35, -0.22, "Wake Axis\n$\\mathbf{n}_{\\mathrm{wake}}$", color='#d35400', fontweight='bold', fontsize=9.8, ha='center',
          bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2e9", ec="#d35400", lw=1.0, alpha=0.95))

ax_b.set_xlim(-2.05, 2.05)
ax_b.set_ylim(-2.05, 1.85)
ax_b.set_xlabel(r"Lateral Offset $\Delta x_{ij}$ (m)")
ax_b.set_ylabel(r"Vertical Offset $\Delta z_{ij}$ (m)")
ax_b.grid(True, linestyle='--', alpha=0.45)
ax_b.legend(loc='upper right', framealpha=0.95, fontsize=8.8)
ax_b.set_aspect('equal')

# Panel (c): Wake Deflection Angle vs Flight Speed
ax_c.set_title(r"Wake Deflection $\theta_{\mathrm{wake}}$ vs Speed", pad=8, fontweight='bold')
speeds = np.linspace(0, 8.0, 150)
theta_deg_curves = np.degrees(np.arctan2(speeds, v_induced))
theta_deg_clipped = np.minimum(theta_deg_curves, 45.0)

ax_c.axvspan(0.0, 4.5, color='#ebf5fb', alpha=0.5, label='Linear Inflow')
ax_c.axvspan(4.5, 8.0, color='#fef5e7', alpha=0.5, label=r'Saturated ($\leq 45^\circ$)')
ax_c.plot(speeds, theta_deg_curves, color='#2980b9', lw=2.4, label=r'$\arctan(\|\mathbf{v}_h\|/v_{\mathrm{ind}})$')
ax_c.plot(speeds, theta_deg_clipped, color='#c0392b', lw=2.2, ls='--', label=r'CoDe-CBF ($\theta_{\max}=45^\circ$)')

ax_c.axvline(3.5, color='#27ae60', ls=':', lw=1.9)
ax_c.axhline(theta_wake_deg, color='#27ae60', ls=':', lw=1.9)
ax_c.plot(3.5, theta_wake_deg, 'o', color='#27ae60', markersize=9, zorder=6)
ax_c.annotate(rf"Speed: $3.5$ m/s" "\n" rf"$\theta={theta_wake_deg:.1f}^\circ$",
              xy=(3.5, theta_wake_deg), xytext=(4.2, 24.0),
              arrowprops=dict(arrowstyle="->", color='#27ae60', lw=1.7),
              fontsize=9.8, fontweight='bold', color='#1e8449',
              bbox=dict(boxstyle="round,pad=0.24", fc="#eafaf1", ec="#27ae60", lw=1.1, alpha=0.96))

ax_c.set_xlabel(r"Horizontal Speed $\|\mathbf{v}_h\|$ (m/s)")
ax_c.set_ylabel(r"Deflection Angle $\theta_{\mathrm{wake}}$ (deg)")
ax_c.set_xlim(0, 8.0)
ax_c.set_ylim(0, 58)
ax_c.grid(True, linestyle='--', alpha=0.45)
ax_c.legend(loc='lower right', framealpha=0.95, fontsize=8.8)

# Panel (d): Barrier Margin h_ij along Trailing Path
ax_d.set_title(r"Barrier $h_{ij}$ Along Wake ($\Delta z = -1.2$ m)", pad=8, fontweight='bold')
x_eval = np.linspace(-2.5, 2.0, 250)
z_eval = -1.2
h_iso = (x_eval**2 + z_eval**2) - r_safe**2
h_static = (x_eval**2 + (z_eval**2) / (kappa_z**2)) - r_safe**2
n_wake = np.array([-np.sin(theta_wake_rad), 0.0, -np.cos(theta_wake_rad)])
E_dyn = np.eye(3) + ((1.0 / (kappa_z**2)) - 1.0) * np.outer(n_wake, n_wake)
h_dynamic = np.array([float(np.array([x, 0.0, z_eval]).T @ E_dyn @ np.array([x, 0.0, z_eval])) - r_safe**2 for x in x_eval])

ax_d.plot(x_eval, h_iso, label='Isotropic Sphere', color='#7f8c8d', lw=2.0, ls=':')
ax_d.plot(x_eval, h_static, label='Static Ellipsoid', color='#c0392b', lw=2.2, ls='--')
ax_d.plot(x_eval, h_dynamic, label=r'Dynamic $\mathbf{E}_j(\mathbf{v}_j)$', color='#27ae60', lw=2.6)
ax_d.axhline(0.0, color='black', lw=1.5, ls='-', label='Safe Limit ($h_{ij}=0$)')
ax_d.fill_between(x_eval, -1.2, 0.0, color='#e74c3c', alpha=0.10)
ax_d.text(-2.35, -0.72, "UNSAFE ($h_{ij}<0$)", color='#c0392b', fontweight='bold', fontsize=9.8)

hazard_mask = (h_dynamic < h_static) & (x_eval < 0.2)
ax_d.fill_between(x_eval, h_static, h_dynamic, where=hazard_mask,
                 color='#f39c12', hatch='//', edgecolor='#d35400', alpha=0.35, label='Missed Hazard')

ax_d.annotate("Critical Wake Deficit\nStatic $>0$ | Dynamic $<0$",
              xy=(-0.55, -0.05), xytext=(-2.35, 2.05),
              arrowprops=dict(arrowstyle="->", color='#d35400', lw=1.8),
              fontsize=9.4, fontweight='bold', color='#ba4a00',
              bbox=dict(boxstyle="round,pad=0.24", fc="#fdf2e9", ec="#e67e22", lw=1.1, alpha=0.96))

ax_d.set_xlabel(r"Relative Offset $\Delta x_{ij}$ (m)")
ax_d.set_ylabel(r"Barrier Value $h_{ij}$")
ax_d.set_xlim(-2.5, 2.0)
ax_d.set_ylim(-1.2, 5.1)
ax_d.grid(True, linestyle='--', alpha=0.45)
ax_d.legend(loc='upper right', framealpha=0.95, fontsize=8.8)

ax_a.text(0.5, -0.25, "(a) Hover: Static Wake.", transform=ax_a.transAxes, ha='center', va='top', fontsize=13.5, fontweight='bold')
ax_b.text(0.5, -0.25, "(b) Forward Flight Wake.", transform=ax_b.transAxes, ha='center', va='top', fontsize=13.5, fontweight='bold')
ax_c.text(0.5, -0.27, "(c) Deflection vs. Speed.", transform=ax_c.transAxes, ha='center', va='top', fontsize=13.5, fontweight='bold')
ax_d.text(0.5, -0.27, "(d) Barrier Margin Along Wake.", transform=ax_d.transAxes, ha='center', va='top', fontsize=13.5, fontweight='bold')

fig.subplots_adjust(top=0.94, bottom=0.12, left=0.08, right=0.98, hspace=0.52, wspace=0.28)
for out_path in [
    "/media/jarvis/01DB55B559EC9500/Drones/figures/figure5_wake_deflection_geometry.pdf",
    "/media/jarvis/01DB55B559EC9500/Drones/manuscript/figures/figure5_wake_deflection_geometry.pdf",
]:
    plt.savefig(out_path, dpi=300)
plt.close()
print("Upgraded Figure 3/5 (wake deflection) generated!")

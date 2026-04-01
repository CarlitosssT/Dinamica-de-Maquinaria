"""
╔══════════════════════════════════════════════════════════════════════╗
║   Control de Trayectoria — Feedback Linearization                   ║
║   Robot Diferencial (modelo unicycle)                               ║
║                                                                      ║
║   Formulación correcta: control a nivel de velocidad                ║
║   [xp_dot, yp_dot] = T(θ) · [v, ω]                                 ║
║   → T es invertible para d ≠ 0                                      ║
║   → Ley: u = dxr/dt + Kp*(xr - xp)   (P + feedforward)             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.animation import FuncAnimation

# ══════════════════════════════════════════════════════════
#  PARÁMETROS
# ══════════════════════════════════════════════════════════
D       = 0.15   # distancia punto P → centro robot [m]
KP      = 2.5    # ganancia proporcional (+ feedforward de velocidad)
V_MAX   = 3.0    # saturación velocidad lineal  [m/s]
W_MAX   = 10.0   # saturación velocidad angular [rad/s]
DT      = 0.005  # paso de integración [s]
T_TOTAL = 25.0   # tiempo total [s]

# ══════════════════════════════════════════════════════════
#  TRAYECTORIA DE REFERENCIA  — Lemniscata de Bernoulli
# ══════════════════════════════════════════════════════════
A_REF = 2.0   # semi-eje X
B_REF = 1.2   # semi-eje Y
W_REF = 0.25  # velocidad angular de la trayectoria [rad/s]


def reference(t):
    """Devuelve posición, velocidad y ángulo de referencia."""
    w = W_REF
    xr  =  A_REF * np.cos(w * t)
    yr  =  B_REF * np.sin(2 * w * t)
    dxr = -A_REF * w * np.sin(w * t)
    dyr =  2 * B_REF * w * np.cos(2 * w * t)
    thetar = np.arctan2(dyr, dxr)
    return xr, yr, thetar, dxr, dyr


# ══════════════════════════════════════════════════════════
#  LEY DE CONTROL  (Feedback Linearization — nivel velocidad)
# ══════════════════════════════════════════════════════════
def control(x, y, theta, v, omega, t):
    """
    1. Calcula posición del punto P
    2. Aplica ley P + feedforward sobre P
    3. Invierte T(theta) para obtener [v_cmd, omega_cmd]
    """
    xr, yr, thetar, dxr, dyr = reference(t)

    # Punto P
    xp = x + D * np.cos(theta)
    yp = y + D * np.sin(theta)

    # Control proporcional con feedforward de velocidad
    u1 = dxr + KP * (xr - xp)
    u2 = dyr + KP * (yr - yp)

    # Inversión: [v, omega] = T^-1(theta) · [u1, u2]
    v_cmd     = u1 * np.cos(theta) + u2 * np.sin(theta)
    omega_cmd = (-u1 * np.sin(theta) + u2 * np.cos(theta)) / D

    # Saturación
    v_cmd     = float(np.clip(v_cmd,     -V_MAX, V_MAX))
    omega_cmd = float(np.clip(omega_cmd, -W_MAX, W_MAX))

    ex = xr - xp
    ey = yr - yp
    return v_cmd, omega_cmd, ex, ey, xp, yp


# ══════════════════════════════════════════════════════════
#  INTEGRACIÓN  (Euler explícito)
# ══════════════════════════════════════════════════════════
def step(x, y, theta, v, omega, dt):
    x_new     = x + v * np.cos(theta) * dt
    y_new     = y + v * np.sin(theta) * dt
    theta_new = theta + omega * dt
    theta_new = (theta_new + np.pi) % (2 * np.pi) - np.pi
    return x_new, y_new, theta_new


# ══════════════════════════════════════════════════════════
#  SIMULACIÓN
# ══════════════════════════════════════════════════════════
def simulate():
    t_arr = np.arange(0, T_TOTAL, DT)
    N     = len(t_arr)

    xr0, yr0, thetar0, dxr0, dyr0 = reference(0)
    x, y, theta = xr0 - 0.4, yr0 + 0.3, thetar0 - 0.5
    v, omega    = 0.0, 0.0

    log = dict(
        x=np.zeros(N), y=np.zeros(N), theta=np.zeros(N),
        xp=np.zeros(N), yp=np.zeros(N),
        xr=np.zeros(N), yr=np.zeros(N), thetar=np.zeros(N),
        v=np.zeros(N),  omega=np.zeros(N),
        ex=np.zeros(N), ey=np.zeros(N),
    )

    for i, t in enumerate(t_arr):
        v_cmd, omega_cmd, ex, ey, xp, yp = control(x, y, theta, v, omega, t)
        xr, yr, thetar, *_ = reference(t)

        log['x'][i]      = x;       log['y'][i]      = y
        log['theta'][i]  = theta
        log['xp'][i]     = xp;      log['yp'][i]     = yp
        log['xr'][i]     = xr;      log['yr'][i]     = yr
        log['thetar'][i] = thetar
        log['v'][i]      = v_cmd;   log['omega'][i]  = omega_cmd
        log['ex'][i]     = ex;      log['ey'][i]     = ey

        x, y, theta = step(x, y, theta, v_cmd, omega_cmd, DT)
        v, omega    = v_cmd, omega_cmd

    return t_arr, log


# ══════════════════════════════════════════════════════════
#  VISUALIZACIÓN ESTÁTICA
# ══════════════════════════════════════════════════════════
DARK   = '#0d1117'
PANEL  = '#161b22'
BORDER = '#30363d'
MUTED  = '#8b949e'
C_REF  = '#58a6ff'
C_ROB  = '#f78166'
C_P    = '#3fb950'
C_ERR  = '#d2a8ff'
C_V    = '#ffa657'
C_W    = '#79c0ff'
C_SAT  = '#f85149'


def make_figure(t_arr, log):
    fig = plt.figure(figsize=(16, 10), facecolor=DARK)
    gs  = GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

    ax = fig.add_subplot(gs[:, :2])
    ax.set_facecolor(PANEL)
    ax.plot(log['xr'], log['yr'], '--', color=C_REF, lw=2.0,
            label='Trayectoria referencia', alpha=0.85)
    ax.plot(log['x'],  log['y'],  '-',  color=C_ROB, lw=1.6,
            label='Centro del robot')
    ax.plot(log['xp'], log['yp'], '-',  color=C_P,   lw=1.0,
            alpha=0.55, label=f'Punto P  (d = {D} m)')
    ax.scatter(log['x'][0],  log['y'][0],  s=80,  color='white', zorder=6)
    ax.scatter(log['xr'][0], log['yr'][0], s=80,  color=C_REF,   zorder=6)
    ax.scatter(log['x'][-1], log['y'][-1], s=100, color=C_ROB,   zorder=6, marker='*')

    stride = int(2.0 / DT)
    for idx in range(0, len(t_arr), stride):
        xi, yi, ti = log['x'][idx], log['y'][idx], log['theta'][idx]
        ax.annotate('', xy=(xi + 0.20*np.cos(ti), yi + 0.20*np.sin(ti)),
                    xytext=(xi, yi),
                    arrowprops=dict(arrowstyle='->', color=C_ROB, lw=1.3))

    ax.set_xlabel('x [m]', color='white', fontsize=9)
    ax.set_ylabel('y [m]', color='white', fontsize=9)
    ax.set_title('Trayectoria en el Plano XY', color='white',
                 fontsize=11, fontweight='bold', pad=8)
    ax.legend(facecolor='#21262d', edgecolor=BORDER,
              labelcolor='white', fontsize=8, loc='upper right')
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    ax.set_aspect('equal')
    ax.grid(True, color='#21262d', linewidth=0.5)

    err_p = np.hypot(log['ex'], log['ey'])

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor(PANEL)
    ax2.plot(t_arr, log['ex']*100, color=C_ERR,  lw=1.2, label='$e_x$ (P)')
    ax2.plot(t_arr, log['ey']*100, color=C_P,    lw=1.2, label='$e_y$ (P)')
    ax2.plot(t_arr, err_p*100,     color='white', lw=1.6, ls='--', label='$\\|e_P\\|$')
    ax2.axhline(0, color=BORDER, lw=0.8)
    ax2.set_title('Error del Punto P', color='white', fontsize=9, fontweight='bold')
    ax2.set_xlabel('t [s]', color='white', fontsize=8)
    ax2.set_ylabel('[cm]',  color='white', fontsize=8)
    ax2.legend(facecolor='#21262d', edgecolor=BORDER, labelcolor='white', fontsize=7)
    ax2.tick_params(colors=MUTED, labelsize=7)
    for sp in ax2.spines.values(): sp.set_edgecolor(BORDER)
    ax2.grid(True, color='#21262d', linewidth=0.5)

    ax3 = fig.add_subplot(gs[1, 2])
    ax3.set_facecolor(PANEL)
    ax3.plot(t_arr, log['v'], color=C_V, lw=1.4)
    ax3.axhline( V_MAX, color=C_SAT, lw=0.9, ls='--', alpha=0.7, label=f'±{V_MAX} m/s')
    ax3.axhline(-V_MAX, color=C_SAT, lw=0.9, ls='--', alpha=0.7)
    ax3.set_title('Velocidad Lineal v', color='white', fontsize=9, fontweight='bold')
    ax3.set_xlabel('t [s]', color='white', fontsize=8)
    ax3.set_ylabel('[m/s]', color='white', fontsize=8)
    ax3.legend(facecolor='#21262d', edgecolor=BORDER, labelcolor='white', fontsize=7)
    ax3.tick_params(colors=MUTED, labelsize=7)
    for sp in ax3.spines.values(): sp.set_edgecolor(BORDER)
    ax3.grid(True, color='#21262d', linewidth=0.5)

    ax4 = fig.add_subplot(gs[2, 2])
    ax4.set_facecolor(PANEL)
    ax4.plot(t_arr, log['omega'], color=C_W, lw=1.4)
    ax4.axhline( W_MAX, color=C_SAT, lw=0.9, ls='--', alpha=0.7, label=f'±{W_MAX} rad/s')
    ax4.axhline(-W_MAX, color=C_SAT, lw=0.9, ls='--', alpha=0.7)
    ax4.set_title('Velocidad Angular omega', color='white', fontsize=9, fontweight='bold')
    ax4.set_xlabel('t [s]', color='white', fontsize=8)
    ax4.set_ylabel('[rad/s]', color='white', fontsize=8)
    ax4.legend(facecolor='#21262d', edgecolor=BORDER, labelcolor='white', fontsize=7)
    ax4.tick_params(colors=MUTED, labelsize=7)
    for sp in ax4.spines.values(): sp.set_edgecolor(BORDER)
    ax4.grid(True, color='#21262d', linewidth=0.5)

    t_conv = t_arr[np.argmax(err_p < 0.01)] if np.any(err_p < 0.01) else None
    conv_str = f"{t_conv:.1f} s" if t_conv else f"> {T_TOTAL} s"
    info = (
        f"Feedback Linearization\n"
        f"───────────────────────\n"
        f"d  = {D} m\n"
        f"Kp = {KP}\n"
        f"Dt = {DT} s   T = {T_TOTAL} s\n"
        f"───────────────────────\n"
        f"Error P inicial : {err_p[0]*100:.1f} cm\n"
        f"Error P final   : {err_p[-1]*100:.2f} cm\n"
        f"Convergencia <1cm: {conv_str}"
    )
    fig.text(0.675, 0.01, info, color=MUTED, fontsize=8,
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor=PANEL,
                       edgecolor=BORDER, alpha=0.95))

    fig.suptitle(
        'Control de Trayectoria — Feedback Linearization\n'
        'Robot Diferencial  |  Lemniscata de Bernoulli',
        color='white', fontsize=12, fontweight='bold', y=0.99
    )

    out = '/mnt/user-data/outputs/feedback_linearization.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=DARK)
    print(f"Figura: {out}")
    plt.close()


# ══════════════════════════════════════════════════════════
#  ANIMACIÓN
# ══════════════════════════════════════════════════════════
def make_animation(t_arr, log):
    SKIP = 5

    fig, ax = plt.subplots(figsize=(7, 7), facecolor=DARK)
    ax.set_facecolor(PANEL)
    ax.plot(log['xr'], log['yr'], '--', color=C_REF, lw=1.5, alpha=0.5,
            label='Referencia')

    traj_line,  = ax.plot([], [], '-', color=C_ROB, lw=1.8, label='Robot')
    body_dot,   = ax.plot([], [], 'o', color=C_ROB, ms=11, zorder=5)
    arrow_line, = ax.plot([], [], '-', color='white', lw=2.2, zorder=6)
    p_dot,      = ax.plot([], [], 'o', color=C_P, ms=7, zorder=7, label='Punto P')
    p_trail,    = ax.plot([], [], '-', color=C_P, lw=0.8, alpha=0.4)

    margin = 0.6
    ax.set_xlim(log['xr'].min() - margin, log['xr'].max() + margin)
    ax.set_ylim(log['yr'].min() - margin, log['yr'].max() + margin)
    ax.set_aspect('equal')
    ax.legend(facecolor='#21262d', edgecolor=BORDER,
              labelcolor='white', fontsize=8, loc='upper right')
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    ax.grid(True, color='#21262d', linewidth=0.5)

    time_txt = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                       color='white', fontsize=9, fontfamily='monospace')
    err_txt  = ax.text(0.02, 0.90, '', transform=ax.transAxes,
                       color=C_P, fontsize=8, fontfamily='monospace')

    frame_indices = list(range(0, len(t_arr), SKIP))

    def update(fi):
        i = frame_indices[fi]
        x, y, theta = log['x'][i], log['y'][i], log['theta'][i]
        xp, yp = log['xp'][i], log['yp'][i]
        L = 0.28
        traj_line.set_data(log['x'][:i], log['y'][:i])
        body_dot.set_data([x], [y])
        arrow_line.set_data([x, x + L*np.cos(theta)], [y, y + L*np.sin(theta)])
        p_dot.set_data([xp], [yp])
        p_trail.set_data(log['xp'][:i], log['yp'][:i])
        ep = np.hypot(log['ex'][i], log['ey'][i])
        time_txt.set_text(f't = {t_arr[i]:5.2f} s')
        err_txt.set_text(f'|e_P| = {ep*100:.2f} cm')
        return traj_line, body_dot, arrow_line, p_dot, p_trail, time_txt, err_txt

    ani = FuncAnimation(fig, update, frames=len(frame_indices),
                        interval=25, blit=True)
    out = '/mnt/user-data/outputs/feedback_linearization.gif'
    ani.save(out, writer='pillow', fps=35, dpi=95)
    print(f"Animacion: {out}")
    plt.close()


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("Simulando Feedback Linearization...")
    t_arr, log = simulate()

    err_p = np.hypot(log['ex'], log['ey'])
    t_conv = t_arr[np.argmax(err_p < 0.01)] if np.any(err_p < 0.01) else None

    print(f"   Error P inicial  : {err_p[0]*100:.2f} cm")
    print(f"   Error P final    : {err_p[-1]*100:.3f} cm")
    print(f"   Error P maximo   : {err_p.max()*100:.2f} cm")
    print(f"   Convergencia <1cm: {f'{t_conv:.2f} s' if t_conv else 'N/A'}")

    print("\nGenerando figura...")
    make_figure(t_arr, log)

    print("Generando animacion...")
    make_animation(t_arr, log)

    print("\nListo:")
    print("   feedback_linearization.png")
    print("   feedback_linearization.gif")

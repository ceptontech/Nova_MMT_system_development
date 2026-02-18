import numpy as np

import matplotlib.pyplot as plt
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

f1 = 100 # [mm]
f2 = -40 # [mm]
d = 73.3 # [mm]

delta_f1 = np.linspace(-65, 200, 300)
delta_f2 = np.linspace(-60, 20, 200)
delta_d = np.linspace(-3, 3, 200)

f_target = 300 # [mm]

# PARAMETERS

GRID_COLOR = '#DDDDDD'

# FUNCTION DEFS

def calc_EFL(f1, f2, d):
    return 1 / (1 / f1 + 1 / f2 - d / (f1 * f2))

def calc_BFL(f1, f2, d):
    return f2 * (d - f1) / (d - (f1 + f2))

def calc_optimal_separation(f_target, f1, f2):
    return f1 * f2 * (1 / f1 + 1 / f2 - 1/f_target)

def calc_TTL_sweep(f1, f2, f_target, delta_f1, delta_f2):
    ttl_f1sweep = []
    for df1 in delta_f1:
        d_opt = calc_optimal_separation(f_target, f1 + df1, f2)
        bfl = calc_BFL(f1 + df1, f2, d_opt)
        ttl_f1sweep.append(d_opt + bfl)

    ttl_f2sweep = []
    for df2 in delta_f2:
        d_opt = calc_optimal_separation(f_target, f1, f2 + df2)
        bfl = calc_BFL(f1, f2 + df2, d_opt)
        ttl_f2sweep.append(d_opt + bfl)

    return np.array(ttl_f1sweep), np.array(ttl_f2sweep)

def plot_sweep(x, y):
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(x, y, '-', c='C0', linewidth=1.25, zorder=5)

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

    return fig, ax

def plot_ttl_sweeps(f1, f2, f_target, delta_f1, delta_f2):

    ttl_f1, ttl_f2 = calc_TTL_sweep(f1, f2, f_target, delta_f1, delta_f2)

    # Make f1 plot
    fig, ax = plot_sweep(f1 + delta_f1, ttl_f1)
    ax.set_xlabel('f1 [mm]')
    ax.set_ylabel('TTL [mm]')
    ax.set_title(f'TTL vs Objective FL (f2 = {f2:.0f} mm)')
    plt.show()

    # Make f2 plot
    fig, ax = plot_sweep(f2 + delta_f2, ttl_f2)
    ax.set_xlabel('f2 [mm]')
    ax.set_ylabel('TTL [mm]')
    ax.set_title(f'TTL vs Back Lens FL (f1 = {f1:.0f} mm)')
    plt.show()

def calc_BFL_d_sweep(f1, f2, d, delta_d):
    BFL_values = []
    for dd in delta_d:
        bfl = calc_BFL(f1, f2, d + dd)
        BFL_values.append(bfl)
    return np.array(BFL_values)

def plot_d_BFL_sensitivity(f1, f2, d, delta_d):
    BFL_nom = calc_BFL(f1, f2, d)
    BFL_values = calc_BFL_d_sweep(f1, f2, d, delta_d)

    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(delta_d, BFL_values, '-', c='C0', linewidth=1.25, zorder=5)
    ax.axhline(BFL_nom, linestyle='--', color='C3', linewidth=1.0, alpha=0.75, zorder=4)

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

    ax.set_xlabel('d offset [mm]')
    ax.set_ylabel('BFL [mm]')
    ax.set_title(f'BFL vs lens spacing (f1 = {f1:.0f} mm, f2 = {f2:.0f} mm, d = {d:.1f} mm)', fontsize=11)
    plt.show()

# PROCESSES

if __name__ == '__main__':

    # Plot sweeps
    plot_ttl_sweeps(f1, f2, f_target, delta_f1, delta_f2)
    plot_d_BFL_sensitivity(f1, f2, d, delta_d)

    # Compute relavent quantities
    EFL_value = calc_EFL(f1, f2, d)
    BFL_value = calc_BFL(f1, f2, d)

    d_optimal = calc_optimal_separation(f_target, f1, f2)
    EFL_opt = calc_EFL(f1, f2, d_optimal)
    BFL_opt = calc_BFL(f1, f2, d_optimal)

    # Report calculated quantities
    print(f'For a separation of {d} mm:')
    print(f'EFL = {EFL_value:.1f} mm')
    print(f'BFL = {BFL_value:.1f} mm')
    print(f'Total track length = {d + BFL_value:.1f} mm')

    print(f'\nAt the optimal lens separation of {d_optimal:.1f} mm:')
    print(f'EFL = {EFL_opt:.1f} mm')
    print(f'BFL = {BFL_opt:.1f} mm')
    print(f'Total track length = {d_optimal + BFL_opt:.1f} mm')
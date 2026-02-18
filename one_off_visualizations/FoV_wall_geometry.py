import numpy as np
import pandas as pd
import os
import re
from tqdm import tqdm
from scipy import stats
from scipy.interpolate import interp1d

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

#  INPUTS

phi = 0.75 # [deg]
y0 = 2.01 # [m]

# Plotting
theta = np.linspace(-60, 60)

# B3 field angles
# fa_data_path = r"..\NovaB3_lensChar\data\B3_field_angles.csv" # B3C
fa_data_path = r".\NovaB3M_thirdRow_field_angles.csv" # B3M 3rd row only
df_fa = pd.read_csv(fa_data_path, header=0)

# B3 channel layout map
ch_layout_data_path = r"..\NovaB3_lensChar\channel_map.csv"
ch_layout = np.genfromtxt(ch_layout_data_path, delimiter=',')
ch_row = 2 # Row to consider

# Data to load and plot
data_to_plot = {
    'Cepton': ('C0', '+', r"\\ct\share\Logan\Nova\NovaB3_LensChar\FoV_check\B3C_LM17_rowGaps.csv"),
    # 'MaxEmil': ('C3', 'x', r"\\ct\share\Logan\Nova\NovaB3_LensChar\FoV_check\B3M_LM5_rowGaps.csv"),
    'MaxEmil': ('C3', 'x', r"\\ct\share\Logan\Nova\NovaB3_LensChar\FoV_check\B3M_unit2_rowGaps.csv"),
}

# PARAMETERS

GRID_COLOR = '#DDDDDD'

# FUNC DEFS

def tand(angles):
    return np.tan(np.deg2rad(angles))

def atand(tan_vals):
    return np.rad2deg(np.arctan(tan_vals))

# Expected y coordinate
def intersect_y(theta, y0, phi):
    return tand(phi) * tand(theta) * y0 / (1 - tand(phi) * tand(theta))

def x_from_y(y, theta, phi, y0):
    if phi == 0:
        return y0 * tand(theta)
    return y / tand(phi)

def intersect_xy(theta, y0, phi):
    y = intersect_y(theta, y0, phi)
    x = x_from_y(y, theta, phi, y0)
    return x, y

def ch_angles(ch_list):
    angs = []
    for ch in ch_list:
        df_ch = df_fa.loc[df_fa.ch == ch]
        theta = df_ch.x_ang.values[0]
        angs.append(theta)

    return np.array(angs)

def ch_wall_positions(ch_list, phi, y0):
    q_wall = []
    for ch in ch_list:
        df_ch = df_fa.loc[df_fa.ch == ch]
        theta = df_ch.x_ang.values[0]
        x_ch, y_ch = intersect_xy(theta, y0, phi)
        q_wall.append(np.sqrt(x_ch**2 + y_ch**2) * np.sign(x_ch))

    return np.array(q_wall)

def load_exp_data(data_path):
    df = pd.read_csv(data_path, header=0)
    return df.iloc[:, 1].values

def reconstruct_points_8ch(dq):
    q_wall = (
        -dq[0] - dq[1] - dq[2] - dq[3] / 2 ,
        -dq[1] - dq[2] - dq[3] / 2 ,
        -dq[2] - dq[3] / 2 ,
        -dq[3] / 2 ,
        dq[3] / 2 ,
        dq[4] + dq[3] / 2 ,
        dq[5] + dq[4] + dq[3] / 2 ,
        dq[6] + dq[5] + dq[4] + dq[3] / 2 ,
    )
    return np.array(q_wall)

# PROCESSES

if __name__ == '__main__':

    # Compute and plot example wall mapping
    y = intersect_y(theta, y0, phi)
    x = x_from_y(y, theta, phi, y0)

    q = np.sqrt(x**2 + y**2) * np.sign(x)

    theta_func = interp1d(q, theta, kind='linear', fill_value="extrapolate")

    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(x,y)

    ax.set_xlabel('x')
    ax.set_ylabel('y')

    plt.show()

    # Find the locations of each channel on the wall
    ch_list = ch_layout[ch_row]
    q_wall = ch_wall_positions(ch_list, phi, y0)

    x_tick_labels = []
    for i in range(len(ch_list)-1):
        start_ch = ch_list[i]
        end_ch = ch_list[i+1]
        x_tick_labels.append(f'CH{int(start_ch)}-{int(end_ch)}')

    # Measured spot locations
    fig = plt.figure(figsize=(5,4), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(np.diff(q_wall), '--', linewidth=1.0, c='#999999', zorder=5)
    ax.scatter(np.arange(len(q_wall)-1), np.diff(q_wall), c='#999999', s=15, zorder=6, label='Expected')

    for name, (p_color, p_marker, data_path) in data_to_plot.items():
        dq_exp = load_exp_data(data_path)
        ax.plot(dq_exp, '--', linewidth=0.75, c=p_color, alpha=0.7, zorder=7)
        ax.scatter(np.arange(len(q_wall)-1), dq_exp, c=p_color, s=15, marker=p_marker, linewidths=0.75, zorder=8, label=name)

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR, axis='y')
    ax.minorticks_on()
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR, axis='y')

    ax.set_xticks(np.arange(len(q_wall)-1))
    ax.set_xticklabels( x_tick_labels, rotation=60)
    ax.set_ylabel('Spot separation distance [m]')

    ax.legend()

    plt.show()

    # Differences from expected
    fig = plt.figure(figsize=(5,4), dpi=300)
    ax = fig.add_subplot(111)

    # ax.plot(np.diff(q_wall), '--', linewidth=1.0, c='#999999', zorder=5)
    # ax.scatter(np.arange(len(q_wall)-1), np.diff(q_wall), c='#999999', s=15, zorder=6, label='Expected')

    for name, (p_color, p_marker, data_path) in data_to_plot.items():
        dq_exp = load_exp_data(data_path)
        ax.plot((dq_exp - np.diff(q_wall)) * 1000, '--', linewidth=0.75, c=p_color, alpha=0.7, zorder=7)
        ax.scatter(np.arange(len(q_wall)-1), (dq_exp - np.diff(q_wall)) * 1000, c=p_color, s=15, marker='o', linewidths=1.0, zorder=8, label=name)

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR, axis='y')
    ax.minorticks_on()
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR, axis='y')

    ax.axhline(0, linestyle='-', color='C2', alpha=0.5, linewidth=1.25, zorder=3)

    ax.set_xticks(np.arange(len(q_wall)-1))
    ax.set_xticklabels( x_tick_labels, rotation=60)
    ax.set_ylabel('Deviation from expected [mm]')
    ax.set_title('Measured beam spot separations')

    # ax.legend()

    plt.show()

    # Report expected and measured 
    print('\n')
    expected_angles = ch_angles(ch_list)
    print('Expected angles:')
    for ch, ang in zip(ch_list, expected_angles):
        print(f'CH{int(ch)}: {np.abs(ang):.3f}°')

    for name, (_, _, data_path) in data_to_plot.items():
        dq_exp = load_exp_data(data_path)
        q_exp = reconstruct_points_8ch(dq_exp)
        print(f'\n{name}:')
        for ch, q, theta_exp in zip(ch_list, q_exp, expected_angles):
            theta_ch = theta_func(q)
            print(f'CH{int(ch)}: {np.abs(theta_ch):.2f}° ({np.abs(theta_ch) - np.abs(theta_exp):.2f}°)')


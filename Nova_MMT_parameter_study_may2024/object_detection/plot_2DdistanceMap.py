import numpy as np
import pandas as pd
from scipy.signal import convolve2d
import copy
import datetime
import pickle
import os

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Location of 2D map data
data_fldr = r'.\2Dmaps'
data_file = '2Dmap__FreqSweep_beamSize_x26_z14_result_20240514-180447.pkl'

# Location of other datasets
other_data_fldr = r'.\other_results'

# Lissajous corner gap
lissajous_gap_file = 'lissajous_gap_center_channels.pkl'

# Fov pass rates
fov_file = 'FOV_vs_os_20240501-121647.csv'


# FUNC DEFS

def load_results(data_path):
    with open(data_path, 'rb') as file:
        loaded_data = pickle.load(file)

    return loaded_data['overscan'], loaded_data['mmt_frequency'], loaded_data['distance_map']

def load_lissajous(data_path):
    with open(data_path, 'rb') as file:
        loaded_data = pickle.load(file)

    return loaded_data['overscan'], loaded_data['unscanned_area']


# PROCESSES

if __name__ == '__main__':

    overscan, mmt_freq, max_dist = load_results(os.path.join(data_fldr, data_file))

    X, Y = np.meshgrid(mmt_freq, overscan)

    # Make figure
    fig = plt.figure(figsize=(5, 5), dpi=300)
    ax = fig.add_subplot(111)

    fill_limits = (11, 17.8)
    contourf = ax.contourf(X, Y, max_dist, levels=np.linspace(fill_limits[0], fill_limits[1], 100), cmap='bwr_r')

    # Overlay contour lines
    c_lines = (12, 12.5, 13, 13.5, 14, 15, 15.5, 16)
    contours = ax.contour(X, Y, max_dist, levels=c_lines, colors='black', zorder=4)
    ax.clabel(contours, inline=True, fontsize=8, fmt='%1.1f')

    # Overlay a special contour
    koito_contour = ax.contour(X, Y, max_dist, levels=(14.4,), colors='red', zorder=4)
    ax.clabel(koito_contour, inline=True, fontsize=8, fmt='%1.1f')

    # Labeling the axes
    ax.set_xlabel('MMT Frequency (x) [Hz]')
    ax.set_ylabel('MMT overscan [%]')

    # Adjust layout to make room for colorbar
    fig.subplots_adjust(top=0.85)  # Adjust the top of the subplot to make space for the colorbar

    # Colorbar placement on top
    # cax = fig.add_axes([ax.get_position().x0, ax.get_position().y1 + 0.01, ax.get_position().width, 0.02])
    cbar = fig.colorbar(contourf, orientation='horizontal', location='top')
    cbar.set_label('Max detection distance [m]')
    c_tick_levels = [fill_limits[0] , 14.4, fill_limits[1]]
    cbar.set_ticks(c_tick_levels)  # Set custom tick values
    cbar.set_ticklabels([str(num) for num in c_tick_levels])  # Set custom tick labels

    ax.grid(visible=True, color='#AAAAAA', linestyle='-', linewidth=0.5, zorder=1)

    plt.tight_layout()

    plt.show()


    # Load data for other plot
    overscan_lj, unscanned = load_lissajous(os.path.join(other_data_fldr, lissajous_gap_file))
    df_fov = pd.read_csv(os.path.join(other_data_fldr, fov_file), header=0)

    # Extract plotted variables
    y_lj = overscan_lj[overscan_lj >= 5]
    x_lj = unscanned[overscan_lj >= 5]

    oscan = df_fov.overscan.values
    y_fov = oscan[oscan >= 5]
    x_fov_x = df_fov.N_failed_x[oscan >= 5]
    x_fov_z = df_fov.N_failed_z[oscan >= 5]

    # Colors for datasets
    color_lj = 'C0'
    color_fov = '#333333'
    fov_x_color = 'C3'
    fov_z_color = 'C1'

    # Make supporting figure
    fig = plt.figure(figsize=(5, 5), dpi=300)
    ax1 = fig.add_subplot(111)


    # Create a second axes that shares the same y-axis
    ax2 = ax1.twiny()
    ax1.set_xscale('log')

    # Plotting on the secondary horizontal axis
    ax1.plot(x_fov_x, y_fov, color=fov_x_color, zorder=4)
    ax1.plot(x_fov_z, y_fov, color=fov_z_color, zorder=4)

    ax1.set_xlabel('FoV failure rate [per 100k]', color=color_fov)
    ax1.tick_params(axis='x', labelcolor=color_fov)

    ax1.axhline(12.28, linestyle='-', color='red', linewidth=1.0, alpha=0.5, zorder=3)
    ax1.axhline(9.7, linestyle='-', color='red', linewidth=1.0, alpha=0.5, zorder=3)

    ax1.axvline(6.2, linestyle='--', color='red', linewidth=1.0, zorder=3)

    # Plotting on the primary horizontal axis
    ax2.plot(x_lj, y_lj, color=color_lj, zorder=6)

    ax2.set_xlabel('Unscanned area @ 15m [m²]', color=color_lj)
    ax2.tick_params(axis='x', labelcolor=color_lj)

    # Add grid lines to the y-axis only
    ax1.grid(True, which='both', axis='y', linestyle='-', color='#DDDDDD', linewidth=0.75)

    # Set the vertical axis label and ticks on the right
    ax1.yaxis.tick_right()
    ax1.yaxis.set_label_position("right")
    ax1.set_ylabel('MMT overscan [%]')

    plt.show()


   

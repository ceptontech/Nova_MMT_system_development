import numpy as np
import pandas as pd
from scipy.signal import convolve2d
import copy
import datetime
import pickle
import os

from dataclasses import dataclass
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib import rc
import matplotlib.patches as patches
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Options
overplot_lens_points = True
overplot_focus_curve = True

# Location of 2D map data
data_fldr = r'.\2Dmaps'
# data_file = '2Dmap_195Hz_beamSize_result_20240514-124029.pkl'
data_file = '2Dmap_220Hz_beamSize_result_20240510-151245.pkl'

# Location of other datasets

# Size of beams measured in prototype sensor
sensor_beam_size_path = r"\\ct\share\Logan\Nova\NovaB3_LensChar\prototype_unit2_distance_sweep\prototype_unit2_14m\Tx_beam_spot_size.csv"

# Beam focus curve
focus_curve_path = r"\\ct\share\Logan\Nova\NovaB3_LensChar\initial_Cepton_samples\Lens18_6mWall\Lens35\Tx_beam_spot_size.csv"

# Estimated defocus position for data
defocus_est = -80 # [um]
alt_defocus = (-60, -100)

# PARAMETERS

GRID_COLOR = '#DDDDDD'

# SG plotting parameters
window_size = 9  # Must be odd
poly_order = 3

# FUNC DEFS

def load_results(data_path):
    with open(data_path, 'rb') as file:
        loaded_data = pickle.load(file)

    return loaded_data['beam_x'], loaded_data['beam_z'], loaded_data['distance_map']

def load_sensor_beam_sizes(data_path):
    df = pd.read_csv(data_path)
    ch_list = (10, 15, 35, 38)
    df_ch = df.loc[df.tx_channel.isin(ch_list)]

    return df_ch

def plot_sensor_beam_sizes(df):
    fig = plt.figure(figsize=(3.5,4), dpi=300)
    ax = fig.add_subplot(111)

    lens_name = tuple([f'CH{ch_num}' for ch_num in df.tx_channel.values])
    lens_data = tuple([(row['gauss_wid_x'], row['gauss_wid_z']) for _, row in df.iterrows()])
    x_mean = df.gauss_wid_x.mean()
    z_mean = df.gauss_wid_z.mean()
    
    # X locations for the groups
    x = np.arange(len(lens_name))

    # Bar width
    bar_width = 0.35

    # Plotting the bars
    bars1 = ax.bar(x - bar_width/2, [d[0] for d in lens_data], bar_width, label='First Element', color='C0', edgecolor='black', linewidth=1, zorder=3)
    bars2 = ax.bar(x + bar_width/2, [d[1] for d in lens_data], bar_width, label='Second Element', color='C3', edgecolor='black', linewidth=1, zorder=3)

    ax.axhline(x_mean, linestyle='--', color='C0', alpha=0.7, linewidth=1.0, zorder=2)
    ax.axhline(z_mean, linestyle='--', color='C3', alpha=0.7, linewidth=1.0, zorder=2)

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('1/e² width [deg]')
    ax.set_title('Measured beam spot sizes')
    ax.set_xticks(x)
    ax.set_xticklabels(lens_name)

    # Adding horizontal grid lines
    ax.yaxis.grid(True, color='#DDDDDD', linewidth=1)
    # Add minor ticks on the y-axis
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(which='minor', linestyle='-', linewidth='0.5', color='#DDDDDD')

    # # Rotate the x tick labels
    # plt.xticks(rotation=75)

    # Hide top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    return fig, ax

def get_focus_curve_fits(df, beam_sizes, focus_pos):
    # Find filtered cubic fits
    q = df.y_pos.values
    x = df.gauss_wid_x.values
    z = df.gauss_wid_z.values

    # Find focus curve beam sizes at given focus and adjust data
    delta_x = beam_sizes[0] - np.interp(focus_pos, q, x)
    delta_z = beam_sizes[1] - np.interp(focus_pos, q, z)

    x_smoothed = savgol_filter(x + delta_x, window_size, poly_order)
    z_smoothed = savgol_filter(z + delta_z, window_size, poly_order)

    x_cubic = interp1d(q, x_smoothed, kind='cubic')
    z_cubic = interp1d(q, z_smoothed, kind='cubic')

    return q, x_cubic, z_cubic, delta_x, delta_z

def plot_focus_curve(q_data, x_data, z_data, q_fit, x_fit, z_fit):
    # Find best focuses
    best_x_idx = np.argmin(x_fit(q_fit))
    x_best_focus = q_fit[best_x_idx]

    best_z_idx = np.argmin(z_fit(q_fit))
    z_best_focus = q_fit[best_z_idx]

    L_ALPHA = 0.45

    fig = plt.figure(figsize=(4,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.scatter(q_data, x_data, s=4, c='C0', zorder=5)
    ax.scatter(q_data, z_data, s=4, c='C3', zorder=5)

    ax.plot(q_fit, x_fit(q_fit), '--', linewidth=0.75, c='C0', alpha=L_ALPHA, zorder=4)
    ax.plot(q_fit, z_fit(q_fit), '--', linewidth=0.75, c='C3', alpha=L_ALPHA, zorder=4)

    ax.axvline(x_best_focus, color='C0', linewidth=1.0, linestyle='--', alpha=0.6, zorder=3)
    ax.axvline(z_best_focus, color='C3', linewidth=1.0, linestyle='--', alpha=0.6, zorder=3)

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

    ax.set_xlabel('Relative focus [um]')
    ax.set_ylabel('1/e² width [deg]')

    return fig, ax


# PROCESSES

if __name__ == '__main__':

    # Plot beam size measurement data
    df_spot = load_sensor_beam_sizes(sensor_beam_size_path)

    # Sensor measured beam spots
    fig, ax = plot_sensor_beam_sizes(df_spot)
    plt.show()

    print(f'Mean x width = {df_spot.gauss_wid_x.mean():.3f} deg')
    print(f'Mean z width = {df_spot.gauss_wid_z.mean():.3f} deg')

    # Load focus curve data
    df_focus = pd.read_csv(focus_curve_path).sort_values(by='y_pos')

    # Get best-fit focus curves
    q, x_cubic, z_cubic, delta_x, delta_z = get_focus_curve_fits(df_focus, 
                        (df_spot.gauss_wid_x.mean(), df_spot.gauss_wid_z.mean()), defocus_est)
    q_plot = np.linspace(min(q), max(q), 200)

    alt_curves = []
    for alt_df in alt_defocus:
        _, x_cubic_alt, z_cubic_alt, _, _ = get_focus_curve_fits(df_focus, 
                        (df_spot.gauss_wid_x.mean(), df_spot.gauss_wid_z.mean()), alt_df)
        alt_curves.append((x_cubic_alt, z_cubic_alt))

    # Plot focus curve
    fig, ax = plot_focus_curve(q, df_focus.gauss_wid_x.values+delta_x, df_focus.gauss_wid_z.values+delta_z,
                               q_plot, x_cubic, z_cubic)
    ax.axvline(defocus_est, color='#666666', linewidth=1.0, linestyle='-', alpha=0.8, zorder=3)
    ax.axvline(min(alt_defocus), color='#666666', linewidth=1.0, linestyle='--', alpha=0.8, zorder=3)
    ax.axvline(max(alt_defocus), color='#666666', linewidth=1.0, linestyle='--', alpha=0.8, zorder=3)
    ax.axvspan(min(alt_defocus), max(alt_defocus), color='gray', alpha=0.25, zorder=2, edgecolor='none')
    plt.show()

    ############################################################################################
    # Plot 

    beam_x, beam_z, max_dist = load_results(os.path.join(data_fldr, data_file))

    X, Y = np.meshgrid(beam_x, beam_z)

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

    if overplot_lens_points:
        ax.scatter(df_spot.gauss_wid_x, df_spot.gauss_wid_z, s=15, c='C2', marker='o', zorder=5)

    if overplot_focus_curve:
        ax.plot(x_cubic(q_plot), z_cubic(q_plot), '-', color='C2', linewidth=1.0, zorder=5)

        for a_curve in alt_curves:
            ax.plot(a_curve[0](q_plot), a_curve[1](q_plot), '--', color='C2', linewidth=1.0, zorder=5)

    # Labeling the axes
    ax.set_xlabel('X 1/e² width [deg]')
    ax.set_ylabel('Z 1/e² width [deg]')

    # Adjust layout to make room for colorbar
    fig.subplots_adjust(top=0.85)  # Adjust the top of the subplot to make space for the colorbar

    ax.set_xlim(min(beam_x), max(beam_x))
    ax.set_ylim(min(beam_z), max(beam_z))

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

    


   

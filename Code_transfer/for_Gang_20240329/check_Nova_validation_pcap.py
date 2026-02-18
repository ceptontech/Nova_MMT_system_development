import numpy as np
import pandas as pd
import os
from collections import Counter
import re
from dataclasses import dataclass

from scipy.optimize import curve_fit

from estimate_target_center import estimate_target_center

import Nova_validation_pcap_analysis as nova_validation

from nova_pcap_tools import stdv_pcap_reader as stdv

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
data_fldr = r'C:\Users\Logan\Data\misc_pcaps\1088785-with-windo-PL31-115V'
data_file = f'Rx_07.pcap'

# Distance filtering
distance_bounds_background = (0.35, 10) # [m]
distance_bounds_all_points = (-10, 10) # [m]
target_distance = 29.9
target_distance_tolerance = 0.3 # [m]

# Define target size
target_width = 1.2 # [m]
target_height = 2.4 # [m]

# Define angular buffers around target edges
h_buffer = 0.6 # [deg]
v_buffer = 0.8 # [deg]
# h_buffer = 0.7 # [deg]
# v_buffer = 0.8 # [deg]

# CLASS DEFS

# PARAMETERS

# Number of Nova channels
N_CHANNELS = 48

# FUNCTION DEFS

def tx_to_rx_ch(ch_num):
    return int((ch_num + N_CHANNELS / 2) % N_CHANNELS)

def tand(angles):
    return np.tan(np.deg2rad(angles))

def atand(tan_vals):
    return np.rad2deg(np.arctan(tan_vals))

def find_files(directory, string, file_extension):

    # Get all the filenames in the directory.
    if type(directory) == list:
        filenames = directory
    else:
        filenames = os.listdir(directory)

    # Create a list to store the results.
    results = []

    # Iterate over the filenames.
    for filename in filenames:
    # Check if the filename contains the requested string.
        if string in filename:
            # Check if the filename has the requested file extension.
            if filename.endswith(file_extension):
                # Add the filename to the results list.
                results.append(filename)

    # Return the results list.
    return results

def extract_values_from_filename(filepath):
    # Extract the base filename from the file path
    filename = os.path.basename(filepath)

    # Regular expression to find the channel number
    ch_match = re.search(r'rx_(\d+(?:-\d+)?)', filename, re.IGNORECASE)
    if ch_match:
        # Replace hyphen with a decimal point and convert to float
        ch_num = int(ch_match.group(1).replace('-', '.'))
    else:
        ch_num = None

    # Regular expression to find the approximate target distance
    dist_match = re.search(r'(\d+(?:-\d+)?)m', filename, re.IGNORECASE)
    if dist_match:
        # Replace hyphen with a decimal point and convert to float
        distance = int(dist_match.group(1).replace('-', '.'))
    else:
        distance = None

    return ch_num, distance

def calculate_distances(df):
    df['distance'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)

def calculate_xz_angles(df):
    df['x_ang'] = atand(df['x'] / df['y'])
    df['z_ang'] = atand(df['z'] / df['y'])

def filter_by_bounds(df, attribute, bounds):
    return (df[attribute] < max(bounds)) & (df[attribute] > min(bounds))

def filter_points_within_rectangle(df, center, width, height):
    """
    Filters rows from the DataFrame where 'x_ang' and 'z_ang' fall within a specified rectangle.
    
    Parameters:
    - df: Pandas DataFrame with 'x_ang' and 'z_ang' columns.
    - center: Tuple (x, z) representing the center of the rectangle.
    - width: Width of the rectangle.
    - height: Height of the rectangle.
    
    Returns:
    - A new DataFrame containing only the rows that fall within the rectangle.
    """
    # Calculate the bounds of the rectangle
    x_min, x_max = center[0] - width / 2, center[0] + width / 2
    z_min, z_max = center[1] - height / 2, center[1] + height / 2
    
    # Filter rows within the rectangle
    filtered_df = df[(df['x_ang'].values >= x_min) & (df['x_ang'].values <= x_max) & 
                     (df['z_ang'].values >= z_min) & (df['z_ang'].values <= z_max)]
    
    return filtered_df

def plot_rectangle(ax, center, width, height, linestyle='-', color='k', linewidth=2, zorder=3):
    """
    Plots a rectangle on the given axis 'ax'.
    
    Parameters:
    - ax: Matplotlib axis object where the rectangle will be added.
    - center: Tuple (x, y) representing the center of the rectangle.
    - width: Width of the rectangle.
    - height: Height of the rectangle.
    - linestyle: (Optional) Line style of the rectangle's outline.
    - color: (Optional) Color of the rectangle's outline.
    - linewidth: (Optional) Width of the rectangle's outline.
    """
    # Calculate the lower-left corner of the rectangle
    lower_left = (center[0] - width / 2, center[1] - height / 2)
    
    # Create a Rectangle patch
    rect = patches.Rectangle(lower_left, width, height, 
                             linestyle=linestyle, edgecolor=color, 
                             linewidth=linewidth, facecolor='none', 
                             zorder=zorder)
    
    # Add the rectangle to the axis
    ax.add_patch(rect)

def analyze_pcap_pd(pcap_path: str, config: nova_validation.AnalysisConfig, display: bool=False, save_image: bool=False):
    # Try to extract information from file name
    ch_num, _ = extract_values_from_filename(pcap_path)
    distance = target_distance
    if not ch_num:
        print(f'Parse error for:\n{pcap_path}\nSkipping this file.')
        raise ValueError("Could not parse filename to find channel number.")

    # Read pcap for specified channel
    # rx_channel = tx_to_rx_ch(ch_num)
    rx_channel = ch_num
    try:
        df = stdv.pcap_to_df(data_path, ch_filter=(rx_channel,))
    except:
        print(f'Error reading pcap data for:\n{pcap_path}\nCh: {ch_num}\nDistance: {distance} m')
        print('Skipping this file.')
        raise ValueError("Could not read pcap data")
    
    # Compute distances and angles
    calculate_distances(df)
    calculate_xz_angles(df)
    
    # Shift distance bounds based on target distance
    distance_bounds_background = tuple([d + distance for d in config.relative_background_distance_bounds])
    distance_bounds_plot_points = tuple([d + distance for d in config.relative_plot_distance_bounds])

    # Filter by distance
    idx_plot = filter_by_bounds(df, 'distance', distance_bounds_plot_points)
    idx_bg = filter_by_bounds(df, 'distance', distance_bounds_background)

    # Check that plot points were correctly identified
    if np.sum(idx_plot) == 0:
        print(f'WARNING: No points were detected within the given plot bounds ({int(distance_bounds_plot_points[0])}, {int(distance_bounds_plot_points[1])})!')
    if np.sum(idx_bg) == 0:
        print(f'Error: No background points found in:\n{pcap_path}\nSkipping this file.')
        raise ValueError("Could not read pcap data")
    
    # Get target center 
    try:
        x_center, z_center = estimate_target_center(df[idx_bg].x_ang.values, df[idx_bg].z_ang.values, show=display)
        center_pt = (x_center, z_center)
    except Exception as e:
        print('Error: Target center estimation failed for:\n{pcap_path}\nSkipping this file.')
        raise e
    
    # Compute angular size of target
    target_width_ang = atand(config.target_width / distance)
    target_height_ang = atand(config.target_height / distance)

    # Find invalid points within the target -- Specifically for plotting
    df_target_inv = filter_points_within_rectangle(df[df.invalid_flag == 1], center_pt, target_width_ang, target_height_ang)

    # Find invalid points within the RoI
    df_roi_inv = filter_points_within_rectangle(df[df.invalid_flag == 1], center_pt, target_width_ang - 2 * config.h_ang_buffer, target_height_ang - 2 * config.v_ang_buffer)

    # Find the valid points within the RoI
    df_roi_val = filter_points_within_rectangle(df[df.invalid_flag == 0], center_pt, target_width_ang - 2 * config.h_ang_buffer, target_height_ang - 2 * config.v_ang_buffer)
    # Filter valid target points to be within the target distance
    target_distance_bounds = (distance - config.target_distance_tolerance, distance + config.target_distance_tolerance)
    df_roi_val = df_roi_val[filter_by_bounds(df_roi_val, 'distance', target_distance_bounds)]

    # Calculate values for PD
    N_detected = len(df_roi_val.index)
    N_invalid = len(df_roi_inv.index)

    # Plot pcap data if requested
    if display or save_image:
        marker_size = 1
        fig = plt.figure(figsize=(5,5), dpi=300)
        ax = fig.add_subplot(111)

        if np.sum(idx_plot) > 0:
            cax = ax.scatter(df[idx_plot].x_ang, df[idx_plot].z_ang, c=df[idx_plot].distance, s=marker_size, cmap='turbo', zorder=4)

        if len(df_target_inv.index) > 0:
            ax.scatter(df_target_inv.x_ang, df_target_inv.z_ang, s=marker_size, c='red', marker='x', linewidths=0.5, zorder=5)

        plot_rectangle(ax, center_pt, target_width_ang, target_height_ang, linestyle='-', linewidth=1.5, zorder=6)
        plot_rectangle(ax, center_pt, target_width_ang - 2 * h_buffer, target_height_ang - 2 * v_buffer, linestyle='--', linewidth=1.5, zorder=6)

        cbar = plt.colorbar(cax)
        cbar.set_label('Distance [m]')

        ax.set_xlabel('X ang [deg]')
        ax.set_ylabel('Z ang [deg]')
        ax.set_title(f'CH{ch_num} @ {distance}m')

        ax.axis('scaled')

        ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
        ax.minorticks_on()
        ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

        if save_image:
            pass

        if display:
            plt.show()
        else:
            plt.close(fig)

    return ch_num, distance, N_detected, N_invalid


# PROCESSES

if __name__ == '__main__':

    # Use PD analysis function
    data_path = os.path.join(data_fldr, data_file)

    # Construct config object
    config = nova_validation.AnalysisConfig(
        target_distance_tolerance = target_distance_tolerance,
        relative_background_distance_bounds = distance_bounds_background,
        relative_plot_distance_bounds = distance_bounds_all_points,
        target_width=target_width,
        target_height=target_height,
        h_ang_buffer= lambda x: h_buffer,
        v_ang_buffer= lambda x: v_buffer
    )

    serial_number, ch_num, distance, T_avg, N_detected, N_invalid = analyze_pcap_pd(data_path, config, display=True, save_image=True)

    PD_pct = 100 * N_detected / (N_detected + N_invalid)

    print(f'Serial #: {serial_number}')
    print(f'CH{ch_num}')
    print(f'Distance = {distance}m\n')
    print(f'Avg. blade temp = {T_avg:.1f} °C')
    print(f'# Detected = {N_detected}')
    print(f'# Invalid = {N_invalid}')
    print(f'# in RoI = {N_detected + N_invalid}')
    print(f'PD = {PD_pct:.2f}%')

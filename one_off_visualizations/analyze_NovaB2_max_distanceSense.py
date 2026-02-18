import numpy as np
import pandas as pd
import os
from dataclasses import dataclass
from datetime import datetime
import pickle
import re

import sys
package_path = r'..\Nova_distance_sense'
sys.path.append(os.path.abspath(package_path))

import batch_Nova_validation_pcap_processing as batch

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
data_fldr = r'C:\Users\Logan\Data\Nova\NovaB2_distanceSense\analysis_results'
data_file = 'NovaB2_max_distance_sense_study_20240221-112121.pkl'

# HV parameters for plotting
hv_plotting = {
    125: 'C0',
    130: 'C1',
    135: 'C3'
}

# Channel plotting parameters for max distance sense
ch_plotting = {
    10: 'C3',
    15: 'C1',
    35: 'C2',
    38: 'C0'
}

# FUNCTION DEFS

def load_data(data_path):
    with open(data_path, 'rb') as file:
        loaded_object = pickle.load(file)
    return loaded_object

def extract_HV_from_filename(filepath):
    # Extract the base filename from the file path
    filename = os.path.basename(filepath)

    # Regular expression to find the channel number
    hv_match = re.search(r'HV(\d+(?:-\d+)?)', filename, re.IGNORECASE)
    if hv_match:
        # Replace hyphen with a decimal point and convert to float
        hv_match = int(hv_match.group(1))
    else:
        hv_match = None

    return hv_match

# Assuming this is a single sensor distance/HV sweep, parse data into a data frame
def data_collection_to_df(data: batch.DataCollection):
    data_dict_list = []
    # Loop through all data results
    for sensor in data.sensor_data:
        sn = sensor.serial_number
        for channel in sensor.channel_data:
            ch_num = channel.channel_number
            for distance_result in channel.distance_data:
                # Construct a dictionary entry for this result
                data_dict = {
                    'serial_number': sn,
                    'channel': ch_num,
                    'distance': distance_result.distance,
                    'HV_intercept': extract_HV_from_filename(distance_result.pcap_filename),
                    'N_detected': distance_result.N_detected,
                    'N_invalid': distance_result.N_invalid,
                    'N_total': distance_result.N_total,
                    'Temp': distance_result.average_temperature,
                    'PD': distance_result.PD,
                    'PD_sigma': distance_result.sigma_PD
                }
                data_dict_list.append(data_dict)

    return pd.DataFrame(data_dict_list)

def plotPoints(ax_, x_, y_, c_='C0', x_err=None, y_err=None, symb='o', eBarAlpha=0.5, elw=0.75, eColor='black', mSize=20, zorder=6):

    # Make errorbar
    pe = ax_.errorbar(x_, y_, yerr=y_err, xerr=x_err, marker='', color=c_, 
                                linestyle='', capsize=0, capthick=0.0, zorder=5,
                                linewidth=1.5, mew=2, elinewidth=1.0, alpha=eBarAlpha)
    ps = ax_.scatter(x_, y_, marker=symb, c=c_, s=mSize, 
                            linewidth=elw, edgecolors=eColor, zorder=zorder)
    
    return ps, pe

def plotPoints_shaded(ax_, x_, y_, c_, c_edge='C0', vmin=None, vmax=None, x_err=None, y_err=None, symb='o', eBarAlpha=0.5, elw=0.75, mSize=20, zorder=6):

    # Make errorbar
    pe = ax_.errorbar(x_, y_, yerr=y_err, xerr=x_err, marker='', color=c_edge, 
                                linestyle='', capsize=0, capthick=0.0, zorder=5,
                                linewidth=1.5, mew=2, elinewidth=1.0, alpha=eBarAlpha)
    ps = ax_.scatter(x_, y_, marker=symb, c=c_, s=mSize, vmin=vmin, vmax=vmax, cmap='jet',
                            linewidth=elw, edgecolors=c_edge, zorder=zorder)
    
    return ps, pe

def make_channel_plot(df, channel_num, hv_dict, vmin=None, vmax=None):
    fig = plt.figure(figsize=(6,3), dpi=300)
    ax = fig.add_subplot(111)

    df_ch = df[df.channel.isin((channel_num,))]

    for hv_int, pColor in hv_dict.items():
        df_hv = df_ch[df_ch.HV_intercept.isin((hv_int,))]

        ps, _ = plotPoints_shaded(ax, x_= df_hv.distance, y_= df_hv.PD, c_=df_hv.Temp,
                    c_edge= pColor, y_err= df_hv.PD_sigma, vmin=vmin, vmax=vmax, elw=1.0)
        
        ax.plot(df_hv.distance, df_hv.PD, '-', c=pColor, alpha=0.7, zorder=3)

    ax.axhline(90, linestyle='-', color='green', alpha=0.4, zorder=2)

    cbar = plt.colorbar(ps)
    cbar.set_label('Temperature [°C]')

    ax.set_ylim(bottom=-3, top=103)
    ax.set_xlim(left=29.5)
        
    ax.set_xlabel('Distance [m]')
    ax.set_ylabel('PD [%]')

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    return fig, ax

def find_intersection(x0, y0, x1, y1, yt):
    """
    Finds the x-coordinate (xt) where the line between (x0, y0) and (x1, y1)
    intersects the horizontal line at y = yt.
    """
    xt = x0 + (x1 - x0) * (yt - y0) / (y1 - y0)
    return xt

# Function to extract distance sense from PD data
def estimate_distance_sense(distance, pd, pd_thresh=90):
    # Instantiate 
    found_above = False

    d_im1, pd_im1 = 0, 0
    for d_i, pd_i in zip(distance, pd):

        # Find first point above threshold
        if not found_above:
            if pd_i >= pd_thresh:
                found_above = True
            else:
                continue

        if pd_i < pd_thresh:
            # Find intersection with target PD level
            d_sense = find_intersection(d_im1, pd_im1, d_i, pd_i, pd_thresh)
            return d_sense
        
        # Record 
        d_im1 = d_i
        pd_im1 = pd_i

    # If no distance sense found, report None or max
    if not found_above:
        return np.nan
    else:
        return max(distance)
        
def get_distance_sense_estimates(df, pd_thresh=90):
    # Get all channel numbers
    ch_nums = df.channel.unique()
    # Get all HV intercept values
    hv_ints = df.HV_intercept.unique()

    # Instantiate data list
    data_list = []

    # Loop through all combinations and 
    for ch_num in ch_nums:
        for hv_int in hv_ints:
            # Filter df for this case
            df_filt = df[df.channel.isin((ch_num,)) & df.HV_intercept.isin((hv_int,))]
            df_sorted = df_filt.sort_values(by='distance', ascending=True)
            # Compute distance sense
            d_sense = estimate_distance_sense(df_sorted.distance.values, df_sorted.PD.values, pd_thresh)
            # Store result
            data_dict = {
                'channel': ch_num,
                'hv': hv_int,
                'distance_sense': d_sense
            }
            data_list.append(data_dict)

    return pd.DataFrame(data_list)

def plot_max_distance_by_channel(df, ch_dict):
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    for ch_num, pColor in ch_dict.items():
        df_ch = df[df.channel.isin((ch_num,))]

        plotPoints(ax, x_=df_ch.hv, y_=df_ch.distance_sense, c_=pColor)
        ax.plot(df_ch.hv, df_ch.distance_sense, '-', c=pColor, alpha=0.6, zorder=4)

    ax.set_ylim(29, 36.5)
    ax.set_xticks(df_ch.hv.unique())

    ax.set_xlabel('HV intercept [V]')
    ax.set_ylabel('Max distance sense [m]')

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    return fig, ax

# PROCESSES

# Load data
data = load_data(os.path.join(data_fldr, data_file))

# Extract data frame of results
df = data_collection_to_df(data)

# Remove anamolous points
df.loc[df.channel.isin((10,)) & df.distance.isin((30,)), 'PD'] = np.nan
# df.loc[df.channel.isin((10,)) & df.HV_intercept.isin((130,)), 'PD'] = np.nan

# Plot channel results
for ch in df.channel.unique():

    fig, ax = make_channel_plot(df, ch, hv_plotting, vmin=65, vmax=80)

    ax.set_title(f'CH{ch} distance sense')

    plt.show()


# Compute max distance sense for each channel
df_dSense = get_distance_sense_estimates(df)

# Plot max distance sense results
fig, ax = plot_max_distance_by_channel(df_dSense, ch_plotting)
ax.set_title('Distance sense by channel')
plt.show()

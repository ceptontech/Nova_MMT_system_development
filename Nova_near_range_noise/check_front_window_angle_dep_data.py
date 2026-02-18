import numpy as np
import pandas as pd
import os
from collections import Counter
import re

from scipy.optimize import curve_fit

from nova_pcap_tools.stdv_pcap_reader import pcap_to_df 
from nova_pcap_tools.adc_pcap_reader import read_nova_adc_data

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
data_fldr = r'C:\Users\Logan\Data\Nova\NovaB2_frontWindowNoise\data\20240110_noiseData\angle_dependence_test\P90window'
stdv_file = 'scene_stdv.pcap'
adc_file = 'SN1068593_TXch23_P90Window_PL10.pcap'

ch_list = (3, 6)

# PARAMETERS

MAX_DISTANCE = 20 # [m]

# FUNCTION DEFS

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

    # Regular expression to find the number before 'm'
    ch_match = re.search(r'ch(\d+)', filename, re.IGNORECASE)
    if ch_match:
        # Replace hyphen with a decimal point and convert to float
        channel = int(ch_match.group(1))
    else:
        channel = None

    # Regular expression to find the number before 'm'
    PL_match = re.search(r'PL(\d+)', filename, re.IGNORECASE)
    if PL_match:
        # Replace hyphen with a decimal point and convert to float
        power_level = int(PL_match.group(1))
    else:
        power_level = None

    return channel, power_level

def fit_function(x, A, b, c):
    return np.rad2deg(np.arcsin(c / (x - b))) + A
    # return A * np.exp(-b * (x - c)) + d

# PROCESSES

if __name__ == '__main__':

    # Load data ADC data
    data_path = os.path.join(data_fldr, adc_file)
    channel, power_level = extract_values_from_filename(data_path)

    print(channel)
    print(power_level)

    # Load scene STDV data
    stdv_path = os.path.join(data_fldr, stdv_file)
    df = pcap_to_df(stdv_path, ch_filter=ch_list)

    # Compute distance
    df['distance'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)

    # Compute elevation angle
    df['elevation'] = np.rad2deg(np.arcsin(df['z'] / df['distance']))

    # Loop through selected channels and fit + plot the angle vs distance curve
    for ch_sel in ch_list:
        df_sel = df[df.rx_channel == ch_sel]

        # Filter out longer distances
        df_sel = df_sel[df_sel.distance < MAX_DISTANCE]

        x = df_sel.distance
        y = df_sel.elevation

        # Fit an arcsin curve to the data
        popt, _ = curve_fit(fit_function, x, y, p0=(0, 0, 2.5), maxfev=int(10e3))

        # Generate a fitted curve
        x_fit = np.linspace(0.95 * min(x), 1.05 * max(x), 1000)
        y_fit = fit_function(x_fit, *popt)

        # Plot result
        fig = plt.figure(figsize=(5,3), dpi=300)
        ax = fig.add_subplot(111)

        ax.scatter(x, y, s=2, alpha=0.2, zorder=3)

        ax.plot(x_fit, y_fit, '-r', zorder=4)

        ax.set_xlabel('Distance [m]')
        ax.set_ylabel('Elevation [deg]')
        ax.set_title(f'Angle curve for RX CH {ch_sel}')

        plt.show()


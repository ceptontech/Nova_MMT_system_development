import numpy as np
import pandas as pd
import os
from collections import Counter
import re

from scipy.optimize import curve_fit

from nova_pcap_tools.stdv_pcap_reader import pcap_to_df 
from nova_pcap_tools.adc_pcap_reader import read_nova_adc_data

from iguana2_hwacc import hwa_dsp_detect

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
data_fldr = r'C:\Users\Logan\Data\Nova\NovaB2_frontWindowNoise\data\20240110_noiseData\angle_dependence_test\P90window'

# Target strings
stdv_target_str = 'stdv'
adc_target_str = 'PL'

# Selected channels and correspondence
TX_ch_list = (27, 30)

# Set range of power levels to analyze
power_level_list = [i for i in range(15, 23 + 1)]

# Flag to display angle vs distance fits
show_angle_distance_curves = True

# PARAMETERS

# For extracting angle vs distance fit
MAX_FITTING_DISTANCE = 20 # [m]
HISTOGRAM_BIN_SPACING = 0.1 # [m]
HISTOGRAM_BINS = np.arange(2.5, 7.0, HISTOGRAM_BIN_SPACING) # [m] bins for comparing histograms

# Approximate calibration parameters
PEAK_OFFSET = 7300 # [ADC counts]
DISTANCE_SCALE = 0.0009993 # [m per ADC count]

# Waveform region for back-reflection extraction
BACKREFLECTION_INDICES = (85, 104) # [ADC counts]
DC_INDICES = (16, 64) # [ADC counts]

# For filtering ADC points
DISTANCE_BOUNDS = (2, 8) # [m] -- Don't consider ADC points outside this reference distance

# Number of Nova channels
N_CHANNELS = 48

# Nova sensor FIR coefficients
FIR_COEFS = [2, 1, 3, 12, 39, 59, 58, 35, 21, 7, 5, 0, 0, 1, 3, 3]

# FUNCTION DEFS

def tx_to_rx_ch(ch_num):
    return int((ch_num + N_CHANNELS / 2) % N_CHANNELS)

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

def compute_distance_elevation(df):
    # Compute distance
    df['distance'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)

    # Compute elevation angle
    df['elevation'] = np.rad2deg(np.arcsin(df['z'] / df['distance']))

    pass

def get_filtered_df(df, ch):
    # Filter by selected channel
    df_sel = df[df.rx_channel == ch]

    # Filter out points beyond max distance
    df_sel = df_sel[df_sel.distance < MAX_FITTING_DISTANCE]

    return df_sel

def get_distance_to_angle_fit(df, ch, plot_result=False):
    df_sel = get_filtered_df(df, ch)

    # Grab data points
    x = df_sel.distance.values
    y = df_sel.elevation.values

    # Fit an arcsin curve to the data
    popt, _ = curve_fit(fit_function, x, y, maxfev=int(10e3))

    # Plot result if request
    if plot_result:
        x_fit = np.linspace(0.95 * min(x), 1.05 * max(x), 1000)
        y_fit = fit_function(x_fit, *popt)

        # Plot result
        fig = plt.figure(figsize=(5,3), dpi=300)
        ax = fig.add_subplot(111)

        ax.scatter(x, y, s=2, alpha=0.2, zorder=3)

        ax.plot(x_fit, y_fit, '-r', zorder=4)

        ax.set_xlabel('Distance [m]')
        ax.set_ylabel('Elevation [deg]')
        ax.set_title(f'Angle curve for TX CH {tx_to_rx_ch(ch)}')

        plt.show()

    return popt

def get_backreflection_strength(adc_waveform, backReflLimits=BACKREFLECTION_INDICES, DClimits=DC_INDICES):
    # Extract DC signal
    dc_value = np.mean(adc_waveform[min(DClimits):max(DClimits)])

    # Extract back-reflection points
    backrefl_values = adc_waveform[min(backReflLimits):max(backReflLimits)]

    # Calculate back-reflection signal
    backrefl_signal = np.sum(backrefl_values - dc_value)

    return backrefl_signal

# PROCESSES

if __name__ == '__main__':

    # Get RX channel list
    rx_channels = [tx_to_rx_ch(tx_ch) for tx_ch in TX_ch_list]

    # Find STDV pcap and load data
    print('Loading STDV data...')
    stdv_file = find_files(data_fldr, stdv_target_str, '.pcap')[0]
    df = pcap_to_df(os.path.join(data_fldr, stdv_file), ch_filter=rx_channels)
    print('Data load complete!')

    # Compute distance and elevation in scene
    compute_distance_elevation(df)

    # Instantiate angle vs distance models for each channel
    angle_models = {}
    dist_histograms = {}
    # Loop through channels
    for tx_channel, rx_channel in zip(TX_ch_list, rx_channels):
        print(f'Finding angle model for TX CH {tx_channel}')
        # Get the best fit for this channel
        fit_params = get_distance_to_angle_fit(df, rx_channel, plot_result=show_angle_distance_curves)
        # Store result
        angle_models[tx_channel] = fit_params

        # Get histogram for syncing distance
        df_sel = get_filtered_df(df, rx_channel)
        ch_histogram, _ = np.histogram(df_sel.distance.values, HISTOGRAM_BINS)
        dist_histograms[tx_channel] = ch_histogram

    # Find ADC files
    ADC_files = find_files(data_fldr, adc_target_str, '.pcap')
    
    all_adc_data = {}
    for tx_channel in TX_ch_list:
        print(f'Working on TX channel {tx_channel}')
        # Find ADC files associated with this channel
        channel_adc_files = find_files(ADC_files, f'ch{tx_channel}', '.pcap')

        channel_data = {}
        for power_level in power_level_list:
            # Find corresponding file 
            power_level_adc_file = find_files(channel_adc_files, f'PL{power_level}', '.pcap')

            if len(power_level_adc_file) == 0:
                print(f'Missing power level {power_level} for channel {tx_channel}')
                continue
            else:
                power_level_adc_file = power_level_adc_file[0]

            # Get the channel and power level
            channel, power_level = extract_values_from_filename(power_level_adc_file)

            assert channel == tx_channel

            power_level_data = []
            power_level_backrefl = []

            # Load ADC pcap data
            print(f'Loading data for PL{power_level}')
            adc_data = read_nova_adc_data(os.path.join(data_fldr, power_level_adc_file))

            # Loop through every waveform in pcap
            for waveform in adc_data:
                try:
                    # Run the hardware accelerater peak detection
                    peak_loc = hwa_dsp_detect(FIR_COEFS, waveform, mask=120, soft_mask=120, thresh2=20)
                except:
                    continue
                # Convert to distance and store
                point_distance = DISTANCE_SCALE * (peak_loc - PEAK_OFFSET)
                if (point_distance > max(DISTANCE_BOUNDS)) or (point_distance < min(DISTANCE_BOUNDS)):
                    continue
                power_level_data.append(point_distance)
                power_level_backrefl.append(get_backreflection_strength(waveform))

            # Get histogram
            power_level_backrefl = np.array(power_level_backrefl)
            power_level_data = np.array(power_level_data)
            power_level_histogram, _ = np.histogram(power_level_data, HISTOGRAM_BINS)

            # Find shift for best histogram agreement
            correlation = np.correlate(dist_histograms[tx_channel], power_level_histogram, mode='full')
            max_index = np.argmax(correlation)
            shift = max_index - (len(power_level_histogram) - 1)

            # Shift measured distances
            power_level_data += shift * HISTOGRAM_BIN_SPACING

            # Filter our points outside of valid distance range
            power_level_data = power_level_data[(power_level_data > min(DISTANCE_BOUNDS)) & (power_level_data < max(DISTANCE_BOUNDS))]

            channel_data[power_level] = (power_level_data, power_level_backrefl)

        all_adc_data[tx_channel] = channel_data

    print('Data loading complete!')


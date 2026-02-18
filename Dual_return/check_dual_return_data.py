import numpy as np
import pandas as pd
import os
from collections import Counter
import re

from scipy.optimize import curve_fit

import sys
package_path = r'..\Nova_near_range_noise'
sys.path.append(os.path.abspath(package_path))

from nova_pcap_tools import adc_pcap_reader as adc
from nova_pcap_tools.stdv_packets import new_STDV_iter

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

data_fldr = r'C:\Users\Logan\Data\Nova\dual_return\prelim_data_20240119\84percentTarget_5m_whiteWall_8m'
adc_file = 'TXch38_newIg_PL18_adc.pcap'
stdv_file = 'TXch38_newIg_PL18_stdv.pcap'

# adc_file = 'txCh38_PL18_50-50signal_adc.pcap'
# stdv_file = 'txCh38_PL18_50-50signal_stdv.pcap'

# Target channel 
tx_ch = 38

# Define distance ranges for each return
first_return_dist_range = (4, 6) # [m]
second_return_dist_range = (7, 9) # [m]

# PARAMETERS

N_CHANNELS = 48
DISTANCE_SCALE = 0.005 # [m per count]

# FUNCTION DEFS

def check_bounds(value, bounds):
    return (value > min(bounds)) & (value < max(bounds))

def tx_to_rx_ch(ch_num):
    return int((ch_num + N_CHANNELS / 2) % N_CHANNELS)

# PROCESSES

if __name__ == '__main__':

    # Load in ADC data
    adc_path = os.path.join(data_fldr, adc_file)
    adc_data = adc.read_nova_adc_data(adc_path)

    # Get mean and 1% to 99% curves
    adc_mean = np.mean(adc_data, axis=0)

    adc_lower = np.percentile(adc_data, 1, axis=0)
    adc_upper = np.percentile(adc_data, 99, axis=0)

    x_values = np.arange(adc_data.shape[1])

    # Plot ADC waveform
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(x_values, adc_mean, c='black', linewidth=1.5, zorder=5)
    ax.fill_between(x_values, adc_lower, adc_upper, color='red', alpha=0.5, zorder=4)

    ax.set_xlim(101, 231)

    ax.set_xlabel('ADC counts')
    ax.set_ylabel('ADC waveform')

    plt.show()

    # Load STDV data
    stdv_path = os.path.join(data_fldr, stdv_file)
    pkts = list(new_STDV_iter(stdv_path))

    # Instantiate results vectors
    first_return_is_dual = []
    second_return_is_dual = []
    all_distances = []

    # Loop through all packets and extract dual return flags
    rx_ch = tx_to_rx_ch(tx_ch)
    for pkt in pkts:
        # Extract reference timestamp
        ts_ref = pkt.reference_timestamp

        # Loop through points
        for pt in pkt.points:

            # Filter by channel number
            if not pt.channel_id == rx_ch:
                continue

            # Get distance of point
            x = pt.x * DISTANCE_SCALE
            y = pt.y * DISTANCE_SCALE
            z = pt.z * DISTANCE_SCALE

            distance = np.sqrt(x**2 + y**2 + z**2)
            all_distances.append(distance)

            if check_bounds(distance, first_return_dist_range):
                first_return_is_dual.append(pt.second_return)
                continue

            if check_bounds(distance, second_return_dist_range):
                second_return_is_dual.append(pt.second_return)
                continue

    # Report results
    print('\nCLOSER RETURN')
    print(f'Number reported = {len(first_return_is_dual)} ({len(first_return_is_dual) / len(all_distances) * 100:.2f}% of points)')
    print(f'Number dual return = {np.sum(first_return_is_dual).astype(int)}')
    print(f'Dual return rate = {np.sum(first_return_is_dual) / len(first_return_is_dual) * 100:.2f}%')

    print('\nFARTHER RETURN')
    print(f'Number reported = {len(second_return_is_dual)} ({len(second_return_is_dual) / len(all_distances) * 100:.2f}% of points)')
    print(f'Number dual return = {np.sum(second_return_is_dual).astype(int)}')
    print(f'Dual return rate = {np.sum(second_return_is_dual) / len(second_return_is_dual) * 100:.2f}%')



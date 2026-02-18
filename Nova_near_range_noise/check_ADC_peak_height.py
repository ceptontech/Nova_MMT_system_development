import numpy as np
import pandas as pd
import os
import re
from tqdm import tqdm

from nova_pcap_tools import adc_packets as adcp
from nova_pcap_tools import adc_pcap_reader as adcr

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

data_fldr = r'\\ct\share\Logan\Nova\NovaB3_LensChar\B3design_ADC_strength\edge_FoVs\MaxEmil_Design\LM20'
data_file = 'ADC_9.75m_3percentWall_CH10_PL27.pcap'

# peak_window = (300, 360) # 17.75m
# peak_window = (200, 240) # 9.75m
peak_window = (80, 100) # Near range
dc_window = (20, 75)

save_csv = True
save_name = 'Measured_NEAR_DISTANCE_adc_return_strengths.csv'

# FUNCTION DEFS

def find_files(directory, string, file_extension):
    # Get all the filenames in the directory.
    if type(directory) == list:
        filenames = directory
    else:
        filenames = os.listdir(directory)

    # Create a list to store the results.
    results = []

    # Iterate over the filenames
    for filename in filenames:
    # Check if the filename contains the requested string.
        if string.lower() in filename.lower():
            # Check if the filename has the requested file extension.
            if filename.endswith(file_extension):
                # Add the filename to the results list.
                results.append(filename)

    # Return the results list.
    return results

# Function to get relative focus position
def extract_channel_number(filename):
    # Regex to find a number followed by 'um', preceded by '_', 'p', or 'm'
    # The regex is case insensitive due to the re.IGNORECASE flag
    pattern = re.compile(r'ch(-?\d+)', re.IGNORECASE)
    
    ch = None
    match = pattern.search(os.path.basename(filename))
    if match:
        # The regex is case insensitive due to the re.IGNORECASE flag
        ch = int(match.group(1))
    
    pl = None
    pattern = re.compile(r'pl(-?\d+)', re.IGNORECASE)
    match = pattern.search(os.path.basename(filename))
    if match:
        # The regex is case insensitive due to the re.IGNORECASE flag
        pl = int(match.group(1))
    
    # Extract the number from the match
    return ch, pl

# Function to get the ADC strength stats for a data file
def get_ADC_stats(data_path, dc_window, peak_window):

    adc_waveform_data = adcr.read_nova_adc_data(data_path)

    # Get DC and peak
    s_adc = adc_waveform_data.mean(axis=0)
    dc_value = s_adc[min(dc_window):max(dc_window)].mean()
    peak_values = adc_waveform_data[:, min(peak_window):max(peak_window)].max(axis=1)
    N_adc = len(peak_values)
    peak_mean = (peak_values - dc_value).mean()
    peak_sigma = peak_values.std()

    return peak_mean, peak_sigma, N_adc

# PROCESSES

if __name__ == '__main__':

    data_path = os.path.join(data_fldr, data_file)

    adc_waveform_data = adcr.read_nova_adc_data(data_path)

    # Plot results
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    for waveform in adc_waveform_data[:10]:
        ax.plot(waveform)

    ax.set_xlim(min(peak_window), max(peak_window))

    plt.show()

    # Get DC and peak
    peak_mean, peak_sigma, N_adc = get_ADC_stats(data_path, dc_window, peak_window)

    # Report results
    print(f'\n Results for:\n{data_file}\n')
    print(f'N = {N_adc} waveforms')
    print(f'Peak mean = {peak_mean:.3f} cts')
    print(f'Peak st. dev. = {peak_sigma:.3f} cts')

    # Find all ADC pcaps in folder
    files = find_files(data_fldr, 'ADC', 'pcap')
    data_set = []
    print('\nStarting batch analysis')
    for file in tqdm(files):
        ch, pl = extract_channel_number(file)

        data_path = os.path.join(data_fldr, file)

        # Get DC and peak
        peak_mean, peak_sigma, N_adc = get_ADC_stats(data_path, dc_window, peak_window)

        data_dict = {
            'ch': ch,
            'pl': pl,
            'peak_mean': peak_mean,
            'peak_sigma': peak_sigma,
            'N': N_adc,
        }
        data_set.append(data_dict)

    # Convert to a data frame
    df = pd.DataFrame(data_set)
    
    # Save if requested
    if save_csv:
        save_path = os.path.join(data_fldr, save_name)
        df_save = df.round(4)
        df_save.to_csv(save_path, index=False, header=True)

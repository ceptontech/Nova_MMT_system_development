import numpy as np
import os
import re
from tqdm import tqdm

import sys
package_path = r'..\Nova_near_range_noise'
sys.path.append(os.path.abspath(package_path))

from nova_pcap_tools import adc_packets as adcp
from nova_pcap_tools import adc_pcap_reader as adcr

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
# Sunlight data
sunlight_fldr = r'H:\Nova\Nova\black_paint_study\SN1068586\outdoor_whiteTarget_sunlight'
# sunlight_fldr = r'H:\Nova\Nova\black_paint_study\SN1068586\outdoor_whiteTarget_sunlight\upside_down'
# No ambient data
noambient_fldr = r'H:\Nova\Nova\black_paint_study\SN1068586\no_ambient'

# Define noise window
noise_window = (400, 1000)

# Channel map location
ch_map_path = r'.\channel_map.csv'

# Define painted and non-painted rows
painted_rows = (0, 3, 4)
nonpainted_rows = (1, 2, 5)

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

def extract_values_from_filename(filepath):
    # Extract the base filename from the file path
    filename = os.path.basename(filepath)

    # Regular expression to find the channel number
    ch_match = re.search(r'ch(\d+(?:-\d+)?)', filename, re.IGNORECASE)
    if ch_match:
        # Replace hyphen with a decimal point and convert to float
        ch_num = int(ch_match.group(1).replace('-', '.'))
    else:
        ch_num = None

    return ch_num

# Function to extract sigma from a pcap
def get_sigma(pcap_path, noise_window):
    # Read in the ADC waveform data
    adc_data = adcr.read_nova_adc_data(pcap_path)

    # Crop to noise window
    noise_data = adc_data[:, min(noise_window): max(noise_window)]

    return np.std(noise_data, axis=1)

# Function to analyze all ADC files in a directory and return a results dictionary
def get_sigma_results(data_fldr):
    # Find all sunligth ADC files
    files = find_files(data_fldr, 'adc', 'pcap')

    # Instantiate results dictionary
    results = {}

    # Loop through all files and extract the sigma distributions
    for file in tqdm(files):
        # Get the channel number
        ch = extract_values_from_filename(file)

        # Get the sigma mean and sigma
        sigmas = get_sigma(os.path.join(data_fldr, file), noise_window)

        results[ch] = (sigmas.mean(), sigmas.std())

    return results

def plot_sigma_heat_map(ch_map, results):
    fig = plt.figure(figsize=(4,4), dpi=300)
    ax = fig.add_subplot(111)

    font_size = 7

    # Configure colormap
    cmap = plt.get_cmap('coolwarm')  # Colormap from blue to red
    norm = plt.Normalize(1.55, 3.3)  # Normalize the colormap scale

    # Loop over the data and create a text and color for each cell
    for i in range(ch_map.shape[0]):
        for j in range(ch_map.shape[1]):
            channel = int(ch_map[i, j])
            value = results.get(channel, "N/A")
            color = 'gray' if value == "N/A" else cmap(norm(value))

            # Draw the rectangle
            rect = plt.Rectangle((j, i), 1, 1, color=color)
            ax.add_patch(rect)

            # Add channel number and value text
            ax.text(j + 0.5, i + 0.35, f'CH{channel}', ha='center', va='center', weight='bold', fontsize=font_size)
            ax.text(j + 0.5, i + 0.65, f'{value:.3f}' if value != "N/A" else "N/A", ha='center', va='center', fontsize=font_size)

    # Set the limits, aspect, and ticks for the plot
    ax.set_xlim(0, ch_map.shape[1])
    ax.set_ylim(0, ch_map.shape[0])
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.invert_yaxis()

    return fig, ax

# Function to extract all sun sigma values for a list of rows
def get_row_values(ch_map, results, row_list):
    row_values = []

    for row in row_list:
        row_ch_list = ch_map[row,:]

        for ch in row_ch_list:
            value = results.get(ch, None)
            if value:
                row_values.append(value)

    return np.array(row_values)



# PROCESSES

if __name__ == '__main__':

    # Load in the channel map 
    ch_map = np.genfromtxt(ch_map_path, delimiter=',')

    # Loop through all sunlight files and extract the sigma distributions
    print('Analyzing sunlight data')
    sunlight_results = get_sigma_results(sunlight_fldr)

    # Loop through all zero ambient files and extract the sigma distributions
    print('Analyzing no ambient data')
    EE_results = get_sigma_results(noambient_fldr)

    sun_sigma_results = {}
    for ch, (total_sigma, _) in sunlight_results.items():
        if ch not in EE_results.keys():
            continue

        EE_sigma = EE_results[ch][0]

        sun_sigma = np.sqrt(total_sigma**2 - EE_sigma**2)
        sun_sigma_results[ch] = sun_sigma

        print(f'CH{ch}: sun σ = {sun_sigma:.3f} (total σ = {total_sigma:.3f}; EE sigma = {EE_sigma:.3f})')

    # Make a heat map plot of sun sigma levels
    fig, ax = plot_sigma_heat_map(ch_map, sun_sigma_results)
    ax.set_title('Sun-induced σ level')

    plt.show()

    # Get all painted values
    painted_sigma = get_row_values(ch_map, sun_sigma_results, painted_rows)
    unpainted_sigma = get_row_values(ch_map, sun_sigma_results, nonpainted_rows)

    # Plot the aggregate painted and unpainted results
    # Calculate means and 2-sigma errors
    means = [np.mean(painted_sigma), np.mean(unpainted_sigma)]
    errors = [2 * np.std(painted_sigma), 2 * np.std(unpainted_sigma)]

    fig = plt.figure(figsize=(3,4), dpi=300)
    ax = fig.add_subplot(111)

    # Create the bar chart with error bars
    ax.bar([0, 1], means, yerr=errors, color=['C0', 'C3'], alpha=0.75, capsize=5, label='Mean ± 2σ')

    # Add individual data points as a strip plot
    jitter = 0.1  # Controls the spread of the strip plot points
    ax.scatter(np.zeros_like(painted_sigma) - 0.25 + np.random.uniform(-jitter, jitter, size=painted_sigma.shape), 
               painted_sigma, s=5, linewidths=0, facecolor='k', label='Array 1 Values')
    ax.scatter(np.ones_like(unpainted_sigma) - 0.25 + np.random.uniform(-jitter, jitter, size=unpainted_sigma.shape), 
               unpainted_sigma, s=5, linewidths=0, facecolor='k', label='Array 2 Values')

    # Set labels and title
    ax.set_xticks([0, 1], ['Painted', 'No Paint'])
    ax.set_ylabel('Sun-induced σ level')
    ax.set_title('Aggregate comparison of channels')

    # Show the plot
    plt.show()

    print(f'\nPainted noise: {painted_sigma.mean():.3f} (σ = {painted_sigma.std():.3f})')
    print(f'unpainted noise: {unpainted_sigma.mean():.3f} (σ = {unpainted_sigma.std():.3f})')


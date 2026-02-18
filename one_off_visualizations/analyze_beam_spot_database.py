import numpy as np
import pandas as pd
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

data_fldr = r'C:\Users\Logan White\OneDrive - Cepton Tech\Documents\technical\projects\Nova_development\ppts\beam_spot_size_study'
data_file = r'beam_size_database.csv'

SN_to_plot = 1068586

use_gaussian = True

COLOR_CYCLE = ('C0', 'C3', 'C1', 'C2', 'C4') * 5
GRID_COLOR = '#DDDDDD'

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

# Function to plot multiple channels beam width data
def plot_beam_widths(df, select):
    fig = plt.figure(figsize=(3,4), dpi=300)
    ax = fig.add_subplot(111)

    # Plot each channel
    for i, ch in enumerate(df['CH'].unique()):
        df_ch = df.loc[df['CH'] == ch]

        x = df_ch.sensor_distance_m.values
        y = df_ch[select].values

        ax.plot(x, y, 'o', c=COLOR_CYCLE[i], markersize=5, zorder=6)
        ax.plot(x, y, '-', c=COLOR_CYCLE[i], linewidth=1.0, alpha=0.5, zorder=5)

    ax.set_ylim(bottom=-0.01, top=0.21)

    # Set labels and title
    ax.set_xlabel('Distance [m]')
    ax.set_ylabel('Beam 1/e² width (1-sided)')

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

    return fig, ax


# PROCESSES

if __name__ == '__main__':

    # Load beam data from csv
    df = pd.read_csv(os.path.join(data_fldr, data_file))

    # Sort by distance
    df = df.sort_values(by='sensor_distance_m')

    # Extract only the desired SN
    df_f = df.loc[df['Sensor_SN'] == SN_to_plot]

    # Pick column selections depending on Gaussian fit or not
    if use_gaussian:
        x_select = 'x_width_gauss'
        z_select = 'z_width_gauss'
    else:
        x_select = 'x_width_raw'
        z_select = 'z_width_raw'    

    # Plot beam data -- HORIZONTAL
    fig, ax = plot_beam_widths(df_f, x_select)
    ax.set_title('Horizontal width')

    plt.show()

    # Plot beam data -- VERTICAL
    fig, ax = plot_beam_widths(df_f, z_select)
    ax.set_title('Vertical width')

    plt.show()



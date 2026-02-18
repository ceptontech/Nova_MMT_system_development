import numpy as np
import pandas as pd
import os
import re
from tqdm import tqdm
from datetime import datetime
import argparse

from nova_pcap_tools import adc_packets as adcp
from nova_pcap_tools import adc_pcap_reader as adcr

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS
default_window = (80, 100) # Near range
default_min_adc = 80
default_max_adc = 100
default_save_name = None
dc_window = (20, 75)

save_csv = True
base_save_name = 'adc_return_strengths.csv'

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

    # Get user specified folder and info
    parser = argparse.ArgumentParser(description="Script to analyze ADC waveform peak height data.")
    parser.add_argument("data_folder", help="Path to the folder containing pcaps")
    parser.add_argument("-n", "--min", help=f"Min ADC counts for target window (def={default_min_adc})", default=default_min_adc)
    parser.add_argument("-x", "--max", help=f"Max ADC counts for target window (def={default_max_adc})", default=default_max_adc)
    parser.add_argument("-s", "--save-name", help="Name to begin the csv filename", default=default_save_name)

    args = parser.parse_args()

    # Get ADC peak window limits
    adc_min = int(args.min)
    adc_max = int(args.max)
    if adc_min >= adc_max:
        raise ValueError('Minimum ADC is not less than maximum ADC')
    peak_window = (adc_min, adc_max)
    
    # Get save name
    save_name = args.save_name

    # Get data location
    data_fldr = args.data_folder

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
            'filename': file,
        }
        data_set.append(data_dict)

    # Convert to a data frame
    df = pd.DataFrame(data_set)
    
    # Save if requested
    if save_csv:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        if save_name:
            save_name_final = save_name + '_' + base_save_name + '_' + timestamp + '.csv'
        else:
            save_name_final = base_save_name + '_' + timestamp + '.csv'
        save_path = os.path.join(data_fldr, save_name_final)
        df_save = df.round(4)
        df_save.to_csv(save_path, index=False, header=True)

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

data_fldr = r'\\ct\share\Gang\Nova\Nova-B3\ADC-Sun-noise'
data_file = 'ADC-4294967295-CLens-TX6-HV127-PL28-sth4-HM180-20240604-T90%.pcap'

sigma_window = (20, 80)

save_csv = True
save_name = 'noise_sigma_levels.csv'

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
    pattern = re.compile(r'tx(-?\d+)', re.IGNORECASE)
    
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

    refl = None
    pattern = re.compile(r't(-?\d+)%', re.IGNORECASE)
    match = pattern.search(os.path.basename(filename))
    if match:
        # The regex is case insensitive due to the re.IGNORECASE flag
        refl = int(match.group(1))

    hv = None
    pattern = re.compile(r'hv(-?\d+)', re.IGNORECASE)
    match = pattern.search(os.path.basename(filename))
    if match:
        # The regex is case insensitive due to the re.IGNORECASE flag
        hv = int(match.group(1))

    if 'clens' in filename.lower():
        lens_design = 'B3C'
    elif 'mlens' in filename.lower():
        lens_design = 'B3M'
    else:
        lens_design = 'NA'
    
    # Extract the number from the match
    return ch, pl, refl, hv, lens_design

# Function to get the ADC strength stats for a data file
def get_ADC_stats(data_path, noise_window):

    adc_waveform_data = adcr.read_nova_adc_data(data_path)

    # # Get DC and peak
    # s_adc = adc_waveform_data.mean(axis=0)
    # dc_value = s_adc[min(dc_window):max(dc_window)].mean()
    # peak_values = adc_waveform_data[:, min(peak_window):max(peak_window)].max(axis=1)
    # N_adc = len(peak_values)
    # peak_mean = (peak_values - dc_value).mean()
    # peak_sigma = peak_values.std()

    sigma_values = adc_waveform_data[:, min(noise_window):max(noise_window)].std(axis=1)
    N_adc = len(sigma_values)
    sigma_mean = sigma_values.mean()
    sigma_sigma = sigma_values.std()

    return sigma_mean, sigma_sigma, N_adc

# PROCESSES

if __name__ == '__main__':

    data_path = os.path.join(data_fldr, data_file)

    adc_waveform_data = adcr.read_nova_adc_data(data_path)

    # Plot results
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    for waveform in adc_waveform_data[:10]:
        ax.plot(waveform)

    ax.set_xlim(min(sigma_window), max(sigma_window))

    plt.show()

    # Get DC and peak
    sigma_mean, sigma_sigma, N_adc = get_ADC_stats(data_path, sigma_window)

    # Report results
    print(f'\n Results for:\n{data_file}\n')
    print(f'N = {N_adc} waveforms')
    print(f'Sigma mean = {sigma_mean:.3f} cts')
    print(f'Sigma st. dev. = {sigma_sigma:.3f} cts')

    # Find all ADC pcaps in folder
    files = find_files(data_fldr, 'ADC', 'pcap')
    data_set = []
    print('\nStarting batch analysis')
    for file in tqdm(files):
        ch, pl, refl, hv, lens_design  = extract_channel_number(file)

        data_path = os.path.join(data_fldr, file)

        # Get DC and peak
        sigma_mean, sigma_sigma, N_adc = get_ADC_stats(data_path, sigma_window)

        data_dict = {
            'ch': ch,
            'pl': pl,
            'lens_design': lens_design,
            'reflectivity': refl,
            'HV_intercept': hv,
            'sigma_mean': sigma_mean,
            'sigma_sigma': sigma_sigma,
            'N': N_adc,
            'filename': file
        }
        data_set.append(data_dict)

    # Convert to a data frame
    df = pd.DataFrame(data_set)
    
    # Save if requested
    if save_csv:
        save_path = os.path.join(data_fldr, save_name)
        df_save = df.round(4)
        df_save.to_csv(save_path, index=False, header=True)

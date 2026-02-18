import numpy as np
import pandas as pd
import os
import argparse

from pcap_processing import tx_to_rx_ch
from heatmap_plotter import plot_RI_heatmap

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
# parent_dir = r'H:\Nova\Nova\spacer_effect_processed_data\1098610-DF60-TD1800-Outdoor-HV115-sth6-HM100-FW312015-SRAX-withSpacerData-20240809'

datasets = {
    '1098602': {
        'noSpacer': r'H:\Nova\Nova\spacer_effect_processed_data\1098602-DF60-TD1800-Outdoor-HV115-sth6-HM100-FW312015-SRAX-withoutSpacerData-20240809',
        'spacer': r'H:\Nova\Nova\spacer_effect_processed_data\1098602-DF60-TD1800-Outdoor-HV115-sth6-HM100-FW312015-SRAX-withSpacerData-20240809',
    },
    '1098610': {
        'noSpacer': r'H:\Nova\Nova\spacer_effect_processed_data\1098610-DF60-TD1800-Outdoor-HV115-sth6-HM100-FW312015-SRAX-withoutSpacerData-20240809',
        'spacer': r'H:\Nova\Nova\spacer_effect_processed_data\1098610-DF60-TD1800-Outdoor-HV115-sth6-HM100-FW312015-SRAX-withSpacerData-20240809',
    }
}

# Target distance
t_distance = 18.0 # [m]
t_distance_tol = 2 # [m]

# Heatmap settings
vmin = 0.7
vmax = 1.03

# PARAMETERS

CH_GROUPS = (
    (11, 14, 34, 39),
    (26, 31, 19, 22),
    (3, 42, 47, 6),
    (1, 4, 45, 40),
    (24, 29, 20, 17),
    (9, 12, 37, 32),
    (0, 5, 44, 41),
    (25, 28, 21, 16),
    (8, 13, 36, 33),
    (2, 7, 46, 43),
    (27, 30, 23, 18),
    (10, 15, 38, 35),
)

# FUNCTIONS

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

def find_all_directories(directory_path):
    # List to store the names of all directories
    all_directories = []

    # Iterate over the items in the directory
    for item in os.listdir(directory_path):
        # Construct the full path of the item
        item_path = os.path.join(directory_path, item)

        # Check if the item is a directory
        if os.path.isdir(item_path):
            all_directories.append(item)

    return all_directories

# Check all data and construct data frame
def postprocess_df(parent_dir: str, distance: float, distance_tol: float) -> pd.DataFrame:
    # Find all sub-folders in parent directory
    sub_dirs = find_all_directories(parent_dir)

    # Instantiate dictionary list
    dict_list = []

    # Loop through all csv files in sub-directories
    for sub_dir in sub_dirs:
        sub_dir_path = os.path.join(parent_dir, sub_dir)
        # Fine all csv files with fixed PL data
        files = find_files(sub_dir_path, 'PL', 'csv')
        # Loop through csv and extract quantities of interest
        for file in files:
            data_path = os.path.join(sub_dir_path, file)
            df_file = pd.read_csv(data_path, header=0)

            # Calculate the PD
            df_valid = df_file.loc[df_file.distance_m.between(distance - distance_tol, distance + distance_tol)]
            N_valid = len(df_valid)
            N_total = len(df_file)
            PD_value = N_valid / N_total

            # Collection information for this entry
            data_dict = {
                'rx_ch': df_valid.rx_channel.values[0],
                'PL': df_valid.power_level.values[0],
                'PD': PD_value,
                'N_total': N_total,
                'mean_S': df_valid.intensity.mean(),
                'sigma_S': df_valid.intensity.std(),
            }
            dict_list.append(data_dict)

    return pd.DataFrame(dict_list)

# Function to process sensor data
def process_sensor_data(spacer_dir, noSpacer_dir, distance: float, distance_tol: float) -> pd.DataFrame:
    # Load in data
    df_spacer = postprocess_df(spacer_dir, distance, distance_tol)
    df_noSpacer =postprocess_df(noSpacer_dir, distance, distance_tol)
    # Merge data frames
    df = pd.merge(df_spacer, df_noSpacer, on=['rx_ch', 'PL'], suffixes=['_spacer', '_noSpacer'])
    return df

# Function to load all given data
def load_data(datasets, distance: float, distance_tol: float) -> dict:
    # Instantiate output
    output_dict = {}

    # Loop through each input dataset
    for sensor, data in datasets.items():
        df_sensor = process_sensor_data(data['spacer'], data['noSpacer'], distance, distance_tol)
        output_dict[sensor] = df_sensor

    return output_dict

# Function to extract relative illumination dictionaries
def extract_ch_map_RI(df: pd.DataFrame, min_PD: float=0.7, min_mean:float=40, max_mean: float=250):
    # Instantiate output dictionary
    output_dict = {}

    # Filter by PD and signal requirements
    df_filt = df.loc[
        df.mean_S_noSpacer.between(min_mean, max_mean) & (df.PD_noSpacer > min_PD)
    ]

    # Loop through all channels
    for ch in df.rx_ch.unique():
        df_ch = df_filt.loc[df_filt.rx_ch == ch]
        if len(df_ch) == 0:
            continue

        # Compute relative illumination
        transmission = np.mean(df_ch.mean_S_spacer.values / df_ch.mean_S_noSpacer.values)
        output_dict[ch] = np.sqrt(transmission)

    return output_dict
    
# Function to generate RI dictionaries for each dataset
def get_RI_dicts(datasets: dict, **kwargs):
    # Instantiate output dict
    output_dict = {}

    # Loop through datasets and generate RI dictionaries
    for sensor, df in datasets.items():
        RI_dict = extract_ch_map_RI(df, **kwargs)
        output_dict[sensor] = RI_dict

    return output_dict

# Function to generate a symmetry aggregration of all data
def aggregate_with_symmetry(RI_data: dict) -> dict:
    # Instantiate output dict
    output_dict = {}

    # Loop through all channel groups
    for ch_group in CH_GROUPS:
        ch_group_RI_values = []
        # Loop through all data sets
        for _, RI_dict in RI_data.items():
            for ch in ch_group:
                RI_value = RI_dict.get(ch, None)
                if RI_value:
                    ch_group_RI_values.append(RI_value)
        if len(ch_group_RI_values) == 0:
            continue

        # Take average if valid data was found and apply it to all channels in symmetry group
        RI_mean = np.mean(ch_group_RI_values)
        for ch in ch_group:
            output_dict[ch] = RI_mean

    return output_dict

# PROCESSES

results = load_data(datasets, t_distance, t_distance_tol)

RI_values = get_RI_dicts(results)

# Loop through each dataset and make heatmaps
for sensor, RI_dict in RI_values.items():
    fig, ax = plot_RI_heatmap(RI_dict, vmin=vmin, vmax=vmax)
    ax.set_title(f'Data from {sensor}', fontsize=12, fontweight='bold')
    plt.show()

# Make an aggregate heatmap based on symmetry enforcement
RI_dict = aggregate_with_symmetry(RI_values)
fig, ax = plot_RI_heatmap(RI_dict, vmin=vmin, vmax=vmax)
ax.set_title(f'Baffle effect RI measurements', fontsize=12, fontweight='bold')
plt.show()

# Plot proposed RI map
df_prop = pd.read_csv(r'.\proposed_RI_values.csv', header=0)
proposed_dict = df_prop.set_index('rx_ch')['RI_value'].to_dict()
RI_dict = aggregate_with_symmetry({'placeholder': proposed_dict})
fig, ax = plot_RI_heatmap(RI_dict, vmin=vmin, vmax=vmax)
ax.set_title(f'Proposed baffle effect RI map', fontsize=12, fontweight='bold')
plt.show()

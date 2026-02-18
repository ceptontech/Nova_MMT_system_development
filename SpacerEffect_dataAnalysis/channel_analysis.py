import numpy as np
import pandas as pd
pd.options.mode.chained_assignment = None  # default='warn'
import os
import sys
from datetime import datetime
from copy import deepcopy
import pickle
from enum import Enum, auto

from data_definitions import AnalysisConfig, ChannelResult
from estimate_target_center import filter_by_distance
from heatmap_plotter import plot_heatmap
import pcap_processing as pcap

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# ENUM DEFS

class AnalysisType(Enum):
    SINGLE_CHANNEL = auto()
    SINGLE_SENSOR = auto()
    BATCH = auto()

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

def save_objects_to_pickle(file_path, obj_list):
    """
    Save a list of objects to a pickle file.
    
    Parameters:
    file_path (str): The path to the pickle file.
    obj_list (list): The list of objects to save.
    """
    with open(file_path, 'wb') as file:
        pickle.dump(obj_list, file)

def load_objects_from_pickle(file_path):
    """
    Load a list of objects from a pickle file.
    
    Parameters:
    file_path (str): The path to the pickle file.
    
    Returns:
    list: The list of loaded objects.
    """
    with open(file_path, 'rb') as file:
        obj_list = pickle.load(file)
    return obj_list

# Single channel analysis
def single_channel_analysis(data_path, config: AnalysisConfig):
    # Generate a copy of the config to reassign the save directory
    dir_name = os.path.basename(os.path.dirname(data_path))
    config = deepcopy(config)
    channel_save_folder = os.path.join(config.save_folder, dir_name)
    pcap.ensure_directory_exists(channel_save_folder)
    config.save_folder = channel_save_folder
    ch, power_level = pcap.extract_pcap_info(data_path)

    # Run processing
    result = pcap.process_pcap(data_path, config)

    df_PL = result.roi_data.loc[result.roi_data.power_level == power_level]
    N_pl = len(df_PL)

    if N_pl == 0:
        print(f'WARNING: No points found at PL{power_level} for Rx CH{result.channel}')
        result.PL31_fraction = 0
        result.N_PL31 = 0
        return result
    if N_pl < 50:
        print(f'WARNING: PL{power_level} population is low (N={N_pl}) for Rx CH{result.channel}')

    df_target = filter_by_distance(df_PL, config)

    N_valid = len(df_target)
    N_invalid = N_pl - N_valid
    PD = 100 * N_valid / (N_valid + N_invalid) # [%]

    # Update channel result
    result.N_PL31 = N_pl
    result.N_valid = N_valid
    result.N_invalid = N_invalid
    result.PD = PD
    result.PL31_fraction = 0

    # Report to user
    print(f'PD = {PD:.1f}% (N = {N_pl} total)')

    return result

# Sensor batch of channels
def sensor_analysis(sensor_directory, config: AnalysisConfig):
    dir_name = os.path.basename(sensor_directory)
    # Find all pcap files in directory
    files = find_files(sensor_directory, 'Rx', 'pcap')
    print(f'Inspecting data folder:\n{dir_name}')
    print(f'Found {len(files)} files...')

    # Generate a copy of the config to reassign the save directory
    config = deepcopy(config)
    sensor_save_folder = os.path.join(config.save_folder, dir_name)
    pcap.ensure_directory_exists(sensor_save_folder)
    # config.save_folder = sensor_save_folder

    # Update distance if it wasn't provided
    if config.target_distance is None:
        filename_distance = pcap.extract_targetDistance(dir_name)
        config.target_distance = filename_distance

    # Instantiate output variales
    results_list = []
    csv_list = []

    # Loop through individual channel files
    for i, file in enumerate(files):
        ch = pcap.get_channel_number(file)
        print(f'\nWorking on Rx CH{ch} ({i+1} of {len(files)})...')
        data_path = os.path.join(sensor_directory, file)

        try:
            result = single_channel_analysis(data_path, config)

            if result.N_PL31 > 0:
                csv_dict = {
                    'Rx_channel': ch ,
                    'PD': result.PD ,
                    'N_total': result.N_PL31 ,
                    'N_detected': result.N_valid ,
                    'N_invalid': result.N_invalid ,
                    'PL31_fraction': result.PL31_fraction ,
                }
                csv_list.append(csv_dict)

            results_list.append(result)

        except Exception as e:
            print(f'Error processing Rx CH{ch}: {e}')
            print(f'Skipping CH{ch}!')

    # Data frame to save
    df_save = pd.DataFrame(csv_list)

    # Plot heatmap
    fig, ax = plot_heatmap(df_save)
    ax.set_title(dir_name, fontsize=6)

    if config.save_folder:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

        try:
            # Save csv of channel PD results
            save_name = f'{dir_name}_{timestamp}.csv'
            save_path = os.path.join(sensor_save_folder, save_name)
            df_save = df_save.round(4)
            df_save.to_csv(save_path, header=True, index=False)

            # Save pickle of results objects
            save_name = f'{dir_name}_{timestamp}.pkl'
            save_path = os.path.join(sensor_save_folder, save_name)
            save_objects_to_pickle(save_path, results_list)

            # Save PD heatmap
            save_name = f'{dir_name}_{timestamp}.png'
            pcap.save_figure(fig, save_name, sensor_save_folder)

        except Exception:
            print('File save error. Using truncated save names.')
            # Save csv of channel PD results
            save_name = f'csv_{timestamp}.csv'
            save_path = os.path.join(sensor_save_folder, save_name)
            df_save = df_save.round(4)
            df_save.to_csv(save_path, header=True, index=False)

            # Save pickle of results objects
            save_name = f'data_{timestamp}.pkl'
            save_path = os.path.join(sensor_save_folder, save_name)
            save_objects_to_pickle(save_path, results_list)

            # Save PD heatmap
            save_name = f'heatmap_{timestamp}.png'
            pcap.save_figure(fig, save_name, sensor_save_folder)


    if config.show_heatmap:
        plt.show()
    else:
        plt.close(fig)

    return results_list


# Batch of sensors
def batch_analysis(batch_directory, config: AnalysisConfig):
    print(f'Checking for data folders in:\n{batch_directory}\n...')

    # Find all candidate folders
    subfolders = find_all_directories(batch_directory)
    if len(subfolders) == 0:
        raise ValueError('No sub-directories found.')
    
    # Report to the user
    print(f'\nFound {len(subfolders)} data folders:')
    for fldr in subfolders:
        print(fldr)
    
    resp = input('\nWould you like to run batch processing on these folder? (y or Y)\n')
    if not resp.lower() in ('y', 'yes'):
        sys.exit()

    # Keep track of successes and failures
    successes = []
    failures = []

    # Loop through all sub-folders and run batch processing
    for i, dir_name in enumerate(subfolders):
        # Create full path
        data_fldr = os.path.join(batch_directory, dir_name)

        print('\n' + '=' * 80)
        print(f'Working on folder #{i+1} of {len(subfolders)}:')
        print(f'{dir_name}')
        print('=' * 80 + '\n')

        try:
            # Run sensor analysis
            _ = sensor_analysis(data_fldr, config)

            print(f'\nBatch processing complete for sub-folder #{i+1} of {len(subfolders)}:')
            print(f'{dir_name} \n')
            successes.append(dir_name)

        except Exception as e:
            print(f'ERROR — folder generated exception:\n{e}')
            print('\nSkipping this folder...\n')
            failures.append(dir_name)

    # Report completion
    print('\nBatch of batch processes COMPLETE!!!')
    print(f'{len(subfolders)} folders analyzed')
    print(f'\n{len(successes)} SUCCESSES:')
    if len(successes) == 0:
        print('NONE')
    else:
        for fldr in successes:
            print(fldr)
    print(f'\n{len(failures)} FAILURES:')
    if len(failures) == 0:
        print('NONE')
    else:
        for fldr in failures:
            print(fldr)

    return None


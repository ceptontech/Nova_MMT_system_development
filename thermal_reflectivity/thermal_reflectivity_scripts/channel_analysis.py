import numpy as np
import pandas as pd
pd.options.mode.chained_assignment = None  # default='warn'
import os
import sys
from datetime import datetime
from copy import deepcopy
from enum import Enum, auto
from tqdm import tqdm
from dataclasses import asdict
import json

from data_definitions import AnalysisConfig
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

def find_all_pcaps(directory):
    file_extension = 'pcap'
    # Get all the filenames in the directory.
    if type(directory) == list:
        filenames = directory
    else:
        filenames = os.listdir(directory)

    # Create a list to store the results.
    results = []

    # Iterate over the filenames
    for filename in filenames:
        # Check if the filename has the requested file extension.
        if filename.endswith(file_extension) and ('srax' in filename.lower()):
            # Add the filename to the results list.
            results.append(filename)

    # Return the results list.
    return results

def make_save_path(base_name, config: AnalysisConfig) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M")
    save_name = f'{base_name}_{timestamp}.csv'
    if not config.save_name is None:
        save_name = config.save_name + '_' + save_name
    save_path = os.path.join(config.save_folder, save_name)
    return save_path

def calculate_r_squared(x, y):
    # Fit a linear regression line (degree 1 polynomial)
    coefficients = np.polyfit(x, y, 1)  # Returns slope and intercept
    
    # Calculate the predicted y values based on the linear fit
    y_pred = np.polyval(coefficients, x)
    
    # Compute the total sum of squares (SS_tot) and the residual sum of squares (SS_res)
    ss_tot = np.sum((y - np.mean(y)) ** 2)  # Total sum of squares
    ss_res = np.sum((y - y_pred) ** 2)      # Residual sum of squares
    
    # Compute R-squared
    r_squared = 1 - (ss_res / ss_tot)
    
    return r_squared

def document_config(data_path, config: AnalysisConfig) -> dict:
    # Convert the config object to a dictionary
    config_dict = asdict(config)
    # Append the target data path
    config_dict['data_path'] = data_path
    return config_dict

def save_config(save_dict: dict, save_path: str):
    with open(save_path, 'w') as json_file:
        json.dump(save_dict, json_file, indent=4)
    pass

def load_config_inputs(load_path) -> dict:
    with open(load_path, 'r') as json_file:
        loaded_data: dict = json.load(json_file)
    return loaded_data

def postprocess_data(df: pd.DataFrame, config: AnalysisConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Prepare the point data frame for output
    df_points = df.copy()
    df_points['Used_in_fit'] = False
    df_points['SignalMeanRaw'] = df_points['SignalMean']
    df_points['SignalStdRaw'] = df_points['SignalStd']
    df_points['FitIndex'] = None
    df_points['Slope_laser'] = None
    df_points['Offset_laser'] = None
    df_points['Slope_apd'] = None
    df_points['Offset_apd'] = None
    df_points['Slope_avg'] = None
    df_points['Offset_avg'] = None

    # Instantiate the list for the trend data frame output
    trend_data_list = []

    # Loop over all power level subsets
    columns_for_grouping = ['SerialNumber', 'Rx_ch', 'TargetReflectivity', 'TargetDistance', 'PowerLevel']
    grouped = df_points.groupby(columns_for_grouping)
    fit_index = 0
    for group_values, group_df in grouped:
        # Apply filtering
        used_in_fit = (group_df.InvalidFraction < config.max_invalid_rate) & (group_df.SaturatedFraction < config.max_saturated_rate)
        df_points.loc[group_df.index, 'Used_in_fit'] = used_in_fit
        df_trend = group_df.loc[used_in_fit]
        
        # If no trend is possible, default to normalizing by closest to pivot
        no_trend_pivot_idx = (group_df['Temperature_laser'] - config.pivot_temperature).abs().idxmin()
        no_trend_pivot_signal = group_df.loc[no_trend_pivot_idx, 'SignalMeanRaw']
        if len(df_trend) < 2:
            df_points.loc[group_df.index, 'SignalMean'] /= no_trend_pivot_signal
            df_points.loc[group_df.index, 'SignalStd'] /= no_trend_pivot_signal
            continue # Skip trend finding due to insufficient points

        # Find linear trends for different temperatures

        # Laser temperature
        pFit_laser = np.polyfit(df_trend.Temperature_laser.values, df_trend.SignalMean.values, deg=1)
        slope_laser = pFit_laser[0]
        offset_laser = pFit_laser[1]
        Rsq_laser = calculate_r_squared(df_trend.Temperature_laser.values, df_trend.SignalMean.values)

        # APD temperature
        pFit_apd = np.polyfit(df_trend.Temperature_apd.values, df_trend.SignalMean.values, deg=1)
        slope_apd = pFit_apd[0]
        offset_apd = pFit_apd[1]
        Rsq_apd = calculate_r_squared(df_trend.Temperature_apd.values, df_trend.SignalMean.values)

        # Average temperature
        pFit_avg = np.polyfit(df_trend.Temperature_avg.values, df_trend.SignalMean.values, deg=1)
        slope_avg = pFit_avg[0]
        offset_avg = pFit_avg[1]
        Rsq_avg = calculate_r_squared(df_trend.Temperature_avg.values, df_trend.SignalMean.values)

        # Determine pivot value for normalization
        if config.use_linear_fit:
            pivot_signal = np.polyval(pFit_laser, config.pivot_temperature)
        else:
            pivot_signal = no_trend_pivot_signal
        
        # Normalize points in by pivot value
        if pivot_signal < 1: pivot_signal = 1
        df_points.loc[group_df.index, 'SignalMean'] /= pivot_signal
        df_points.loc[group_df.index, 'SignalStd'] /= pivot_signal

        # Save fit index and slope/offset
        df_points.loc[group_df.index, 'FitIndex'] = fit_index
        df_points.loc[group_df.index, 'Slope_laser'] = slope_laser / pivot_signal
        df_points.loc[group_df.index, 'Offset_laser'] = offset_laser / pivot_signal
        df_points.loc[group_df.index, 'Slope_apd'] = slope_apd / pivot_signal
        df_points.loc[group_df.index, 'Offset_apd'] = offset_apd / pivot_signal
        df_points.loc[group_df.index, 'Slope_avg'] = slope_avg / pivot_signal
        df_points.loc[group_df.index, 'Offset_avg'] = offset_avg / pivot_signal

        # Collect data for the trend output
        trend_data = {
            'FitIndex': fit_index ,
            'SerialNumber': group_values[0] ,
            'Rx_ch': group_values[1] ,
            'TargetDistance': group_values[3] ,
            'TargetReflectivity': group_values[2] ,
            'PowerLevel': group_values[4] ,
            'Slope_laser': slope_laser / pivot_signal ,
            'Offset_laser': offset_laser / pivot_signal ,
            'Rsquared_laser': Rsq_laser ,
            'Slope_apd': slope_apd / pivot_signal ,
            'Offset_apd': offset_apd / pivot_signal ,
            'Rsquared_apd': Rsq_apd ,
            'Slope_avg': slope_avg / pivot_signal ,
            'Offset_avg': offset_avg / pivot_signal ,
            'Rsquared_avg': Rsq_avg ,
            'N_points': len(df_trend) ,
            'min_temp': df_trend.Temperature_laser.min() ,
            'max_temp': df_trend.Temperature_laser.max() ,
            'scale_factor': pivot_signal ,
        }
        trend_data_list.append(trend_data)

        fit_index += 1 # Increment fit index and go to next loop iteration

    df_trend = pd.DataFrame(trend_data_list)

    # Fix typing on point slope/offset columns
    fields_to_fix = ['Slope_laser', 'Offset_laser', 'Slope_apd', 'Offset_apd', 'Slope_avg', 'Offset_avg']
    for field in fields_to_fix:
        df_points[field] = pd.to_numeric(df_points[field], errors='coerce')
    df_points['Used_in_fit'] = df_points['Used_in_fit'].astype(int)

    return df_points, df_trend

# Single channel analysis
def single_channel_analysis(data_path, config: AnalysisConfig):
    # Run processing
    result = pcap.process_pcap(data_path, config)

    # Report to user if requested
    if config.verbose:
        print(f'Analyzed pcap: {data_path}')
        print('Analysis results:')
        for key, value in result.items():
            if type(value) is float:
                value = np.round(value, 4)
            print(f'{key}: {value}')

    if config.display_plots:
        plt.show()
    else:
        plt.close('all')

    return result


# Batch of sensors
def batch_analysis(folder_list: list, config: AnalysisConfig):
    # Count all pcaps in each folder in the list
    N_pcaps = 0 
    for fldr in folder_list:
        N_pcaps += len(find_all_pcaps(fldr))

    # Instantiate results list
    print('Processing pcaps...')
    results_list = []
    with tqdm(total=N_pcaps) as pbar:
        for fldr in folder_list:
            pcaps = find_all_pcaps(fldr)
            # Loop through each pcap
            for pcap_file in pcaps:
                pcap_path = os.path.join(fldr, pcap_file)
                try:
                    result = single_channel_analysis(pcap_path, config)

                    results_list.append(result)
                except Exception as e:
                    pass

                pbar.update(1)

    print('Postprocessing data...')
    # Make data frame of points
    df = pd.DataFrame(results_list)

    # Postprocess data
    df_points, df_trend = postprocess_data(df, config)
    print('Data processing complete!!!')

    # Save data if requested
    if not config.save_folder is None:
        pcap.ensure_directory_exists(config.save_folder)
        # Data points
        df_points_save = df_points.round(5)
        points_save_path = make_save_path('ThermalDataPoints', config)
        df_points_save.to_csv(points_save_path, index=False, header=True)
        # Data trends
        df_trend_save = df_trend.round(5)
        trend_save_path = make_save_path('ThermalDataTrends', config)
        df_trend_save.to_csv(trend_save_path, index=False, header=True)
        print(f'Data points and trend data saved to:\n{config.save_folder}')
        # Save input config
        config_dict = document_config(folder_list, config)
        config_save_path = make_save_path('InputConfig', config)
        config_save_path = os.path.splitext(config_save_path)[0] + '.json'
        save_config(config_dict, config_save_path)

    return points_save_path


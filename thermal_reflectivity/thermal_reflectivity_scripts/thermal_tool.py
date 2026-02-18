import numpy as np
import os
from typing import Callable

from data_definitions import AnalysisConfig
import channel_analysis as ca
from trendplot import generate_fit_plots

import argparse

# GET DEFAULT SAVE LOCATION

with open(r'.\default_save_folder.txt', 'r') as file:
    default_save_folder = file.readline().strip()

if default_save_folder == 'DEFAULT':
    home_dir = os.path.expanduser('~')
    default_save_folder = os.path.join(home_dir, 'Documents', 'PD_Data')

MAKE_PLOTS = False

# BASIC CONFIG DEFINITIONS

# For single channel analysis
single_channel_config = AnalysisConfig(
    Rx_ch = 14, # Default Rx channel to analyze
    N_frames = 100 , # Max number of frames to analyze
    target_distance = None , # [m]
    target_distance_tolerance = 2.0 , # [m]
    roi_size = (350, 350) , # (x width, z height) [enc counts]
    roi_center = (0, 0) , # (x0, z0) [enc counts]
    use_linear_fit = False ,
    pivot_temperature = 45.0 , # [degC]
    make_plots = True ,
    display_plots = True ,
    verbose = True , 
    save_folder = default_save_folder ,
)

# For batch analysis
batch_config = AnalysisConfig(
    Rx_ch = 14, # Default Rx channel to analyze
    N_frames = 100 , # Max number of frames to analyze
    target_distance = None , # [m]
    target_distance_tolerance = 2.0 , # [m]
    roi_size = (350, 350) , # (x width, z height) [enc counts]
    roi_center = (0, 0) , # (x0, z0) [enc counts]
    use_linear_fit = False ,
    pivot_temperature = 45.0 , # [degC]
    make_plots = False ,
    display_plots = False ,
    verbose = False ,
    save_folder = default_save_folder ,
)

# FUNCTION DEFS

def read_lines_into_list(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()  # Reads all lines into a list
    
    # Optionally, strip newline characters at the end of each line
    return [line.strip() for line in lines]

def parse_json(file_path:str) -> tuple[list,AnalysisConfig]:
    config_dict = ca.load_config_inputs(file_path)
    # Grab folder list
    fldr_list = config_dict['data_path']
    # Remove folder list -- It's not a valid attribute for AnalysisConfig
    del config_dict['data_path']
    # Generate config
    config = AnalysisConfig(**config_dict)
    return fldr_list, config


# GET USER INPUTS

parser = argparse.ArgumentParser(description="Script to analyze SRAX data for PD performance.")
parser.add_argument("data_path", help="Path to folder or pcap file for analysis")
parser.add_argument("-c", "--channel", help="Rx Channel number (default=14)", default=None)
parser.add_argument("-o", "--output", help="Folder to save output data to", default=None)
parser.add_argument("-n", "--name", help="Name to append onto saved filenames", default=None)

parser.add_argument("-x", "--roi-x", help="Horizontal roi center (x0) [encoder counts] (default=0)", default=None)
parser.add_argument("-z", "--roi-z", help="Vertical roi center (z0) [encoder counts] (default=0)", default=None)
parser.add_argument("-w", "--roi-width", help="Horizontal roi full width [encoder counts] (default=350)", default=None)
parser.add_argument("-g", "--roi-height", help="Vertical roi full height [encoder counts] (default=350)", default=None)
parser.add_argument("-d", "--distance", help="Target distance [m]", default=None)
parser.add_argument("-t", "--target-distance-tolerance", help="Target +/- distance tolerance [m]", default=None)
parser.add_argument("-q", "--max-invalid-rate", help="Maximum allowable invalid point rate (default=0.05)", default=None)
parser.add_argument("-r", "--max-saturated-rate", help="Maximum allowable saturated point rate (default=0.10)", default=None)
parser.add_argument("-p", "--pivot-temp", help="Normalization temperature [degC] (default = 45)", default=None)
parser.add_argument("-s", "--use-linear-trend", action='store_true', help="Flag to interpolate normalization from linear trend", default=None)
parser.add_argument("--plots", action='store_true', help="Flag to generate plots of fits", default=None)

def main(args):
    # Determine what type of analysis is needed 
    if os.path.isfile(args.data_path): # Check if target is a single pcap
        file_ext = os.path.splitext(args.data_path)[1]

        if 'pcap' in file_ext.lower():
            analysis_type = ca.AnalysisType.SINGLE_CHANNEL
            print(f'Input data path:\n{args.data_path}\nWas identified as SINGLE CHANNEL pcap data...\n')
            config = single_channel_config
        if 'json' in file_ext.lower():
            analysis_type = ca.AnalysisType.BATCH
            print(f'Input data path:\n{args.data_path}\nWas identified as json file for BATCH analysis...\n')
            folder_list, config = parse_json(args.data_path)
            print('Will analyze data from the following folders:')
            for fldr in folder_list:
                print(fldr)
            print('\n')
        elif 'txt' in file_ext.lower():
            analysis_type = ca.AnalysisType.BATCH
            folder_list = read_lines_into_list(args.data_path)
            folder_list = list(set(folder_list)) # Remove duplicate folder paths
            print(f'Input data path:\n{args.data_path}\nWas identified as a folder list for BATCH analysis...')
            print('Will analyze data from the following folders:')
            for fldr in folder_list:
                print(fldr)
            print('\n')
            config = batch_config
            config.save_name = os.path.splitext(os.path.basename(args.data_path))[0]
        else:
            raise ValueError(f'Input data location has invalid file type: {file_ext} (must be .pcap or .txt)')
        
    else:
        analysis_type = ca.AnalysisType.BATCH
        config = batch_config
        n_pcaps_in_folder = len(ca.find_all_pcaps(args.data_path))
        config.save_name = os.path.basename(args.data_path)

        if n_pcaps_in_folder > 0: # User gave a folder with pcaps in it
            print(f'Input data path:\n{args.data_path}\nWas identified as a folder containing pcaps...')
            print('Running processing only on the pcaps in this folder...\n')
            folder_list = [args.data_path]
            
        else:
            # Check all sub-directories for pcaps and analyze the ones that have them
            sub_dirs = ca.find_all_directories(args.data_path)

            folder_list = []
            for sub_dir in sub_dirs:
                sub_dir_path = os.path.join(args.data_path, sub_dir)
                n_pcaps_in_folder = len(ca.find_all_pcaps(sub_dir_path))
                if n_pcaps_in_folder > 0:
                    folder_list.append(sub_dir_path)
            
            if len(folder_list) == 0:
                raise ValueError('No valid pcaps found in sub-directories. Terminating without analysis.')
            
            print(f'Input data path:\n{args.data_path}\nWas identified as a parent folder for BATCH analysis...')
            print('Will analyze data from the following folders:')
            for fldr in folder_list:
                print(fldr)
            print('\n')

    # Extract user inputs
    data_path = args.data_path
    if args.output:
        config.save_folder = args.output
        print(f'Save folder override: {args.output}')
    if args.name:
        config.save_name = args.name
        print(f'Save name override: {args.name}')
    if args.channel:
        config.Rx_ch = int(args.channel)
        print(f'Rx channel override: {args.channel}')
    if args.roi_x:
        config.roi_center = (int(args.roi_x), config.roi_center[1])
        print(f'RoI x center override: x0 = {args.roi_x} encoder counts')
    if args.roi_z:
        config.roi_center = (config.roi_center[0], int(args.roi_z))
        print(f'RoI z center override: z0 = {args.roi_z} encoder counts')
    if args.roi_width:
        config.roi_size = (int(args.roi_width), config.roi_size[1])
        print(f'RoI x full width override: {int(args.roi_width)} encoder counts')
    if args.roi_height:
        config.roi_size = (config.roi_size[0], int(args.roi_height))
        print(f'RoI z full height override: {int(args.roi_height)} encoder counts')
    if args.distance:
        config.target_distance = float(args.distance)
        print(f'Target distance override: {args.distance} m')
    if args.target_distance_tolerance:
        config.target_distance_tolerance = float(args.target_distance_tolerance)
        print(f'Target distance tolerance override: {args.target_distance_tolerance} m')
    if args.pivot_temp:
        config.pivot_temperature = float(args.pivot_temp)
        print(f'Pivot temperature override: {float(args.pivot_temp)}°C')
    if args.use_linear_trend:
        config.use_linear_fit = True
        print(f'Parameter override: Interpolate normalization at pivot from linear trend')
    if args.max_invalid_rate:
        config.max_invalid_rate = float(args.max_invalid_rate)
        print(f'Max invalid point rate override: {float(args.max_invalid_rate)}')
    if args.max_saturated_rate:
        config.max_saturated_rate = float(args.max_saturated_rate)
        print(f'Max saturated point rate override: {float(args.max_saturated_rate)}')
    if args.plots:
        print('Generating fit plots by request.')
        MAKE_PLOTS = True

    # Run appropriate analysis
    if analysis_type is ca.AnalysisType.SINGLE_CHANNEL:
        _ = ca.single_channel_analysis(data_path, config)
    elif analysis_type is ca.AnalysisType.BATCH:
        data_output = ca.batch_analysis(folder_list, config)
        if MAKE_PLOTS:
            generate_fit_plots(data_output)
    else:
        raise ValueError("Error: invalid analysis type. Execution failed.")
    


if __name__ == '__main__':

    args = parser.parse_args()

    main(args)

    
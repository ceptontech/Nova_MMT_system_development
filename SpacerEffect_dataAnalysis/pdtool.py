import numpy as np
import os
from typing import Callable

from data_definitions import AnalysisConfig
import channel_analysis as ca

import argparse

# GET DEFAULT SAVE LOCATION

with open(r'.\default_save_folder.txt', 'r') as file:
    default_save_folder = file.readline().strip()

if default_save_folder == 'DEFAULT':
    home_dir = os.path.expanduser('~')
    default_save_folder = os.path.join(home_dir, 'Documents', 'PD_Data')

# BASIC CONFIG DEFINITIONS

# For single channel analysis
single_channel_config = AnalysisConfig(
    N_frames = 100 , # Max number of frames to analyze
    target_distance = None , # [m]
    target_distance_tolerance = 1 , # [m]
    roi_size = (350, 350) , # (x width, z height) [enc counts]
    show_clusters = True ,
    make_plots = True ,
    display_plots = True ,
    show_heatmap = False ,
    save_folder = default_save_folder ,
)

# For sensor analysis
sensor_config = AnalysisConfig(
    N_frames = 100 , # Max number of frames to analyze
    target_distance = None , # [m]
    target_distance_tolerance = 1 , # [m]
    roi_size = (350, 350) , # (x width, z height) [enc counts]
    show_clusters = False ,
    make_plots = True ,
    display_plots = False ,
    show_heatmap = True ,
    save_folder = default_save_folder ,
)

# For batch analysis
batch_config = AnalysisConfig(
    N_frames = 100 , # Max number of frames to analyze
    target_distance = None , # [m]
    target_distance_tolerance = 1 , # [m]
    roi_size = (350, 350) , # (x width, z height) [enc counts]
    show_clusters = False ,
    make_plots = True ,
    display_plots = False ,
    show_heatmap = False ,
    save_folder = default_save_folder ,
)

# FUNCTION DEFS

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
        if filename.endswith(file_extension):
            # Add the filename to the results list.
            results.append(filename)

    # Return the results list.
    return results

# GET USER INPUTS

parser = argparse.ArgumentParser(description="Script to analyze SRAX data for PD performance.")
parser.add_argument("data_path", help="Path to folder or pcap file for analysis")
parser.add_argument("-o", "--output", help="Folder to save output data to", default=None)

parser.add_argument("-x", "--roi-x", help="Horizontal roi width [encoder counts] (default=350)", default=None)
parser.add_argument("-z", "--roi-z", help="Vertical roi height [encoder counts] (default=350)", default=None)
parser.add_argument("-d", "--distance", help="Target distance (will override distance in folder name) [m]", default=None)
parser.add_argument("-t", "--target-distance-tolerance", help="Target +/- distance tolerance [m]", default=None)
parser.add_argument("-e", "--eps", help="DBSCAN epsilon parameter (default = 100)", default=None)
parser.add_argument("-m", "--min-count", help="DBSCAN minimum count parameter (default = 20)", default=None)

if __name__ == '__main__':

    args = parser.parse_args()

    # Determine what type of analysis is needed 
    if os.path.isfile(args.data_path): # Check if target is a single pcap
        analysis_type = ca.AnalysisType.SINGLE_CHANNEL
        config = single_channel_config
        print(f'Input data path:\n{args.data_path}\nWas identified as SINGLE CHANNEL pcap data...\n')
    else:
        folder_pcaps = find_all_pcaps(args.data_path)
        if len(folder_pcaps) > 0: # Consider this a sensor folder if any pcaps were found
            analysis_type = ca.AnalysisType.SINGLE_SENSOR
            config = sensor_config
            print(f'Input data path:\n{args.data_path}\nWas identified as SINGLE SENSOR data...\n')
        else: # Otherwise this is a batch request
            analysis_type = ca.AnalysisType.BATCH
            config = batch_config
            print(f'Input data path:\n{args.data_path}\nWas identified as BATCH data...\n')

    # Extract user inputs
    data_path = args.data_path
    if args.output:
        config.save_folder = args.output
        print(f'Save folder override: {args.output}')
    if args.roi_x:
        config.roi_size = (int(args.roi_x), config.roi_size[1])
        print(f'RoI x width override: {args.roi_x} encoder counts')
    if args.roi_z:
        config.roi_size = (config.roi_size[0], int(args.roi_z))
        print(f'RoI z height override: {args.roi_z} encoder counts')
    if args.distance:
        config.target_distance = float(args.distance)
        print(f'Target distance override: {args.distance} m')
    if args.target_distance_tolerance:
        config.target_distance_tolerance = float(args.target_distance_tolerance)
        print(f'Target distance tolerance override: {args.target_distance_tolerance} m')
    if args.eps:
        config.eps = float(args.eps)
        print(f'Clustering epsilon parameter override: {args.eps}')
    if args.min_count:
        config.min_count = int(args.min_count)
        print(f'Clustering minimum points parameter override: {args.min_count} points')

    # Run appropriate analysis
    if analysis_type is ca.AnalysisType.SINGLE_CHANNEL:
        _ = ca.single_channel_analysis(data_path, config)
    elif analysis_type is ca.AnalysisType.SINGLE_SENSOR:
        _ = ca.sensor_analysis(data_path, config)
    elif analysis_type is ca.AnalysisType.BATCH:
        _ = ca.batch_analysis(data_path, config)
    else:
        raise ValueError("Error: invalid analysis type. Execution failed.")
    

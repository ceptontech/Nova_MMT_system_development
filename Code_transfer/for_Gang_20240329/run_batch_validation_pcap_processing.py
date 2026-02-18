import numpy as np
import os
from dataclasses import dataclass, field
from datetime import datetime
import pickle

import batch_Nova_validation_pcap_processing as batch
import Nova_validation_pcap_analysis as valid_pcap

# INPUTS

# Data location
top_folder = r'C:\Users\Logan\Data\Nova\NovaB2_distanceSense\data\155_1078731\sense_study\data_20240220'

# Saving options
save_results = True
save_fldr = r'C:\Users\Logan\Data\Nova\NovaB2_distanceSense\analysis_results'
save_name = 'NovaB2_max_distance_sense_study'

# Sub-folder string
sub_str = ''

# Analysis config definition
good_ch_list = (
    30, 27,
    5, 7, 2, 0,
    37, 36, 38, 35, 33, 32,
    12, 13, 15, 10, 8, 9,
    44, 46, 43, 41,
    23, 18
)

def ang_buffer_func(ch_num):
    if ch_num in good_ch_list:
        return 0.6
    else:
        return 0.7
    
config = valid_pcap.AnalysisConfig(
        target_distance_tolerance = 2, # [m]
        relative_background_distance_bounds = (7, 13), # [m] -- relative to target
        relative_plot_distance_bounds = (-10, 10), # [m] -- relative to target
        target_width = 1.2, # [m]
        target_height = 2.4, # [m]
        h_ang_buffer = ang_buffer_func,
        v_ang_buffer = ang_buffer_func, 
        save_root_folder = r'C:\Users\Logan\Data\Nova\NovaB2_distanceSense\sensor_results'
    )

# Define options for analysis function execution
options = {
    'save_image': True, 
    'display': False
}

# PROCESSES

# Run data collection generation
if sub_str:
    data = batch.generate_data_collection(top_folder, sub_str, config, options)
else:
    data = batch.folder_to_data_collection(top_folder, config, options)

# Save the data if requested
if save_results:
    save_path = batch.save_data_collection(data, save_fldr, save_name)
    print(f'Data saved to:\n{save_path}')



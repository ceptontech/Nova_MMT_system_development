import json
import os 
import re
import numpy as np

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Calibration folder
cal_fldr = r'\\ct\share\calibration_data\1098601'

# Channel list to plot 
ch_list = [11, 23, 32, 45]

# Options to plot different gain modes
plot_mid_gain = False
plot_high_gain = True

# PARAMETERS

GRID_COLOR = '#DDDDDD'

# FUNCTION DEFS

def read_json(data_path):
    with open(data_path, 'rb') as file:
        data = json.load(file)
    return data

def read_scalers(data: dict, tx_ch:int) -> list:
    return data['laser_calibrations'][tx_ch]['reflectivity_scales']

def read_ct(data: dict, tx_ch:int) -> list:
    return data['charging_times'][tx_ch]

def find_json_files(directory):
    # Define regex patterns for the filenames
    calibration_pattern = r'^calibration_(\d+)\.json$'
    charging_table_pattern = r'^charging_table_(\d+)\.json$'
    
    # Variables to store the matched filenames
    calibration_file = None
    charging_table_file = None
    
    # Walk through the directory
    for filename in os.listdir(directory):
        # Check if the file matches the calibration pattern
        if re.match(calibration_pattern, filename):
            calibration_file = filename
        # Check if the file matches the charging table pattern
        elif re.match(charging_table_pattern, filename):
            charging_table_file = filename
        
        # If both files are found, no need to continue searching
        if calibration_file and charging_table_file:
            break

    # Return the filenames
    return calibration_file, charging_table_file

# Load in data
def load_data(folder: str) -> tuple[dict, dict]:
    # Find filenames
    cal_fn, ct_fn = find_json_files(folder)
    if (cal_fn is None) or (ct_fn is None):
        raise ValueError('Did not find valid calibration and charging tables jsons.')
    
    # Load in dictionaries
    cal_dict = read_json(os.path.join(folder, cal_fn))
    ct_dict = read_json(os.path.join(folder, ct_fn))

    return cal_dict, ct_dict

# Read charging times and reflectivity scalers for a particular channel
def load_values(cal_dict: dict, ct_dict: dict, channel: int) -> tuple[list, list]:
    refl_scalers = read_scalers(cal_dict, channel)
    charge_times = read_ct(ct_dict, channel)
    return charge_times, refl_scalers


def add_gridlines(ax: plt.Axes) -> None:
    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)
    return None


# PROCESSES

if __name__ == '__main__':

    # Load in required data
    cal_dict, ct_dict = load_data(cal_fldr)

    # Make figure
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    color_cycle = ['C0', 'C3', 'C1', 'C2', 'C4'] * 5
    for i, ch in enumerate(ch_list):
        p_color = color_cycle[i]

        # Get plot values 
        x, y = load_values(cal_dict, ct_dict, ch)

        # Normalize reflectivity scalers 
        y = np.array(y)
        y /= y[-1]

        # Strip PL0 and split at gain switch
        x, y = x[1:], y[1:]
        x_mid, y_mid = x[:21], y[:21]
        x_high, y_high = x[21:], y[21:]

        # Add to data to plot
        if plot_mid_gain:
            ax.plot(x_mid, y_mid, '-', c=p_color, linewidth=1.0, alpha=0.7, zorder=4)
            ax.scatter(x_mid, y_mid, s=5, c=p_color, linewidth=1.0, zorder=5)

        if plot_high_gain:
            ax.plot(x_high, y_high, '-', c=p_color, linewidth=1.0, alpha=0.7, zorder=4)
            ax.scatter(x_high, y_high, s=5, c=p_color, linewidth=1.0, zorder=5, label=f'CH{ch}')

    ax.set_xlabel('Charging time [cts]')
    ax.set_ylabel('Reflectivity Scaler')

    add_gridlines(ax)

    ax.legend(fontsize=8)

    ax.set_title(f'SN{os.path.basename(cal_fldr)}')

    plt.show()



import numpy as np
import pandas as pd
import os

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

@dataclass
class PlotDef:
    # Plot labels
    title = None
    x_label = 'Rx Channels'
    y_label = None

    # Data properties
    distance = '1.5m'
    target = 'Black'
    test = 'Range'
    item = 'Accuracy'

# INPUTS

# EOL data location
data_fldr = r'\\10.11.0.11\share\Logan\Nova\NovaB3_bringUp\early_EOL_data'
data_file = 'DTB2 N=6 EOL statistics.xlsx'

plot_list = (
    PlotDef(
        title = '1.5m 10% Target Range Accuracy',
        y_label = 'Range Error [m]',
    )
)

# PARAMETERS

CMAP = 'coolwarm'
CHANNEL_MAP_LOC = r'.\channel_map.csv'

# Number of Nova channels
N_CHANNELS = 48

# FUNCTION DEFS

def load_channel_map():
    return np.genfromtxt(CHANNEL_MAP_LOC, delimiter=',')
CH_MAP = load_channel_map(CHANNEL_MAP_LOC)

def tx_to_rx_ch(ch_num):
    return int((ch_num + N_CHANNELS / 2) % N_CHANNELS)

def read_excel_to_dict(file_path):
    # Read the Excel file
    xls = pd.read_excel(file_path, sheet_name=None)
    
    # Convert the resulting OrderedDict into a regular dictionary
    data_frames_dict = dict(xls)
    
    return data_frames_dict

def make_plot(data_set, plot_def: PlotDef):
    pass
    
    # Get ordered data

# PROCESSES

if __name__ == '__main__':

    # Read in EOL data
    data = read_excel_to_dict(os.path.join(data_fldr, data_file))

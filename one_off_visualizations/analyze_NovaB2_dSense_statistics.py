import numpy as np
import pandas as pd
import os
from dataclasses import dataclass
from datetime import datetime
import pickle

import sys
package_path = r'..\Nova_distance_sense'
sys.path.append(os.path.abspath(package_path))

import batch_Nova_validation_pcap_processing as batch

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
data_fldr = r'C:\Users\Logan\Data\Nova\NovaB2_distanceSense\analysis_results'
data_file = 'first_data_analysis_20240214-105300.pkl'

# FUNCTION DEFS

def load_data(data_path):
    with open(data_path, 'wb') as file:
        loaded_object = pickle.load(file)
    return loaded_object

# PROCESSES

# Load data
data = load_data(os.path.join(data_fldr, data_file))



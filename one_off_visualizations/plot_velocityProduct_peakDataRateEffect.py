import numpy as np 
import pandas as pd
import os
from scipy.optimize import curve_fit

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
data_fldr = r'.\data\Lost_Cargo'
data_file = 'peak_data_rate_effect_VelocityProduct.csv'

# alert_lines = {
#     1.8: 'C1',
#     2.4: 'C3',
#     3.0: 'C2',
# }
alert_lines = {
    1.8: 'C0',
    2.4: 'C2',
    3.0: 'C1',
}

plt_color = '#444444'

# PARAMETERS

GRID_COLOR = '#DDDDDD'
M_SIZE = 15
L_ALPHA = 0.45

# FUNCTIONS

def plot_alerts(ax, alert_dict):
    for alert_value, p_color in alert_dict.items():
        ax.axvline(alert_value, linestyle='--', linewidth=1.5, color=p_color, alpha=0.75, zorder=3)

# PROCESSES

if __name__ == '__main__':
    # Load data
    df = pd.read_csv(os.path.join(data_fldr, data_file), header=0)

    # Make plot of data
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.scatter(df.Peak_Data_Rate, df.Lost_Cargo_Distance, s=M_SIZE, c=plt_color, marker='o', zorder=5)

    ax.plot(df.Peak_Data_Rate, df.Lost_Cargo_Distance, '--', c=plt_color, alpha=L_ALPHA, zorder=3)

    plot_alerts(ax, alert_lines)

    ax.set_xlabel('Peak fire rate [M/sec]')
    ax.set_ylabel('6+ point distance [m]')
    ax.set_title('Lost Cargo detection performance')

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

    plt.show()

    # Make plot of data
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.scatter(df.Peak_Data_Rate, df.Avg_Data_Rate, s=M_SIZE, c=plt_color, marker='o', zorder=5)

    ax.plot(df.Peak_Data_Rate, df.Avg_Data_Rate, '--', c=plt_color, alpha=L_ALPHA, zorder=3)

    plot_alerts(ax, alert_lines)

    ax.set_xlabel('Peak fire rate [M/sec]')
    ax.set_ylabel('Avg fire rate [M/sec]')
    ax.set_title('Average fire rate scaling')

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

    plt.show()
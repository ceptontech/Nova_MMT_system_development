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

# INPUTS

# Data location
data_fldr = r'C:\Users\Logan\Data\Nova\NovaB2_distanceSense\analysis_results\manual_data'
data_file = 'SN1078731_PD_vs_distance.csv'

# Define channels and colors
channel_dict = {
    38: 'C0',
    2: 'C2',
    46: 'C1',
    39: 'C3',
    11: 'C4',
    47: 'C5'
}


# FUNCTION DEFS

def get_avg_ci(df, ch_num):
    N_pts = 500 # Hard-code for this data set
    N_std = 2

    distance = df['Distance'].values
    ch_str = f'CH{ch_num}'
    avg = df[ch_str].values
    std = 100 * np.sqrt(avg / 100 * (1 - avg / 100) / N_pts)
    e_high = np.array([min(N_std * std_i, 100 - avg_i) for avg_i, std_i in zip(avg, std)])
    e_low = np.array([min(N_std * std_i, avg_i) for avg_i, std_i in zip(avg, std)])

    return distance, avg, [e_low, e_high]


def plotPoints(ax_, x_, y_, c_='C0', x_err=None, y_err=None, symb='o', eBarAlpha=0.5, elw=0.75, mSize=20):

    # Make errorbar
    pe = ax_.errorbar(x_, y_, yerr=y_err, xerr=x_err, marker='', color=c_, 
                                linestyle='', capsize=0, capthick=0.0, zorder=5,
                                linewidth=1.5, mew=2, elinewidth=1.0, alpha=eBarAlpha)
    ps = ax_.scatter(x_, y_, marker=symb, c=c_, s=mSize, 
                            linewidth=elw, edgecolors='black', zorder=6)
    
    return ps, pe


# PROCESSES

# Load data
df = pd.read_csv(os.path.join(data_fldr, data_file), index_col=False, header=0)

# Make plot
fig = plt.figure(figsize=(5,3), dpi=300)
ax = fig.add_subplot(111)

for ch_num, p_color in channel_dict.items():
    x, y, y_err = get_avg_ci(df, ch_num)
    plotPoints(ax, x, y, c_=p_color, y_err=y_err, mSize=15)
    ax.plot(x,y, '-', c=p_color, alpha=0.5, zorder=4)

ax.axhline(90, linestyle='-', color='#555555', alpha=0.4, zorder=3)
ax.axvline(30, linestyle='--', color='red', alpha=1, zorder=3)

ax.set_xlabel('Distance [m]')
ax.set_ylabel('PD [%]')
ax.set_title('PD scaling with Distance')

ax.set_xlim(left=14, right=41)

ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
ax.minorticks_on()
ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

plt.show()

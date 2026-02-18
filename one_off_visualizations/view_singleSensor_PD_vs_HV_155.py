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
data_file = 'SN1078731_PD_vs_staticHV.csv'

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

def get_avg_ci(df):
    N_std = 2 # Number of standard deviations to use for CI

    df['PD_sigma'] = 100 * np.sqrt(df['PD'] / 100 * (1 - df['PD'] / 100) / df['N_pts'])

    hv = df['HV'].values
    T_avg = df['T'].values
    pd_vals = df['PD'].values
    pd_stds = df['PD_sigma'].values

    e_high = np.array([min(N_std * std_i, 100 - avg_i) for avg_i, std_i in zip(pd_vals, pd_stds)])
    e_low = np.array([min(N_std * std_i, avg_i) for avg_i, std_i in zip(pd_vals, pd_stds)])

    return hv, T_avg, pd_vals, [e_low, e_high]


def plotPoints(ax_, x_, y_, c_='C0', x_err=None, y_err=None, symb='o', eBarAlpha=0.5, elw=0.75, mSize=20, zorder=6):

    # Make errorbar
    pe = ax_.errorbar(x_, y_, yerr=y_err, xerr=x_err, marker='', color=c_, 
                                linestyle='', capsize=0, capthick=0.0, zorder=5,
                                linewidth=1.5, mew=2, elinewidth=1.0, alpha=eBarAlpha)
    ps = ax_.scatter(x_, y_, marker=symb, c=c_, s=mSize, 
                            linewidth=elw, edgecolors='black', zorder=zorder)
    
    return ps, pe


# PROCESSES

# Load data
df = pd.read_csv(os.path.join(data_fldr, data_file), index_col=False, header=0)

# Extract quantities of interest
hv, T_avg, pd_vals, pd_err = get_avg_ci(df)

# Make plot
hv_color = 'C0'
T_color = 'C3'

fig = plt.figure(figsize=(5,3), dpi=300)
ax = fig.add_subplot(111)

plotPoints(ax, hv, pd_vals, c_=hv_color, y_err=pd_err, mSize=15)
ax.plot(hv, pd_vals, '-', c=hv_color, alpha=0.5, zorder=5)

# Create the second y-axis and plot the second data set
ax2 = ax.twinx()

plotPoints(ax2, hv, T_avg, c_=T_color, mSize=15, zorder=4)
ax2.plot(hv, T_avg, color=T_color, label='Second Plot', alpha=0.5, zorder=3)

ax2.set_ylabel('Average temperature [°C]', color=T_color)
ax2.set_ylim(bottom=55, top=75)

ax.axhline(90, linestyle='-', color='#555555', alpha=0.4, zorder=2)
# ax.axvline(30, linestyle='--', color='red', alpha=1, zorder=3)

ax.set_xlabel('APD static HV [V]')
ax.set_ylabel('PD [%]', color=hv_color)
ax.set_title('30m PD scaling with APD voltage')

# ax.set_xlim(left=14, right=41)

ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
ax.minorticks_on()
ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

plt.show()



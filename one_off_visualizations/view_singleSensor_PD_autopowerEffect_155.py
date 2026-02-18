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

# Data
hv = (115, 120, 125, 130)

ap = (4.48, 18.31, 46.56, 68.68)
N_ap = (268, 437, 451, 447)

fp = (20.69, 89.87, 99.14, 100.)
N_fp = (261, 464, 461, 449)

N_sigma = 2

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

# Compute sigmas
sigma_ap = tuple([100 * np.sqrt(pd_i / 100 * (1 - pd_i / 100) / N_i) for pd_i, N_i in zip(ap, N_ap)])
sigma_fp = tuple([100 * np.sqrt(pd_i / 100 * (1 - pd_i / 100) / N_i) for pd_i, N_i in zip(ap, N_ap)])

hv = np.array(hv)

# Make plot
hv_color = 'C0'
T_color = 'C3'

fig = plt.figure(figsize=(5,3), dpi=300)
ax = fig.add_subplot(111)

# Bar width
bar_width = 0.35

qq = np.arange(len(hv))

# Positions of the ap and fp bars
ap_positions = qq - bar_width / 2
fp_positions = qq + bar_width / 2

# Creating the bar chart on the defined axis
ax.bar(ap_positions, ap, bar_width, color='C3', edgecolor='black', yerr=sigma_ap, capsize=5, label='AP', zorder=6)
ax.bar(fp_positions, fp, bar_width, color='C0', edgecolor='black', yerr=sigma_fp, capsize=5, label='FP', zorder=6)

# Adding labels and title
ax.set_xlabel('HV intercept')
ax.set_ylabel('PD [%]')
ax.set_title('30m PD autopower effect')

ax.set_xticks(qq)
ax.set_xticklabels([f'{hv_i} V' for hv_i in hv])

ax.axhline(90, linestyle='-', color='#555555', alpha=0.4, zorder=3)

ax.set_ylim(bottom=0, top=105)

ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
ax.minorticks_on()
ax.grid(visible=True, which='minor', axis='y', color='#DDDDDD', linewidth=0.5, zorder=1)
# ax.grid(visible=False, which='minor', axis='x', color='#DDDDDD', linewidth=0.5, zorder=1)
ax.tick_params(axis='both', which='minor', bottom=False)

# Adding a legend
# ax.legend()

# Show the plot
plt.show()



import numpy as np
import pandas as pd
import os
import re
from tqdm import tqdm
from scipy import stats

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Cepton results location
cepton_csv = r"\\ct\share\Logan\Nova\NovaB3_LensChar\B3design_ADC_strength\Cepton_Lens\LM18\Measured_adc_return_strengths.csv"

# MaxEmil results location
maxemil_csv = r"\\ct\share\Logan\Nova\NovaB3_LensChar\B3design_ADC_strength\MaxEmil_Lens\LM1\Measured_adc_return_strengths.csv"

# Estimated channel power

# Data -- For LC distance breakdown
data = (14.4, 13.7, 13.5, 13.3, 13.0, 12.6) # [m]
p_colors = ('C3', 'C1', 'C2', 'C0', 'C4', 'C7')

# Data -- For improvement from current state
item_delta = (
    (50, 'C1'),
    (30, 'C2'),
    (30, 'C0'),
    (30, 'C4'),
    (40, 'C7'),
)

# Errorbar confidence level
ebar_ci = 99 # [%]

# PARAMETERS

GRID_COLOR = '#DDDDDD'

# FUNCTION DEFS

def plotPoints(ax_: Axes, x_, y_, c_='C0', x_err=None, y_err=None, symb='o', eBarAlpha=0.5, elw=0.75, eColor='black', mSize=20, zorder=6):

    # Make errorbar
    pe = ax_.errorbar(x_, y_, yerr=y_err, xerr=x_err, marker='', color=c_, 
                                linestyle='', capsize=0, capthick=0.0, zorder=5,
                                linewidth=1.5, mew=2, elinewidth=1.0, alpha=eBarAlpha)
    ps = ax_.scatter(x_, y_, marker=symb, c=c_, s=mSize, 
                            linewidth=elw, edgecolors=eColor, zorder=zorder)
    
    return ps, pe

def compute_confidence_interval(mean, std_dev, n, confidence=0.95):
    # Compute the standard error of the mean
    sem = std_dev / np.sqrt(n)
    
    # Get the critical value from the t-distribution
    critical_value = stats.t.ppf((1 + confidence) / 2, df=n-1)
    
    # Calculate the margin of error
    margin_of_error = critical_value * sem
    
    # # Compute the confidence interval
    # confidence_interval = (mean - margin_of_error, mean + margin_of_error)
    
    return margin_of_error

def add_CI_to_row(row, confidence=0.95):
    margin_of_error = compute_confidence_interval(row['peak_mean'], row['peak_sigma'], row['N'], confidence=confidence)

    return margin_of_error

# PROCESSES

if __name__ == '__main__':

    # Make plot
    mSize = 55
    fig = plt.figure(figsize=(9.5,3), dpi=300)
    ax = fig.add_subplot(111)

    # Plot breakdown from initial to current sim
    for i, (data_i, p_color) in enumerate(zip(data, p_colors)):
        plotPoints(ax, i, data_i, c_=p_color, symb='s', mSize=mSize, zorder=5)

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR, axis='y')
    ax.minorticks_on()
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR, axis='y')

    ax.set_xticks([])

    ax.set_ylim(11.9, 14.7)
    ax.set_xlim(-0.5, len(data)-0.5)

    ax.set_ylabel('6+ point distance [m]')
    ax.set_title('Lost Cargo center channel detection contributors', fontweight='bold')

    plt.show()

    # Plot improvements from current config
    mSize = 55
    fig = plt.figure(figsize=(9.5,3), dpi=300)
    ax = fig.add_subplot(111)

    for i, (data_i, p_color) in enumerate(item_delta):
        ax.bar(i, data_i, color=p_color, width=0.65, edgecolor='#282828', linewidth=0.75, zorder=5)
        ax.text(i, data_i+2.5, f'+{data_i:0d}cm', c=p_color, fontsize=12, fontweight='bold', va='center', ha='center')

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR, axis='y')
    ax.minorticks_on()
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR, axis='y')

    ax.set_xticks([])

    ax.set_ylim(0, np.array([i for i, _ in item_delta]).max()+10)
    ax.set_xlim(-0.5, len(item_delta)-0.5)

    ax.set_ylabel('Distance improvement [cm]')
    ax.set_title('Improvement from current prediction', fontweight='bold')

    plt.show()



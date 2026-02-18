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

    # Load in Cepton data
    df_cepton = pd.read_csv(cepton_csv, header=0)

    # Load in MaxEmil data
    df_maxemil = pd.read_csv(maxemil_csv, header=0)

    # Compute confidence intervals for each data point
    df_cepton['peak_ci'] = df_cepton.apply(add_CI_to_row, axis=1, confidence=ebar_ci/100)
    df_maxemil['peak_ci'] = df_maxemil.apply(add_CI_to_row, axis=1, confidence=ebar_ci/100)

    # Merge data frames
    df = pd.merge(df_cepton, df_maxemil, on=('ch', 'pl'), suffixes=('_cep', '_max'))

    # Construct x, y for both data sets
    x_cep, y_cep, dy_cep = [], [], []
    x_max, y_max, dy_max = [], [], []
    x_ch = []

    dx_lens = 0.35
    dx_pl = 1
    dx_ch = 2
    x_pos = 0
    x_labels = {}
    for ch in df.ch.unique(): # Loop through channel numbers
        df_ch = df[df.ch == ch]
        df_ch = df_ch.sort_values(by='pl')

        x_ch = []
        # Loop through power levels
        for _, row in df_ch.iterrows():
            x_cep.append(x_pos)
            y_cep.append(row['peak_mean_cep'])
            dy_cep.append(row['peak_sigma_cep'])
            x_max.append(x_pos+dx_lens)
            y_max.append(row['peak_mean_max'])
            dy_max.append(row['peak_sigma_max'])
            x_ch.append(x_pos)

            x_pos += dx_pl

        ch_label = f'CH{ch}'
        x_labels[ch_label] = np.mean(x_ch) + dx_lens

        x_pos += dx_ch

    # Make plot
    mSize = 15
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    # Plot Cepton results
    plotPoints(ax, x_cep, y_cep, c_='C0', y_err=dy_cep, mSize=mSize, zorder=5)
    plotPoints(ax, x_max, y_max, c_='C3', y_err=dy_max, mSize=mSize, zorder=5)

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR, axis='y')
    ax.minorticks_on()
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR, axis='y')

    ax.set_xticks(ticks=list(x_labels.values()), labels=list(x_labels.keys()))

    ax.set_ylim(bottom=-3)

    ax.set_ylabel('ADC return strength [cts]')
    ax.set_title('')

    plt.show()

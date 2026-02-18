import numpy as np 
import pandas as pd
import os
import re
import datetime
from scipy import stats
from enum import Enum, auto
from typing import Optional
import argparse

from pcap_processing import ensure_directory_exists, save_figure

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# TESTING INPUTS

# data_path = r"H:\junk\test_Gang_thermalRefl_analysis\test_output\1098604_thermalRefl_FW312023-Mid-gain_20240905-2237_ThermalDataPoints_20240907-1628.csv"

# CLASS DEFS

class TemperatureType(Enum):
    LASER = auto()
    APD = auto()
    AVERAGE = auto()

# PARAMETERS

GRID_COLOR = '#DDDDDD'

SUB_DIRS = {
    'Laser_Temperature': TemperatureType.LASER ,
    'APD_Temperature': TemperatureType.APD ,
    'Average_Temperature': TemperatureType.AVERAGE ,
}

# INPUT PARSING

parser = argparse.ArgumentParser(description="Script to generate data fit visualizations.")
parser.add_argument("csv_path", help='Path to "ThermalDataPoints" .csv file.')

# FUNCTION DEFS

def add_gridlines(ax: plt.Axes) -> None:    
    ax.grid(visible=True, which='major', color=GRID_COLOR, zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color=GRID_COLOR, linewidth=0.5, zorder=1)
    return 

def plotPoints(ax_: plt.Axes, x_, y_, c_='C0', x_err=None, y_err=None, symb='o', eBarAlpha=0.5, elw=0.5, mSize=20):

    # Make errorbar
    pe = ax_.errorbar(x_, y_, yerr=y_err, xerr=x_err, marker='', color=c_, 
                                linestyle='', capsize=0, capthick=0.0, zorder=5,
                                linewidth=1.5, mew=2, elinewidth=1.0, alpha=eBarAlpha)
    ps = ax_.scatter(x_, y_, marker=symb, c=c_, s=mSize, 
                            linewidth=elw, edgecolors='#282828', zorder=6)
    
    return ps, pe
    
def add_data_to_plot(ax: plt.Axes, df_filtered: pd.DataFrame, temp_type: TemperatureType, 
                     fit_color: str='C0', unfit_color: Optional[str]=None,
                     fit_symbol: str='o', unfit_symbol: str='s') -> None:
    
    if unfit_color is None:
        unfit_color = fit_color
    
    # Extract values to plot
    y = df_filtered['SignalMean'].values
    yerr = df_filtered['SignalStd'].values
    # Pick appropriate temperature
    if temp_type is TemperatureType.LASER:
        x = df_filtered['Temperature_laser'].values
    elif temp_type is TemperatureType.APD:
        x = df_filtered['Temperature_apd'].values
    elif temp_type is TemperatureType.AVERAGE:
        x = df_filtered['Temperature_avg'].values
    else:
        raise ValueError('Invalid temperature source specified.')
    
    # Find fit and unfit indices
    idx_fit = df_filtered['Used_in_fit'].values == 1
    idx_unfit = df_filtered['Used_in_fit'].values == 0
    
    # Add to plot — Fit points
    _ = plotPoints(ax, x[idx_fit], y[idx_fit], c_=fit_color, y_err=yerr[idx_fit], symb=fit_symbol)
    # Add to plot — UnFit points 
    _ = plotPoints(ax, x[idx_unfit], y[idx_unfit], c_=unfit_color, y_err=yerr[idx_unfit], symb=unfit_symbol)

    return
    
def plot_single_data(df_filtered: pd.DataFrame, temp_type: TemperatureType=TemperatureType.LASER) -> tuple[plt.Figure,plt.Axes]:
    # Pick appropriate temperature tag
    if temp_type is TemperatureType.LASER:
        tag = 'Laser'
        slope = df_filtered['Slope_laser'].values[0]
        offset = df_filtered['Offset_laser'].values[0]
        plot_temp = df_filtered['Temperature_laser'].max()
    elif temp_type is TemperatureType.APD:
        tag = 'APD'
        slope = df_filtered['Slope_apd'].values[0]
        offset = df_filtered['Offset_apd'].values[0]
        plot_temp = df_filtered['Temperature_apd'].max()
    elif temp_type is TemperatureType.AVERAGE:
        tag = 'Average'
        slope = df_filtered['Slope_avg'].values[0]
        offset = df_filtered['Offset_avg'].values[0]
        plot_temp = df_filtered['Temperature_avg'].max()
    else:
        raise ValueError('Invalid temperature source specified.')
    
    # Make plot
    fig = plt.figure(figsize=(4,3), dpi=300)
    ax = fig.add_subplot(111)

    add_data_to_plot(ax, df_filtered, temp_type, fit_color='C0', unfit_color='C3')

    y_plot = np.polyval((slope, offset), plot_temp)
    ax.axline((plot_temp, y_plot), slope=slope, linestyle='--', linewidth=1.5, color='#282828', zorder=4)

    ax.set_xlabel(f'Temperature ({tag}) [°C]')
    ax.set_ylabel('Normalized signal')

    add_gridlines(ax)

    return fig, ax

def generate_fit_plots(points_data_path: str) -> None:
    # Load processed data
    df = pd.read_csv(points_data_path, header=0)
    # Get folder path
    results_fldr = os.path.dirname(points_data_path)
    data_name = os.path.basename(points_data_path).split("_ThermalDataPoints")[0]
    images_fldr = os.path.join(results_fldr, data_name)
    # Generate save folders
    sv_fldrs = {}
    for sub_dir, temp_type in SUB_DIRS.items():
        sub_dir_path = os.path.join(images_fldr, sub_dir)
        ensure_directory_exists(sub_dir_path)
        sv_fldrs[sub_dir_path] = temp_type

    # Group by test case
    columns_for_grouping = ['SerialNumber', 'Rx_ch', 'TargetReflectivity', 'TargetDistance', 'PowerLevel']
    grouped = df.groupby(columns_for_grouping)

    # Find groups of points
    for group_values, group_df in grouped:
        if not np.isnan(group_df['FitIndex'].values[0]):
            save_name = f'{group_values[0]}_CH{group_df["Rx_ch"].values[0]}_Dist{group_df["TargetDistance"].values[0]:.1f}_Refl{group_df["TargetReflectivity"].values[0]}_PL{group_df["PowerLevel"].values[0]}.png'
            for sub_dir_path, temp_type in sv_fldrs.items():
                fig, ax = plot_single_data(group_df, TemperatureType.LASER)
                ax.set_title(f'CH{group_df["Rx_ch"].values[0]}; PL{group_df["PowerLevel"].values[0]}', fontsize=14, fontweight='bold')
                save_figure(fig, save_name, sub_dir_path)
                plt.close(fig)

    return 

    
# TESTING

if __name__ == '__main__':

    args = parser.parse_args()
    
    generate_fit_plots(args.csv_path)



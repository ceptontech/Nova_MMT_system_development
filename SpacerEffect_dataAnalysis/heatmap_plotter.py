import numpy as np
import pandas as pd
import os
import argparse

from pcap_processing import tx_to_rx_ch

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# PARAMETERS

CMAP = 'coolwarm'
CHANNEL_MAP_LOC = r'.\channel_map.csv'

CH_GROUPS = (
    (11, 14, 34, 39),
    (26, 31, 19, 22),
    (3, 42, 47, 6),
    (1, 4, 45, 40),
    (24, 29, 20, 17),
    (9, 12, 37, 32),
    (0, 5, 44, 41),
    (25, 28, 21, 16),
    (8, 13, 36, 33),
    (2, 7, 46, 43),
    (27, 30, 23, 18),
    (10, 15, 38, 35),
)

# FUNCTION DEFS

def load_channel_map():
    return np.genfromtxt(CHANNEL_MAP_LOC, delimiter=',')

def convert_df_to_dict(df):
    data_dict = {}
    for _, row in df.iterrows():
        data_dict[row['Rx_channel']] = (row['PD'], row['N_total'])
    return data_dict

def plot_heatmap(df):
    # Load channel map
    ch_map = load_channel_map()

    # Convert data frame to dictionary
    data_dict = convert_df_to_dict(df)

    # Make plot 
    N_color = 'black'
    fig = plt.figure(figsize=(4,3), dpi=300)
    ax = fig.add_subplot(111)

    # Configure colormap
    cmap = plt.get_cmap('RdYlGn')  # Colormap
    norm = plt.Normalize(0, 100)  # Normalize the colormap scale

    # Loop over the data and create a text and color for each cell
    for i in range(ch_map.shape[0]):
        for j in range(ch_map.shape[1]):
            channel = tx_to_rx_ch(int(ch_map[i, j]))
            values = data_dict.get(channel, ("N/A", "N/A"))
            PD_val = values[0]
            N_total = values[1]
            color = 'gray' if PD_val == "N/A" else cmap(norm(PD_val))
            if PD_val != "N/A":
                if N_total < 50:
                    N_color = 'cyan'
                else: 
                    N_color = 'black'
            else:
                None

            # Draw the rectangle
            rect = plt.Rectangle((j, i), 1, 1, color=color)
            ax.add_patch(rect)

            # Add channel number and value text
            ax.text(j + 0.5, i + 0.6, f'CH{channel}', ha='center', va='center', weight='bold', fontsize=5)
            ax.text(j + 0.5, i + 0.83, f'N={int(N_total)}' if PD_val != "N/A" else "", color=N_color, ha='center', va='center', weight='bold', fontsize=4)
            ax.text(j + 0.5, i + 0.30, f'{PD_val:.1f}%' if PD_val != "N/A" else "N/A", ha='center', va='center', weight='bold', fontsize=7)

    # Set the limits, aspect, and ticks for the plot
    ax.set_xlim(0, ch_map.shape[1])
    ax.set_ylim(0, ch_map.shape[0])
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.invert_yaxis()

    return fig, ax

def plot_heatmap_from_file(csv_path):
    df = pd.read_csv(csv_path, header=0, index_col=False)

    return plot_heatmap(df)

def plot_RI_heatmap(RI_dict: dict, fill_by_symmetry: bool=True, cmap='RdYlGn', vmin=0.6, vmax=1.0):
    # Load channel map
    ch_map = load_channel_map()

    # Make plot 
    N_color = 'black'
    fig = plt.figure(figsize=(4,3), dpi=300)
    ax = fig.add_subplot(111)

    # Configure colormap
    cmap = plt.get_cmap(cmap)  # Colormap
    norm = plt.Normalize(vmin, vmax)  # Normalize the colormap scale

    # Loop over the data and create a text and color for each cell
    for i in range(ch_map.shape[0]):
        for j in range(ch_map.shape[1]):
            channel = tx_to_rx_ch(int(ch_map[i, j]))
            RI_val = RI_dict.get(channel, -1)

            if fill_by_symmetry:
                # If the distance couldn't be found, check related channels 
                if RI_val < 0:
                    for ch_group in CH_GROUPS:
                        if channel in ch_group:
                            for ch in ch_group:
                                RI_val = RI_dict.get(ch, -1)
                                if RI_val > 0:
                                    break
                        
                        if RI_val > 0:
                            break

                    else:
                        RI_val = "N/A"
            else:
                if RI_val < 0:
                    RI_val = "N/A"

            color = 'gray' if RI_val == "N/A" else cmap(norm(RI_val))

            # Draw the rectangle
            rect = plt.Rectangle((j, i), 1, 1, color=color)
            ax.add_patch(rect)

            # Add channel number and value text
            ax.text(j + 0.5, i + 0.7, f'CH{channel}', ha='center', va='center', weight='bold', fontsize=5)
            ax.text(j + 0.5, i + 0.4, f'{RI_val:.2f}' if RI_val != "N/A" else "N/A", ha='center', va='center', weight='bold', fontsize=7)

    # Set the limits, aspect, and ticks for the plot
    ax.set_xlim(0, ch_map.shape[1])
    ax.set_ylim(0, ch_map.shape[0])
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.invert_yaxis()

    return fig, ax

# PROCESSES

if __name__ == '__main__':
    pass
    # # Read in the path to the input excel file
    # parser = argparse.ArgumentParser(description="Script to make heat map plots.")
    # parser.add_argument("csv_file", help="Path to the csv results file of interest")

    # args = parser.parse_args()

    # # Extract data path
    # csv_path = args.csv_file

    # # Extract the plot title
    # p_title = os.path.basename(csv_path).split('_')[0]

    # # Generate the plot
    # fig, ax = plot_heatmap_from_file(csv_path)

    # ax.set_title(p_title, fontsize=8)
    # plt.tight_layout()

    # plt.show()

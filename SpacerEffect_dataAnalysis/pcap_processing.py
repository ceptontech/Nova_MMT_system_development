import numpy as np
import pandas as pd
pd.options.mode.chained_assignment = None  # default='warn'
import os
import copy
import re

from nova_pcap_tools import srax_pcap_reader as srax
from data_definitions import AnalysisConfig, CONSTANTS, ChannelResult, convert_ADC_distance
from estimate_target_center import estimate_target_center
from nova_packets import infz_pkts_iter

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# TEMP INPUTS

data_fldr = r'\\ct\share\Gang\Nova\Nova-B3\PD-vs-Fire-Rate\enhanced_study_20240726\1098609-FF67-FRW300-TD4000-outdoor-PLauto-HV115-sth4-FW310010-srax-20240726'
data_file = 'Rx_25.pcap'

config = AnalysisConfig(
    N_frames = 100 , # Max number of frames to analyze
    target_distance = 40. , # [m]
    target_distance_tolerance = 1 , # [m]
    roi_size = (350, 350) , # (x width, z height) [enc counts]
    show_clusters = True ,
    make_plots = True ,
    display_plots = True ,
    save_folder = None ,
)

# PARAMETERS

# Rotation angle list
ROTATION_LIST_FILE = r'.\channel_tilts.csv'

# Number of Nova channels
N_CHANNELS = 48

# INFZ packet byte locations
MMT_VFREQ_BYTES = (98, 2) # (starting byte, number of bytes long)
MMT_HFREQ_BYTES = (110, 2)
TIMESTAMP_BYTES = (64, 8)
FIRST_BLADE_TEMP_BYTES = (124, 2)
SN_BYTES = (12, 4)

# Plot settings
MAX_INTENSITY = 200
GRID_COLOR = '#DDDDDD'

# FUNCTION DEFS

def tx_to_rx_ch(ch_num):
    return int((ch_num + N_CHANNELS / 2) % N_CHANNELS)

def get_channel_number(filename):
    fn = os.path.splitext(os.path.basename(filename))[0]
    return int(fn[-2:])

def ensure_directory_exists(directory_path):
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)

def extract_pcap_info(filepath): # Assumes pcap name form "Rx_XX_PLXX.pcap"
    fn = os.path.splitext(os.path.basename(filepath))[0]

    ch_number = int(fn[3:5])
    power_level = int(fn[-2:])

    return ch_number, power_level

def extract_targetDistance(filepath):
    # Extract the base filename from the file path
    filename = os.path.basename(filepath)
    filename = os.path.splitext(filename)[0]

    # Define the regex pattern to extract the serial number
    pattern = r'(?i)TD(\d+)'
    
    # Search for the pattern in the filename
    match = re.search(pattern, filename)
    
    # If a match is found, return the serial number as an integer
    if match:
        distance = int(match.group(1))
    else:
        distance = None

    return distance / 100

def add_frame_number(df):
    # Ensure the column exists in the dataframe
    if 'frame_parity_flag' not in df.columns:
        raise ValueError("The dataframe must contain a 'frame_parity_flag' column.")

    # Create the 'frame_number' column
    frame_numbers = (df['frame_parity_flag'] != df['frame_parity_flag'].shift()).cumsum() - 1
    df['frame_number'] = frame_numbers

def get_ch_df(df, ch):
    return df.loc[df.rx_channel == ch]

def idx_within_rectangle(df, center, width, height):
    """
    Filters rows from the DataFrame where 'x_ang' and 'z_ang' fall within a specified rectangle.
    
    Parameters:
    - df: Pandas DataFrame with 'x_ang' and 'z_ang' columns.
    - center: Tuple (x, z) representing the center of the rectangle.
    - width: Width of the rectangle.
    - height: Height of the rectangle.
    
    Returns:
    - A new DataFrame containing only the rows that fall within the rectangle.
    """
    # Calculate the bounds of the rectangle
    x_min, x_max = center[0] - width / 2, center[0] + width / 2
    z_min, z_max = center[1] - height / 2, center[1] + height / 2
    
    # Filter rows within the rectangle
    idx_rectangle = (df['x_enc'].values >= x_min) & (df['x_enc'].values <= x_max) & \
                     (df['z_enc'].values >= z_min) & (df['z_enc'].values <= z_max)
    
    return idx_rectangle

def filter_points_within_rectangle(df, center, width, height):
    """
    Filters rows from the DataFrame where 'x_ang' and 'z_ang' fall within a specified rectangle.
    
    Parameters:
    - df: Pandas DataFrame with 'x_ang' and 'z_ang' columns.
    - center: Tuple (x, z) representing the center of the rectangle.
    - width: Width of the rectangle.
    - height: Height of the rectangle.
    
    Returns:
    - A new DataFrame containing only the rows that fall within the rectangle.
    """
    # Filter rows within the rectangle
    filtered_df = df[idx_within_rectangle(df, center, width, height)]
    
    return filtered_df

def plot_rectangle(ax, center, width, height, linestyle='-', color='k', linewidth=2, zorder=3):
    """
    Plots a rectangle on the given axis 'ax'.
    
    Parameters:
    - ax: Matplotlib axis object where the rectangle will be added.
    - center: Tuple (x, y) representing the center of the rectangle.
    - width: Width of the rectangle.
    - height: Height of the rectangle.
    - linestyle: (Optional) Line style of the rectangle's outline.
    - color: (Optional) Color of the rectangle's outline.
    - linewidth: (Optional) Width of the rectangle's outline.
    """
    # Calculate the lower-left corner of the rectangle
    lower_left = (center[0] - width / 2, center[1] - height / 2)
    
    # Create a Rectangle patch
    rect = patches.Rectangle(lower_left, width, height, 
                             linestyle=linestyle, edgecolor=color, 
                             linewidth=linewidth, facecolor='none', 
                             zorder=zorder)
    
    # Add the rectangle to the axis
    ax.add_patch(rect)

def rotate_points_cw(x, z, r_deg, xr, zr):
    # Convert degrees to radians for rotation
    r_rad = np.radians(r_deg)
    
    # Rotation matrix for clockwise rotation
    # Note that for a clockwise rotation, the sin terms change sign.
    rotation_matrix = np.array([[np.cos(r_rad), np.sin(r_rad)],
                                [-np.sin(r_rad), np.cos(r_rad)]])
    
    # Create an array of the original points
    points = np.vstack((x, z))
    
    # Translate points to the origin
    pivot = np.array([[xr], [zr]])
    points_translated = points - pivot
    
    # Apply the rotation matrix to the translated points
    points_rotated = np.dot(rotation_matrix, points_translated)
    
    # Translate the points back to the original pivot
    points_final = points_rotated + pivot
    
    return points_final[0], points_final[1]

# Managing INFZ packets
def get_first_INFZ_packet(pcap_path):
    return next(infz_pkts_iter(pcap_path))

def get_number_from_bytes(pkt, byte_location):
    data_bytes = pkt[byte_location[0]:byte_location[0] + byte_location[1]]
    return int.from_bytes(data_bytes, byteorder='little')

def extract_SN(pkt):
    return get_number_from_bytes(pkt, SN_BYTES)

# Add scanline entry index column to data based on jumps in row index
def add_entry_and_point_index(df: pd.DataFrame):
    # Calculate the difference between the current and previous row indices
    df.insert(0, 'point_index', df.index.to_series())
    df['index_diff'] = df.point_index.diff()

    # Initialize the entry_index column
    df.insert(1, 'scanline_index', 0)

    # Increment the entry_index for rows where the index gap is greater than 1
    df['scanline_index'] = (df['index_diff'] > 1).cumsum()

    # Add the index along each scanline
    df.insert(2, 'on_target_index', df.groupby('scanline_index').cumcount())

    pass # In-place operation

def save_figure(fig: plt.Figure, save_name, save_folder):
    if not save_folder is None:
        save_path = os.path.join(save_folder, save_name)
        plt.tight_layout()
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

def add_gridlines(ax: plt.Axes):
    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

def make_scatter_plot(df, c_values, roi_center, config: AnalysisConfig, plot_roi=True, c_roi_rect='red', vmin=None, vmax=None):
    fig = plt.figure(figsize=(5,5), dpi=300)
    ax = fig.add_subplot(111)

    cax = ax.scatter(df.x_enc, df.z_enc, c=c_values, s=0.5, cmap='turbo', vmin=vmin, vmax=vmax, zorder=3)

    if plot_roi:
        plot_rectangle(ax, roi_center, config.roi_size[0], config.roi_size[1], color=c_roi_rect, linewidth=1.0, zorder=4)

    cbar = plt.colorbar(cax)

    ax.set_xlabel('X encoder')
    ax.set_ylabel('Z encoder')

    ax.set_aspect('equal')

    return fig, ax, cbar

def power_level_distribution(df):
    pl = df.power_level.values
    
    # Calculate the histogram within the bins
    bins = np.arange(-0.5,32.5,1)
    hist, bin_edges = np.histogram(pl, bins=bins, density=True)

    # Calculate the full CDF
    sorted_pl = np.sort(pl)
    cdf_full = np.arange(1, len(pl) + 1) / len(pl)

    # Truncate the CDF to match the range of bins
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    cdf_truncated = np.interp(bin_centers, sorted_pl, cdf_full)
    
    # Plot power level distribution
    fig = plt.figure(figsize=(5,4), dpi=300)
    ax1 = fig.add_subplot(111)

    # Plot the histogram
    ax1.hist(pl, bins=bins, density=True, alpha=0.6, color='b', edgecolor='black')
    ax1.set_xlabel('Power Level')
    ax1.set_ylabel('Probability Density', color='C0')
    ax1.tick_params(axis='y', labelcolor='C0')

    # Create a secondary y-axis for the CDF
    ax2 = ax1.twinx()

    # Truncate the CDF to match the range of bins
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    cdf_truncated = np.interp(bin_centers, sorted_pl, cdf_full)

    # Plot the truncated CDF
    ax2.plot(bin_centers, cdf_truncated*100, '-o', c='C3', markersize=3, linewidth=1)
    ax2.set_ylabel('Cumulative Distribution Function [%]', color='C3')
    ax2.tick_params(axis='y', labelcolor='C3')

    # Ensure the x-axis covers the entire range of `pl`
    ax1.set_xlim([min(bins), max(bins)])

    # Set the x-axis ticks and labels
    x_ticks = list(range(31, int(min(bins)), -5))
    ax1.set_xticks(x_ticks)
    ax1.set_xticklabels(x_ticks)

    return fig, ax1, ax2

# Single pcap processing main function
def process_pcap(data_path, config: AnalysisConfig):
    # Get channel number (Rx) and distance
    data_folder = os.path.dirname(data_path)
    data_file = os.path.basename(data_path)
    filename_distance = extract_targetDistance(data_folder)
    ch_num, power_level = extract_pcap_info(data_file)

    # Update distance if it wasn't provided
    if config.target_distance is None:
        config.target_distance = filename_distance

    # Load in the pcap
    df = srax.pcap_to_df(data_path, verbose=True, ch_filter=(ch_num,))

    # Add frame numbers
    add_frame_number(df)

    # Filter down to number of frames
    df_data = df.loc[df.frame_number < config.N_frames].reset_index(drop=True)

    # Mirror encoder coordinates to match physical directions for visualization
    df_data.x_enc *= -1
    df_data.z_enc *= -1

    # Filter out encoder outliers
    df_data = filter_points_within_rectangle(df_data, (0,0), 3600, 3600)

    # Load in channel rotation list
    df_rotations = pd.read_csv(ROTATION_LIST_FILE, header=0)
    ch_rotations = dict(zip(df_rotations['Rx_channel'], df_rotations['cw_rotation']))

    # Get rotation needed for this channel
    cw_rotation = ch_rotations.get(ch_num, 0)

    # Rotate the x, z points of the channel if needed
    if cw_rotation != 0:
        # Rotate points around sub-field center
        x_r, z_r = rotate_points_cw(df_data.x_enc.values, df_data.z_enc.values, cw_rotation, 0, 0)

        # Replace points in data frame
        df_data['x_enc'] = x_r
        df_data['z_enc'] = z_r

    # Perform automatic target search
    x_c, z_c = estimate_target_center(df_data, config)
    if x_c is None: # Handle no target found
        print(f'WARNING: no target found for Rx CH{ch_num}')
        null_result = ChannelResult(
            channel = ch_num ,
            roi_data = None,
        )
        return null_result

    # Extract points in RoI
    df_roi = filter_points_within_rectangle(df_data, (x_c, z_c), config.roi_size[0], config.roi_size[1])

    # Make output folder if necessary
    if config.save_folder: 
        save_folder = os.path.join(config.save_folder, os.path.splitext(data_file)[0][:5])
        ensure_directory_exists(save_folder)

    # Make plots of interest if requested
    if config.make_plots:

        # Distance
        fig, ax, cbar = make_scatter_plot(df_data, convert_ADC_distance(df_data.distance), (x_c, z_c), config, plot_roi=True)
        cbar.set_label('Distance [m]')
        ax.set_title(f'PL{power_level}')
        save_figure(fig, f'Distance_PL{power_level}.png', save_folder)

        # Intensity
        fig, ax, cbar = make_scatter_plot(df_data, df_data.intensity, (x_c, z_c), config, plot_roi=True, vmax=MAX_INTENSITY)
        cbar.set_label('Intensity')
        ax.set_title(f'PL{power_level}')
        save_figure(fig, f'Intensity_PL{power_level}.png', save_folder)

        # Power level intensity distribution
        if np.sum(df_roi.power_level == power_level) > 100:
            int_step = 5
            int_max = 225
            intensity_bins = np.arange(-0.5+int_step,int_max+0.6,int_step)

            fig = plt.figure(figsize=(4,3), dpi=300)
            ax = fig.add_subplot(111)

            df_plot = df_roi.loc[df_roi.power_level == power_level]
            ax.hist(df_plot.intensity.values, intensity_bins, color='C0', alpha=0.8, zorder=5)

            add_gridlines(ax)

            ax.set_xlabel('Intensity')
            ax.set_ylabel('Histogram')
            ax.set_title(f'PL{power_level} RoI intensity distribution', fontsize=12)
            save_figure(fig, f'IntensityDistributionRoI_PL{power_level}.png', save_folder)

    if config.display_plots:
        plt.show()
    else:
        plt.close('all')

    # Clean up dataframe
    df_roi['distance_m'] = convert_ADC_distance(df_roi.distance)
    df_roi = df_roi.round(4)

    # Save the points to a csv file if requested
    if config.save_folder: 
        csv_path = os.path.join(save_folder, f'points_on_target_PL{power_level}.csv')
        df_roi.to_csv(csv_path, index=False, header=True)

    result = ChannelResult(
        channel = ch_num ,
        roi_data = df_roi ,
    )
    return result


# TEMP test script
if __name__ == '__main__':

    data_path = os.path.join(data_fldr, data_file)

    result = process_pcap(data_path, config)

    plt.show()







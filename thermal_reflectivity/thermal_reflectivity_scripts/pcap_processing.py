import numpy as np
import pandas as pd
pd.options.mode.chained_assignment = None  # default='warn'
import os
import copy
import re

from nova_pcap_tools import srax_pcap_reader as srax
from data_definitions import AnalysisConfig, convert_ADC_distance
from nova_packets import infz_pkts_iter

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# TEMP INPUTS

data_fldr = r'\\10.11.0.11\share\Gang\Nova\Nova-B3\Nova B3-thermal-data\1098604_thermalRefl_FW312023-Mid-gain_20240905-2237'
data_file = 'FW312023-Mid-gain_Tx34_40.0m_90refl_T75.1C_SRAX_PL30.pcap'

config = AnalysisConfig(
    Rx_ch = 10 , # Channel
    N_frames = 100 , # Max number of frames to analyze
    target_distance = None , # [m]
    target_distance_tolerance = 2.0 , # [m]
    roi_size = (300, 300) , # (x width, z height) [enc counts]
    roi_center = (-75, 50) , # (x0, z0) [enc counts]
    use_linear_fit = False ,
    pivot_temperature = 45.0 , # [degC]
    make_plots = True ,
    save_folder = r'H:\junk\test_Gang_thermalRefl_analysis' ,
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
FIRST_BLADE_TEMP_BYTES = (132, 2)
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

def parse_filename(filename):
    """
    Parses the given string using regular expressions to extract the required information.
    
    Parameters:
    input_str (str): The input string to parse.
    
    Returns:
    dict: A dictionary with the extracted information.
    """
    # Define regex patterns for each piece of data to extract
    pattern = (
        r'(?P<note>.+?)_'                     # Captures everything before the first '_' as the note
        r'(?P<distance>\d+\.\d+)m_'           # Captures the float before 'm' as distance
        r'(?P<refl>\d+)refl_'                 # Captures the integer before 'refl'
        r'T(?P<temperature>\d+\.\d+)C_'       # Captures the temperature between T and C
        r'SRAX_PL(?P<power_level>\d+)'        # Captures the integer after PL as power level
    )

    # Apply the regex pattern
    match = re.match(pattern, filename)

    if match:
        # Return a dictionary with the parsed data
        output = {
            'note': match.group('note'),
            'distance': float(match.group('distance')),
            'refl': int(match.group('refl')),
            'temperature': float(match.group('temperature')),
            'power_level': int(match.group('power_level')),
        }
        return output
    else:
        raise ValueError("Input string format does not match the expected pattern.")

def ensure_directory_exists(directory_path):
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)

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

def filter_points_within_rectangle(df, center, width, height) -> pd.DataFrame:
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

def get_all_INFZ_packets(pcap_path):
    return list(infz_pkts_iter(pcap_path))

def get_number_from_bytes(pkt, byte_location):
    data_bytes = pkt[byte_location[0]:byte_location[0] + byte_location[1]]
    return int.from_bytes(data_bytes, byteorder='little')

def extract_SN(pkt):
    return get_number_from_bytes(pkt, SN_BYTES)

def extract_iguana_temps(pkt, n_iguanas=12):
    iguana_temps = []
    for i in range(n_iguanas):
        # Step along to each iguana byte location
        IG_bytes = (FIRST_BLADE_TEMP_BYTES[0] + i * FIRST_BLADE_TEMP_BYTES[1], FIRST_BLADE_TEMP_BYTES[1])
        IG_temp = get_number_from_bytes(pkt, IG_bytes)
        IG_temp = IG_temp / 100 - 273.15
        iguana_temps.append(IG_temp)
    return np.array(iguana_temps)

def extract_avg_iguana_temps(pkts):
    temp_list = []
    for pkt in pkts:
        temp_list.append( extract_iguana_temps(pkt) )
    iguana_temps = np.array(temp_list)
    return iguana_temps.mean(axis=0)

def save_figure(fig: plt.Figure, save_name, save_folder):
    if not save_folder is None:
        save_path = os.path.join(save_folder, save_name)
        plt.tight_layout()
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

def add_gridlines(ax: plt.Axes):
    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

def make_scatter_plot(df, c_values, roi_center, config: AnalysisConfig, plot_roi=True, c_roi_rect='k', vmin=None, vmax=None):
    fig = plt.figure(figsize=(4,4), dpi=300)
    ax = fig.add_subplot(111)

    cax = ax.scatter(df.x_enc, df.z_enc, c=c_values, s=0.5, cmap='rainbow', vmin=vmin, vmax=vmax, zorder=3)

    if plot_roi:
        plot_rectangle(ax, roi_center, config.roi_size[0], config.roi_size[1], color=c_roi_rect, linewidth=1.0, zorder=4)

    cbar = plt.colorbar(cax, orientation='horizontal', ax=ax, location='top', shrink=0.72)
    cbar.ax.xaxis.set_ticks_position('top')
    cbar.ax.xaxis.set_label_position('top')

    ax.set_xlabel('X encoder')
    ax.set_ylabel('Z encoder')

    ax.set_aspect('equal')

    return fig, ax, cbar


# Single pcap processing main function
def process_pcap(data_path, config: AnalysisConfig):
    # Parse information from filename
    filename = os.path.basename(data_path)
    fn_info = parse_filename(filename)

    # Get channel number (Rx) and distance
    ch_num = config.Rx_ch

    # Load in the pcap
    df, infz_pkts = srax.read_all_cep_packets(data_path, verbose=config.verbose, ch_filter=(ch_num,))

    # Get sensor serial number
    sensor_sn = extract_SN(infz_pkts[0])

    # Get average temperature from INFZ
    rx_blade_num = ch_num // 4
    tx_blade_num = tx_to_rx_ch(ch_num) // 4
    iguana_temps = extract_avg_iguana_temps(infz_pkts)
    avg_iguana_temp = np.mean(iguana_temps)
    tx_iguana_temp = iguana_temps[tx_blade_num]
    rx_iguana_temp = iguana_temps[rx_blade_num]

    # Check requested distance for filtering
    if not config.target_distance is None:
        target_distance = config.target_distance
    else:
        target_distance = fn_info['distance']

    # Add frame numbers
    add_frame_number(df)

    # Filter down to number of frames
    df_data = df.loc[df.frame_number < config.N_frames].reset_index(drop=True)

    # Mirror encoder coordinates to match physical directions for visualization
    df_data.x_enc *= -1
    df_data.z_enc *= -1

    # Filter out encoder outliers
    df_data = filter_points_within_rectangle(df_data, (0,0), 1800*2, 1800*2)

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

    # User specified target center
    x_c, z_c = config.roi_center

    # Extract points in RoI
    df_roi = filter_points_within_rectangle(df_data, (x_c, z_c), config.roi_size[0], config.roi_size[1])

    # Filter by distance
    df_roi['distance_m'] = convert_ADC_distance(df_roi.distance)
    df_valid = df_roi.loc[df['invalid_flag'] == 0]
    df_valid = df_valid.loc[df_valid['distance_m'].between(target_distance - config.target_distance_tolerance, target_distance + config.target_distance_tolerance)]

    # Make plots of interest if requested
    if config.make_plots:

        # Distance
        fig, ax, cbar = make_scatter_plot(df_data, convert_ADC_distance(df_data.distance), (x_c, z_c), config, 
                                          vmin=2, vmax=45, plot_roi=True)
        cbar.set_label('Distance [m]')
        # save_figure(fig, 'Distance.png', save_folder)

        plt.tight_layout()

        # Intensity
        fig, ax, cbar = make_scatter_plot(df_data, df_data.intensity, (x_c, z_c), config, 
                                          plot_roi=True, vmax=MAX_INTENSITY)
        cbar.set_label('Intensity')
        # save_figure(fig, 'Intensity.png', save_folder)

        plt.tight_layout()

    # Compute stats of interest for points in the RoI

    # Number of points and invalid/saturated rates
    N_points = len(df_valid)
    N_invalid = np.sum(df_roi['invalid_flag'].values)
    Rate_invalid = N_invalid / len(df_roi)
    N_saturated = np.sum(df_valid['saturated_flag'].values)
    Rate_saturated = N_saturated / len(df_roi)

    # Intensity statistics
    if N_points == 0:
        signal_mean = np.nan
        signal_sigma = np.nan
    else:
        signal_mean = np.mean(df_valid.intensity.values)
        signal_sigma = np.std(df_valid.intensity.values)

    result = {
        'SerialNumber': sensor_sn ,
        'Rx_ch': ch_num ,
        'TargetDistance': fn_info['distance'] ,
        'TargetReflectivity': fn_info['refl'] ,
        'PowerLevel': fn_info['power_level'] ,
        'Temperature_avg': avg_iguana_temp ,
        'Temperature_laser': tx_iguana_temp ,
        'Temperature_apd': rx_iguana_temp ,
        'N_points': N_points ,
        'SignalMean': signal_mean ,
        'SignalStd': signal_sigma ,
        'InvalidFraction': Rate_invalid ,
        'SaturatedFraction': Rate_saturated ,
        'Filename_note': fn_info['note'] ,
    }

    return result


# TEMP test script
if __name__ == '__main__':

    data_path = os.path.join(data_fldr, data_file)

    result = process_pcap(data_path, config)

    for key, value in result.items():
        print(f'{key}: {value}')

    plt.show()







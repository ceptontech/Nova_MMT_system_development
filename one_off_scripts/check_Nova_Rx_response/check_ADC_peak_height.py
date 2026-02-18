import numpy as np
import pandas as pd
import os
import re
from scipy.signal import butter, filtfilt
from tqdm import tqdm

from nova_pcap_tools import adc_packets as adcp
from nova_pcap_tools import adc_pcap_reader as adcr

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

data_fldr = r'\\ct\share\Xiang\Software\iguana4_newbatch\TIA_stability'

CUTOFF_FREQ = 100e6 # [Hz] Lowpass filtering of waveform
PEAK_THRESHOLD = 35 # [cts]

save_csv = False
save_name = 'Measured_Rx_peak_heights.csv'

datasets_to_plot = [
    ( # Repeatability test
        'Repeatability test — Ch32' ,
        (
            ('32', 'C0') ,
            ('32_2', 'C3') ,
        )
    ) ,
    ( # New/Old comp -- 0 vs 24
        'Ch 0 (New) vs CH 24 (Old)' ,
        (
            ('24', 'C0') ,
            ('0', 'C3') ,
        )
    ) ,
    ( # New/Old comp -- 4 vs 28
        'Ch 4 (New) vs CH 28 (Old)' ,
        (
            ('28', 'C0') ,
            ('4', 'C3') ,
        )
    ) ,
    ( # New/Old comp -- 8 vs 32
        'Ch 8 (New) vs CH 32 (Old)' ,
        (
            ('32', 'C0') ,
            ('8', 'C3') ,
        )
    ) ,
    ( # New/Old comp -- 12 vs 36
        'Ch 12 (New) vs CH 36 (Old)' ,
        (
            ('36', 'C0') ,
            ('12', 'C3') ,
        )
    ) ,
    ( # New/Old comp -- 16 vs 40
        'Ch 16 (New) vs CH 40 (Old)' ,
        (
            ('40', 'C0') ,
            ('16', 'C3') ,
        )
    ) ,
    ( # New/Old comp -- 20 vs 44
        'Ch 20 (New) vs CH 44 (Old)' ,
        (
            ('44', 'C0') ,
            ('20', 'C3') ,
        )
    ) ,
]

color_dict = {
    '0': 'C3' ,
    '4': 'C3' ,
    '8': 'C3' ,
    '12': 'C3' ,
    '16': 'C3' ,
    '20': 'C3' ,
    '24': 'C0' ,
    '28': 'C0' ,
    '32': 'C0' ,
    '32_2': 'C0' ,
    '36': 'C0' ,
    '40': 'C0' ,
    '44': 'C0' ,
}

# FUNCTION DEFS

def find_files(directory, string, file_extension):
    # Get all the filenames in the directory.
    if type(directory) == list:
        filenames = directory
    else:
        filenames = os.listdir(directory)

    # Create a list to store the results.
    results = []

    # Iterate over the filenames
    for filename in filenames:
    # Check if the filename contains the requested string.
        if string.lower() in filename.lower():
            # Check if the filename has the requested file extension.
            if filename.endswith(file_extension):
                # Add the filename to the results list.
                results.append(filename)

    # Return the results list.
    return results

# Function to get relative focus position
def extract_channel_number(filename):
    # The regex is case insensitive due to the re.IGNORECASE flag
    pattern = re.compile(r'ch(-?\d+)', re.IGNORECASE)
    
    ch = None
    match = pattern.search(os.path.basename(filename))
    if match:
        # The regex is case insensitive due to the re.IGNORECASE flag
        ch = int(match.group(1))
    
    return ch

# Apply butterfield low-pass filter
def apply_low_pass_filter(y, cutoff_freq, sample_rate, order=4):
    # Normalize the cutoff frequency with respect to the Nyquist frequency
    nyquist = 0.5 * sample_rate
    normalized_cutoff = cutoff_freq / nyquist

    # Design a Butterworth filter
    b, a = butter(order, normalized_cutoff, btype='low', analog=False)

    # Apply the filter using filtfilt for zero-phase filtering
    filtered_signal = filtfilt(b, a, y)

    return filtered_signal

def find_maxima_in_intervals(signal, threshold):
    """
    Find intervals in the signal where values exceed the threshold, and return
    the maximum value from each interval.

    Parameters:
    - signal: 1D numpy array, the input signal.
    - threshold: float, the threshold value.

    Returns:
    - maxima: List of maximum values from each interval exceeding the threshold.
    """
    # Identify where the signal exceeds the threshold
    above_threshold = signal > threshold

    # Find the start and end indices of intervals where the condition is True
    intervals = np.where(np.diff(above_threshold.astype(int)) != 0)[0]

    maxima = []
    if above_threshold[0]:  # If the first element starts above threshold
        intervals = np.insert(intervals, 0, -1)
    if above_threshold[-1]:  # If the last element ends above threshold
        intervals = np.append(intervals, len(signal) - 1)
    
    # Group into start-end pairs
    interval_pairs = intervals.reshape(-1, 2)

    # Find maxima in each interval
    for start, end in interval_pairs:
        maxima.append(np.max(signal[start + 1:end + 1]))
    
    return maxima

# Function to loop through waveforms and get peak values
def get_peak_values(waveforms: np.ndarray) -> np.ndarray:
    max_values = []
    for waveform in waveforms:
        wf_filt = apply_low_pass_filter(waveform, CUTOFF_FREQ, 2e9, order=5)
        max_values += find_maxima_in_intervals(wf_filt, PEAK_THRESHOLD)
    return np.array(max_values)

# Function to analyze all data from a given folder into dictionary
def analyze_folder(data_fldr: str) -> dict[str,np.ndarray]:
    # Find pcap files in folder
    files = find_files(data_fldr, 'ch', 'pcap')

    # Instantitate output
    out_dict = {}

    # Loop through pcaps
    for i, file in enumerate(files):
        print(f'Working on {file} (#{i} of {len(files)+1})...')
        ch_num = extract_channel_number(file)
        data_path = os.path.join(data_fldr, file)
        adc_data = adcr.read_nova_adc_data(data_path)

        # Get peak values
        peak_vals = get_peak_values(adc_data)

        # Check if channel is already in dictionary keys
        if str(ch_num) in out_dict.keys():
            out_dict[str(ch_num) + '_2'] = peak_vals
        else:
            out_dict[str(ch_num)] = peak_vals

    print('Analysis complete!!')

    return out_dict

def extract_first_integer(key):
    # Split the key by underscore and take the first part
    first_part = key.split('_')[0]
    return int(first_part)

# Function to get signal distribution from signal max values
def get_signal_dist(signal_values: np.ndarray):
    bins = np.arange(-0.5, 128.5, 1)
    hist, bin_edges = np.histogram(signal_values, bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers, hist

def initialize_plot(figsize=(4,4), dpi=300, **kwargs):
    fig = plt.figure(figsize=figsize, dpi=dpi, **kwargs)
    ax = fig.add_subplot(111)
    return fig, ax

GRID_COLOR = '#DDDDDD'
# Add gridlines to plot
def add_gridlines(ax: plt.Axes) -> None:
    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

def make_plot(datasets: list[tuple[np.ndarray, str, str]]) -> tuple[plt.Figure, plt.Axes]:
    # Initialize plot
    fig, ax = initialize_plot(figsize=(5,3), dpi=300)

    # Add each dataset to plot
    for data, p_color, label in datasets:
        x, y = get_signal_dist(data)
        ax.plot(x, y, '-', c=p_color, linewidth=1.0, zorder=5, label=label)
        ax.scatter(x, y, s=3, color=p_color, zorder=6)
        ax.axvline(np.mean(data), linestyle='--', color=p_color, linewidth=1.0, alpha=0.5, zorder=4)

    ax.set_xlabel('Peak height [counts]')
    ax.set_ylabel('Histogram')

    ax.legend(fontsize=8)

    add_gridlines(ax)

    return fig, ax

def make_box_plots(data_dict: dict, color_dict: dict) -> tuple[plt.Figure, plt.Axes]:

    # Prepare data for the box plot
    labels = ['Ch ' + key for key in data_dict.keys()]
    data = [data_dict[key] for key in data_dict.keys()]
    colors = [color_dict.get(key, '#BBBBBB') for key in data_dict.keys()]

    # Initiate plot 
    fig, ax = initialize_plot(figsize=(8,3), dpi=300)

    box = ax.boxplot(
        data,
        patch_artist=True,  # Allows us to color the boxes
        labels=labels,
        showfliers= False,
        medianprops=dict(color='none') ,  # Make the median line invisible
        showmeans=False ,  # We will manually add mean markers
    )

    # Customize the box plots with colors and add mean/median markers
    for i, (patch, d) in enumerate(zip(box['boxes'], data)):
        # Set box color
        patch.set_facecolor(colors[i])
        
        # Add mean marker
        mean_value = np.mean(d)
        ax.plot(
            [i + 1], [mean_value],
            color='black', linestyle='', marker='o', markersize=4, label='Mean' if i == 0 else '_nolegend_'
        )
        
        # Add median marker
        median_value = np.median(d)
        ax.plot(
            [i + 1], [median_value],
            color='black', linestyle='', marker='s', markersize=4, label='Median' if i == 0 else '_nolegend_'
        )

    plt.xticks(rotation=60, ha='center', va='top')

    # Add legend for markers
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))

    # Customize plot
    ax.set_title("Summary of measured signals")
    ax.set_xlabel("Channels")
    ax.set_ylabel("Signal values")

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR, axis='y')
    ax.minorticks_on()
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR, axis='y')
    
    return fig, ax


# PROCESSES

if __name__ == '__main__':

    results = analyze_folder(data_fldr)

    for dataset in datasets_to_plot:
        p_title = dataset[0]
        data_to_plot = dataset[1]

        # Make input data description for plotting
        plot_data = []
        for data_key, p_color in data_to_plot:
            data_name = 'Ch ' + data_key
            data = results[data_key]
            plot_data.append(
                (data, p_color, data_name)
            )

        fig, ax = make_plot(plot_data)
        ax.set_title(p_title)

        plt.show()

    # Sort dictionary by keys
    results = dict(sorted(results.items(), key=lambda item: extract_first_integer(item[0])))

    # Make summary box plot
    fig, ax = make_box_plots(results, color_dict)
    ax.set_ylim(-2,128)
    plt.show()

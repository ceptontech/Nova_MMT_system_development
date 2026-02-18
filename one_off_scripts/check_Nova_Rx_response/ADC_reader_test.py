import numpy as np
import os
from scipy.signal import butter, filtfilt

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
data_file = 'TIA_ch12.pcap'

# FUNCTION DEFS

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


# PROCESSES

if __name__ == '__main__':

    data_path = os.path.join(data_fldr, data_file)

    # # Load in packets
    # pkts = list(adcp.new_packet_iter(data_path))

    # # Extract data from packets
    # adc_waveform_list = []
    # for pkt in pkts:
    #     data_i = pkt.data

    #     adc_waveform_list.append(np.frombuffer(data_i, dtype=np.uint8))

    adc_waveform_data = adcr.read_nova_adc_data(data_path)

    # Plot results
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    for i, (waveform) in enumerate(adc_waveform_data[:10]):
        p_color = f'C{i % 10}'
        ax.plot(waveform, '-', c=p_color, linewidth=1.5, alpha=0.5)
        wf_filt = apply_low_pass_filter(waveform, 100e6, 2e9, order=5)
        ax.plot(wf_filt, '-', c=p_color, linewidth=0.75)
        
    max_vals = []
    for waveform in adc_waveform_data:
        wf_filt = apply_low_pass_filter(waveform, 100e6, 2e9, order=5)
        max_vals_i = find_maxima_in_intervals(wf_filt, 35)
        max_vals += max_vals_i

    ax.set_xlim(right=600)

    plt.show()

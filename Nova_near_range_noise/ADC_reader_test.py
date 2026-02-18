import numpy as np
import os

from nova_pcap_tools import adc_packets as adcp
from nova_pcap_tools import adc_pcap_reader as adcr

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

data_fldr = r'\\ct\share\Logan\Nova\laser_power\NovaB3_power\NovaB3_unit4\adc_pcaps'
data_file = 'NovaB3_CH38_PL27_23.8m_11percentTarget_125HVint.pcap'

# FUNCTION DEFS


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

    for waveform in adc_waveform_data[:10]:
        ax.plot(waveform)

    ax.set_xlim(right=200)

    plt.show()

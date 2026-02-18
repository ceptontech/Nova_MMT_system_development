import numpy as np
import os

from .adc_packets import new_packet_iter

# INPUTS


# FUNCTION DEFS

def read_nova_adc_data(data_path):

    # Load in data from pcap packets
    pkts = list(new_packet_iter(data_path))

    # Instantiate output list
    waveform_data_list = []

    # Loop through packets and extract waveform data
    for pkt in pkts:
        waveform_data = np.frombuffer(pkt.data, dtype=np.uint8) # ADC should be unsigned 8-bit array

        waveform_data_list.append(waveform_data)

    return np.row_stack(waveform_data_list)

# PROCESSES


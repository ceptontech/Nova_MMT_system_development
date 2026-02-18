import numpy as np
import pandas as pd
import os

from .stdv_packets import new_STDV_iter

# INPUTS

# PARAMETERS

N_CHANNELS = 48
DISTANCE_SCALE = 0.005 # [m per count]

PACKET_TO_DATAFRAME_COLUMNS = { # Packet name: (Data frame name, scale value)
    'x': ('x', DISTANCE_SCALE),
    'y': ('y', DISTANCE_SCALE),
    'z': ('z', DISTANCE_SCALE),
    'reflectivity': ('reflectivity', None),
    'channel_id': ('rx_channel', None),
    'saturated': ('saturated_flag', None),
    'low_snr': ('low_SNR_flag', None),
    'frame_parity': ('frame_parity_flag', None),
    'frame_boundary': ('frame_boundary_flag', None),
    'second_return': ('second_return_flag', None),
    'no_return': ('invalid_flag', None),
    'noise_point': ('noise_point_flag', None),
    'blockage': ('blockage_flag', None),
}


# FUNCTION DEFS

def process_point(pt):
    # Instantiate a dictionary describing this point
    pt_dict = {}
    # Grab all attributes in definition
    for packet_variable, (df_variable, scale) in PACKET_TO_DATAFRAME_COLUMNS.items():
        variable_value = getattr(pt, packet_variable)
        if scale:
            pt_dict[df_variable] = scale * variable_value
        else:
            pt_dict[df_variable] = variable_value

    return pt_dict

def process_packet(pkt, ch_filter=None):

    if type(ch_filter) == int:
        ch_filter = (ch_filter,)
    elif type(ch_filter) == type(None):
        ch_filter = tuple([i for i in range(N_CHANNELS)])

    # Make dictionaries out of each point if they satisfy the channel filter
    dict_list = [process_point(pt) for pt in pkt.points if pt.channel_id in ch_filter]

    # Return the data frame for this point
    return pd.DataFrame(dict_list)

def pcap_to_df(pcap_path, **kwargs):
    # Load packets from pcap
    pkts = list(new_STDV_iter(pcap_path))

    # Instantiate data frame list
    df_list = []

    # Loop through packets and load data
    for pkt in pkts:
        df_list.append(process_packet(pkt, **kwargs))

    # Concatenate all pandas data frames
    return pd.concat(df_list)    

# PROCESSES




import numpy as np
import pandas as pd
import os
import dpkt
from tqdm import tqdm

from . import srax

# PARAMETERS

N_CHANNELS = 48 # Nova-specific

PACKET_TO_DATAFRAME_COLUMNS = { # Packet name: (Data frame name, scale value)
    'x': ('x_enc', None),
    'z': ('z_enc', None),
    'distance': ('distance', None),
    'intensity': ('intensity', None),
    'laser_id': ('rx_channel', None),
    'power': ('power_level', None),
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

def is_srax_Packet(raw_bytes):
    return raw_bytes[:4] == srax.SIGNATURE

def is_infz_Packet(raw_bytes):
    return raw_bytes[:4] == srax.INFZ_SIGNATURE

def new_srax_iter(filename):
    assert os.path.isfile(filename)

    with open(filename, "rb") as fd:
        reader = dpkt.pcap.Reader(fd)

        for _, rawdata in reader:
            eth_frame = dpkt.ethernet.Ethernet(rawdata)

            if eth_frame.type == dpkt.ethernet.ETH_TYPE_IP:
                ip_frame = eth_frame.data

                if ip_frame.p == dpkt.ip.IP_PROTO_UDP and (
                    not ip_frame.mf and ip_frame.offset == 0
                ):  # not a fragment:

                    dgram = ip_frame.udp

                    if is_srax_Packet(dgram.data):
                        yield srax.SRAXPacket.from_buffer_copy(dgram.data)

def parse_packets(filename):
    assert os.path.isfile(filename)

    # Instantiate outputs
    infz_packets = []
    srax_packets = []

    with open(filename, "rb") as fd:
        reader = dpkt.pcap.Reader(fd)

        for _, rawdata in reader:
            eth_frame = dpkt.ethernet.Ethernet(rawdata)

            if eth_frame.type == dpkt.ethernet.ETH_TYPE_IP:
                ip_frame = eth_frame.data

                if ip_frame.p == dpkt.ip.IP_PROTO_UDP and (
                    not ip_frame.mf and ip_frame.offset == 0
                ):  # not a fragment:

                    dgram = ip_frame.udp

                    if is_srax_Packet(dgram.data):
                        srax_packets.append( srax.SRAXPacket.from_buffer_copy(dgram.data) )

                    if is_infz_Packet(dgram.data):
                        infz_packets.append( dgram.data )

    return srax_packets, infz_packets


def process_point(pt, ts_ref):
    pt_dict = {}

    # Get timestamp for point
    pt_dict['timestamp'] = ts_ref + pt.time_offset

    # Grab all attributes in definition
    for packet_variable, (df_variable, scale) in PACKET_TO_DATAFRAME_COLUMNS.items():
        variable_value = getattr(pt, packet_variable)
        if scale:
            pt_dict[df_variable] = scale * variable_value
        else:
            pt_dict[df_variable] = variable_value

    return pt_dict

def process_packet(pkt, ch_filter=None, temperature=False):

    if type(ch_filter) == int:
        ch_filter = (ch_filter,)
    elif type(ch_filter) == type(None):
        ch_filter = tuple([i for i in range(N_CHANNELS)])

    # Check the number of valid points in the packet
    if pkt.point_count < len(pkt.points):
        points = pkt.points[:pkt.point_count]
    else:
        points = pkt.points

    # Make dictionaries out of each point if they satisfy the channel filter
    dict_list = [process_point(pt, pkt.reference_timestamp) for pt in points if pt.laser_id in ch_filter]

    # Get temperatures if requested
    if temperature:
        temp_iox = pkt.temperature_iox
        temp_iguanas = pkt.temperature_iguana

        for pt_d in dict_list:
            pt_d['temp_iox'] = temp_iox
            for i, t_ig in enumerate(temp_iguanas):
                pt_d[f'temp_IG{i}'] = t_ig

    return dict_list

def pcap_to_df(pcap_path, verbose=False, **kwargs):
    # Load packets from pcap
    if verbose:
        print('Loading pcap data...')
    pkts = list(new_srax_iter(pcap_path))

    # Process packets in parallel
    if verbose:
        all_dicts = [process_packet(pkt, **kwargs) for pkt in tqdm(pkts)]
    else:
        all_dicts = [process_packet(pkt, **kwargs) for pkt in pkts]

    # Flatten the list of lists into a single list
    all_dicts_flat = [item for sublist in all_dicts for item in sublist]

    # Convert to DataFrame
    df = pd.DataFrame(all_dicts_flat)

    if verbose:
        print('Pcap loading complete!')

    return df

def pkts_to_df(pkts, verbose=False, **kwargs):
    # Load packets from pcap
    if verbose:
        print('Loading pcap data...')

    # Process packets in parallel
    if verbose:
        all_dicts = [process_packet(pkt, **kwargs) for pkt in tqdm(pkts)]
    else:
        all_dicts = [process_packet(pkt, **kwargs) for pkt in pkts]

    # Flatten the list of lists into a single list
    all_dicts_flat = [item for sublist in all_dicts for item in sublist]

    # Convert to DataFrame
    df = pd.DataFrame(all_dicts_flat)

    if verbose:
        print('Pcap loading complete!')

    return df

def read_all_cep_packets(pcap_path, **kwargs):
    srax_pkts, infz_pkts = parse_packets(pcap_path)

    # Parse SRAX packets
    df = pkts_to_df(srax_pkts, **kwargs)

    return df, infz_pkts

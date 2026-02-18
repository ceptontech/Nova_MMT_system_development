import numpy as np
import pandas as pd
import os

import dpkt
from tqdm import tqdm

STDV_SIGNATURE = b"STDV"

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# N_per_file = 60000
N_per_file = 100000
N_files = 5

# Read location
read_fldr = r'D:\data\Ultra\Nissan_demo_prep_May2025\example_data\Nissan_demo'
read_name = '20250508215649.pcap'

# Write location
write_fldr = r'D:\data\Ultra\Nissan_demo_prep_May2025\example_data\Nissan_demo'
write_name = 'Nissan_test_drive_{0}.pcap'

# PARAMETERS


# FUNCTION DEFS

def isSTDV_Packet(raw_bytes):
    return raw_bytes[:4] == STDV_SIGNATURE

# PROCESSES

if __name__ == '__main__':

    read_path = os.path.join(read_fldr, read_name)
    write_path = os.path.join(write_fldr, write_name)

    N_pkt = 0
    file_idx = 0

    with open(read_path, 'rb') as read:
        reader = dpkt.pcap.Reader(read)

        N_stdv_pkt = 0
        N_f = 0

        while N_f < N_files:

            with open(write_path.format(N_f), 'wb') as write:

                writer = dpkt.pcap.Writer(write)

                N_stdv_pkt = 0

                while N_stdv_pkt < N_per_file:

                    ts, pkt = reader.next()

                    eth = dpkt.ethernet.Ethernet(pkt)

                    ## if not ip packet, just write the packet in
                    try:
                        ip = eth.data
                    except:
                        writer.writepkt_time(pkt, ts)
                        continue

                    if isSTDV_Packet(ip.udp.data):
                        N_stdv_pkt += 1 

                    writer.writepkt_time(eth.pack(), ts)

                writer.close()

            N_f += 1
            print(f'Done with file #{N_f} of {N_files}...')




    # with open(read_path, 'rb') as read, open(write_path.format(0), 'wb') as write:
    #     reader = dpkt.pcap.Reader(read)
    #     # writer = dpkt.pcap.Writer(write)

    #     for ts, pkt in tqdm(reader):
    #         eth = dpkt.ethernet.Ethernet(pkt)

    #         # writer.writepkt_time(pkt, ts)

    #         ## if not ip packet, just write the packet in
    #         try:
    #             ip = eth.data
    #         except:
    #             # writer.writepkt_time(pkt, ts)
    #             continue

    #         if isSTDV_Packet(ip.udp.data):
    #             N_pkt += 1
    #             print(N_pkt)


    #         if N_pkt > 100: 
    #             break

    #         # writer.writepkt_time(eth.pack(), ts)

    #     # writer.close()





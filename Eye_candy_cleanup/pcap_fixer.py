import numpy as np
import pandas as pd
import os

import dpkt
from tqdm import tqdm

import sys
package_path = r'..\Nova_near_range_noise'
sys.path.append(os.path.abspath(package_path))

from nova_pcap_tools.stdv_packets import STDVPoint, STDVPacket

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Read location
read_fldr = r'C:\Users\Logan\Data\Nova\koito_eye_candy'
read_name = 'null.pcap'

# Write location
write_fldr = r'C:\Users\Logan\Data\Nova\koito_eye_candy\cleaned_pcaps'
write_name = read_name

# PARAMETERS

STDV_MIN_LEN = 1000

# FUNCTION DEFS

# PROCESSES

if __name__ == '__main__':

    read_path = os.path.join(read_fldr, read_name)
    write_path = os.path.join(write_fldr, write_name)

    len_list = []
    with open(read_path, 'rb') as read, open(write_path, 'wb') as write:
        reader = dpkt.pcap.Reader(read)
        writer = dpkt.pcap.Writer(write)

        for ts, pkt in tqdm(reader):
            eth = dpkt.ethernet.Ethernet(pkt)

            ## if not ip packet, just write the packet in
            try:
                ip = eth.data
            except:
                writer.writepkt_time(pkt, ts)
                continue

            ## if not STDV, just write the packet in
            try:
                if ip.len < STDV_MIN_LEN:
                    writer.writepkt_time(pkt, ts)
                    continue
            except: # Skip ARP and other weird packets
                continue

            spkt = STDVPacket.from_buffer_copy(ip.udp.data)

            for pt in spkt.points:

                ########################################
                # Place modification code in here
                # Make changes to pt
                if pt.channel_id not in (7, 5, 4, 6, 3, 1, 0, 2):
                    continue

                x = pt.x * 0.005
                y = pt.y * 0.005
                z = pt.z * 0.005

                distance = np.sqrt(x**2 + y**2 + z**2)

                if distance < 8: # Make top half of view invalid
                    pt.flags |= 1 << 5

                ########################################
                    
            # Repack packet
            ip.udp.data = bytes(spkt)

            writer.writepkt_time(eth.pack(), ts)

        writer.close()





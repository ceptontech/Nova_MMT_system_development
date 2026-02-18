import numpy as np
import pandas as pd
import os

from nova_pcap_tools import stdv_packets as stdvp
from nova_pcap_tools import stdv_pcap_reader as stdvr

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

data_fldr = r'C:\Users\Logan\Data\Nova\NovaB2_frontWindowNoise\data\20240110_noiseData\angle_dependence_test\P90window'
data_file = 'scene_stdv.pcap'

scale = 0.005

sel_channel = 3

# PROCESSES

if __name__ == '__main__':

    data_path = os.path.join(data_fldr, data_file)

    # # Load in packets
    # pkts = list(stdvp.new_STDV_iter(data_path))

    # point_distances = []

    # for pkt in pkts:
    #     for pt in pkt.points:

    #         if pt.channel_id == sel_channel:

    #             x = scale * pt.x
    #             y = scale * pt.y 
    #             z = scale * pt.z

    #             dist = np.sqrt(x**2 + y**2 + z**2)
    #             point_distances.append(dist)

    # Test alternative loading method
    df = stdvr.pcap_to_df(data_path, ch_filter=(sel_channel,))

    df['distance'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)

    dist = df.distance.values

    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.hist(dist[dist < 20])

    plt.show()
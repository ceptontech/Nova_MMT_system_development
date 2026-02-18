import ctypes
import dpkt
import os

# CLASS DEFS



# FUNCTION DEFS

def infz_pkts_iter(filename):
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

                    udp = ip_frame.udp

                    data = udp.data

                    if data[:4] == b"INFZ":
                        yield data

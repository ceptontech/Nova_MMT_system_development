import ctypes
import dpkt
import os

APEX_ADC_HEADER_SIGNATURE = b"ADCP"
ADC_EXT_PKT_HEADER_SIGNATURE = b"ADCX"

EXT_ADC_POINTS_COUNT = 1390
APEX_ADC_POINTS_COUNT = 1412 - 4 - 16 - 8 - 4 - 4
N_MAX_MIN_POINTS = 0


def isADCX_Packet(raw_bytes):
    return raw_bytes[:4] == ADC_EXT_PKT_HEADER_SIGNATURE


def isADCP_Packet(raw_bytes):
    return raw_bytes[:4] == APEX_ADC_HEADER_SIGNATURE


class ExtAdcPacket(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("signature", ctypes.c_char * 4),
        ("raw_x", ctypes.c_int16),
        ("raw_z", ctypes.c_int16),
        ("mixed_bits_0", ctypes.c_ubyte * 3),
        ("intensity", ctypes.c_uint8),
        ("channel", ctypes.c_uint8),
        ("mixed_bits_1", ctypes.c_uint8),
        ("sigma", ctypes.c_uint32),
        ("dc_mean", ctypes.c_ubyte),
        ("static_threshold", ctypes.c_ubyte),
        ("bitslip", ctypes.c_uint32),
        ("data", ctypes.c_uint8 * EXT_ADC_POINTS_COUNT),
    ]

    @property
    def distance(self):
        dist = 0
        for b in reversed(self.mixed_bits_0):
            dist = (dist << 8) | b
        return dist & 0xFFFFF

    @property
    def flags(self):
        return self.mixed_bits_0[2] >> 4

    @property
    def power(self):
        return self.mixed_bits_1 & 0x1F

    @property
    def bitslip_cnt(self):
        a = self.bitslip >> 8
        bitslip_cnts = []
        for _ in range(8):
            b = a & 0x7
            bitslip_cnts.append(b)
            a >>= 3
        return bitslip_cnts

    @classmethod
    def from_raw_buffer(cls, rawbytes):
        return cls.from_buffer_copy(rawbytes)


class SortBufferEntry(ctypes.Structure):
    _fields_ = [
        ("values", ctypes.c_uint8 * 4),
        ("indices", ctypes.c_uint16 * 5),
        ("_rsv1", ctypes.c_uint16),
    ]


class SumBuffer(ctypes.Structure):
    _fields_ = [("mixed", ctypes.c_uint32), ("sum_of_sqaure", ctypes.c_uint32)]

    @property
    def count(self):
        return self.mixed & 0xFFF

    @property
    def bsum(self):
        return self.mixed >> 12


class DspPeak(ctypes.Structure):
    _fields_ = [("mixed", ctypes.c_uint32)]

    @property
    def distance(self):
        return self.mixed >> 10

    @property
    def intensity(self):
        return self.mixed & 0x3FF


class NovaAdcPacket(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("signature", ctypes.c_char * 4),
        ("sort_buffer", SortBufferEntry),
        ("mixed_stat", ctypes.c_uint32 * 2),
        ("dsp_peak", DspPeak),
        ("mixed_data", ctypes.c_uint32),
        # ("max_pll_bwadj_val", ctypes.c_uint32),
        ("max_min_dists", ctypes.c_uint32 * N_MAX_MIN_POINTS),
        ("data", ((1412 - 4 - 16 - 8 - 4 - 4 - N_MAX_MIN_POINTS * 4 - 4) * ctypes.c_uint8)),
    ]

    @property
    def header(self):
        return self

    @property
    def dc_mean(self):
        return (self.mixed_stat[0] >> 16) & 0xFF

    @property
    def sigma(self):
        a = self.mixed_stat[0] & 0xFFFF
        return int(a / 48 / 48 * 128)

    @property
    def power(self):
        return (self.mixed_data >> 6) & 0x1F

    @property
    def channel(self):
        return self.mixed_data & 0x3F

    @property
    def intensity(self):
        return self.dsp_peak.intensity

    @property
    def distance(self):
        return self.dsp_peak.distance

    @property
    def peak_beg(self):
        return self.mixed_stat[1] & 0xFFFF

    @property
    def peak_end(self):
        return (self.mixed_stat[1] >> 16) & 0xFFFF

    @property
    def raw_x(self):
        return 0

    @property
    def raw_z(self):
        return 0

    def jitter_minmax_dists(self, i):
        assert 0 <= i < 28
        return self.max_min_dists[2 * i], self.max_min_dists[i * 2 + 1]

    @classmethod
    def from_raw_buffer(cls, rawbytes):
        return cls.from_buffer_copy(rawbytes)


def new_packet_iter(filename):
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

                    if dgram.dport != 8808:
                        continue

                    if isADCP_Packet(dgram.data):
                        yield NovaAdcPacket.from_raw_buffer(dgram.data)
                    elif isADCX_Packet(dgram.data):
                        yield ExtAdcPacket.from_raw_buffer(dgram.data)

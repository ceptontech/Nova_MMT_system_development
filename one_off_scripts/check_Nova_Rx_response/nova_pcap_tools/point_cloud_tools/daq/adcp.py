import ctypes

from .packet_common import *

__all__ = ["ADCPPoint", "ADCPPacket"]


class ADCPSortBuffer(ctypes.LittleEndianStructure):  # 16 bytes
    _pack_ = 1
    _fields_ = [
        ("values", ctypes.c_uint8 * 4),
        ("indices", ctypes.c_uint16 * 5),
        ("reserved", ctypes.c_uint16),
    ]


class ADCPDspPeak(ctypes.LittleEndianStructure):  # 4 bytes
    _fields_ = [
        ("bit_field_buffer", ctypes.c_uint32),
    ]
    intensity = bit_field("bit_field_buffer", 10, 9)
    distance = bit_field("bit_field_buffer", 22, 31)


class ADCPPacket(ctypes.LittleEndianStructure):  # 4 + 16 + 8 + 4 + 4 + 1376 = 1412 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("sort_buffer", ADCPSortBuffer),
        ("mixed_stat_0", ctypes.c_uint32),
        ("mixed_stat_1", ctypes.c_uint32),
        ("dsp_peak", ADCPDspPeak),
        ("mixed_data", ctypes.c_uint32),
        ("data", ctypes.c_uint8 * 1376),
    ]
    signature = str_property("signature_buffer", 4)
    dc_mean = bit_field("mixed_stat_0", 8, 23)
    peak_beg = bit_field("mixed_stat_1", 16, 15)
    peak_end = bit_field("mixed_stat_1", 16, 31)
    channel = bit_field("mixed_data", 6, 5)
    power = bit_field("mixed_data", 5, 10)

    @property
    def sigma(self) -> int:
        result = self.mixed_stat[0] & 0xFFFF
        return int(result * 128 / 48 / 48)

    @sigma.setter
    def sigma(self, value: int):
        temp = int(value * 48 * 48 / 128)
        buffer = self.mixed_stat[0] & 0xFFFF0000
        self.mixed_stat[0] = buffer | (temp & 0xFFFF)

    @property
    def intensity(self) -> int:
        return self.dsp_peak.intensity

    @intensity.setter
    def intensity(self, value: int):
        self.dsp_peak.intensity = int(value)

    @property
    def distance(self) -> int:
        return self.dsp_peak.distance

    @distance.setter
    def distance(self, value: int):
        self.dsp_peak.distance = int(value)

    @property
    def raw_x(self) -> int:
        return 0

    @property
    def raw_z(self) -> int:
        return 0


ADCPPoint = ADCPPacket

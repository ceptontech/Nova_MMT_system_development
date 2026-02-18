import ctypes
from typing import List

from .packet_common import *

__all__ = ["ADCXPoint", "ADCXPacket"]


class ADCXPacket(ctypes.LittleEndianStructure):  # 4 + 16 + 8 + 4 + 4 + 1376 = 1412 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("raw_x", ctypes.c_int16),
        ("raw_z", ctypes.c_int16),
        ("mixed_bits_0", ctypes.c_byte * 3),
        ("intensity", ctypes.c_uint8),
        ("channel", ctypes.c_uint8),
        ("mixed_bits_1", ctypes.c_uint8),
        ("sigma", ctypes.c_uint32),
        ("dc_mean", ctypes.c_ubyte),
        ("static_threshold", ctypes.c_ubyte),
        ("bitslip", ctypes.c_uint32),
        ("data", ctypes.c_uint8 * 1390),
    ]
    signature = str_property("signature_buffer", 4)
    power = bit_field("mixed_bits_1", 5, 4)

    @property
    def distance(self) -> int:
        result = int.from_bytes(self.mixed_bits_0, byteorder="little")
        return result & 0xFFFFF

    @distance.setter
    def distance(self, value: int):
        temp = value & 0xFFFFF
        self.dsp_peak.distance = (ctypes.c_byte * 3).from_buffer_copy(temp.to_bytes(3, byteorder="little"))

    @property
    def flags(self) -> int:
        return self.mixed_bits_0[2] >> 4

    @flags.setter
    def flags(self, value: int):
        temp = value & 0xF
        buffer = self.mixed_bits_0[2] & 0xF
        self.mixed_bits_0[2] = buffer | (temp << 4)

    @property
    def bitslip_cnt(self) -> List[int]:
        a = self.bitslip >> 8
        bitslip_cnts = []
        for _ in range(8):
            b = a & 0x7
            bitslip_cnts.append(b)
            a = a >> 3
        return bitslip_cnts


ADCXPoint = ADCXPacket

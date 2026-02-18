import ctypes
from typing import List

from .packet_common import *

__all__ = ["SRAXPoint", "SRAXPacket"]

N_SRAX_PTS_PER_PACKET = 108
SIGNATURE = b"SRAX"
INFZ_SIGNATURE = b"INFZ"

class SRAXPoint(ctypes.LittleEndianStructure):  # 12 bytes
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_int16),
        ("z", ctypes.c_int16),
        ("distance_intensity_buffer", ctypes.c_uint32),
        ("laser_id", ctypes.c_uint8),
        ("power_level_tia_gain_mode_buffer", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("time_offset", ctypes.c_uint8),
    ]
    distance = bit_field("distance_intensity_buffer", 20, 19)
    intensity = bit_field("distance_intensity_buffer", 12, 31)
    saturated = bit_field("flags", 1, 0)
    low_snr = bit_field("flags", 1, 1)
    frame_parity = bit_field("flags", 1, 2)
    frame_boundary = bit_field("flags", 1, 3)
    second_return = bit_field("flags", 1, 4)
    no_return = bit_field("flags", 1, 5)
    noise_point = bit_field("flags", 1, 6)
    blockage = bit_field("flags", 1, 7)
    power = bit_field("power_level_tia_gain_mode_buffer", 6, 5)
    tia_gain_mode = bit_field("power_level_tia_gain_mode_buffer", 1, 6)


class SRAXPacket(ctypes.LittleEndianStructure):  # 54 + 12 * 112 = 1398 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("header_version", ctypes.c_uint8),
        ("header_size", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
        ("reference_timestamp", ctypes.c_int64),
        ("temperature_iox_buffer", ctypes.c_uint16),
        ("temperature_iguana_buffer", ctypes.c_uint16 * 16),
        ("point_version", ctypes.c_uint8),
        ("point_size", ctypes.c_uint8),
        ("point_count", ctypes.c_uint16),
        ("points", SRAXPoint * N_SRAX_PTS_PER_PACKET),
    ]
    signature = str_property("signature_buffer", 4)

    @property
    def temperature_iox(self) -> float:
        return self.temperature_iox_buffer.value / 100 - 273.15

    @temperature_iox.setter
    def temperature_iox(self, value: float):
        self.temperature_iox_buffer = int(round((value + 273.15) * 100))

    @property
    def temperature_iguana(self) -> List[float]:
        temps = [0] * 16
        for i in range(16):
            temps[i] = self.temperature_iguana_buffer[i] / 100 - 273.15
        return temps

    @temperature_iguana.setter
    def temperature_iguana(self, value: List[float]):
        for i in range(16):
            self.temperature_iguana_buffer[i] = int(round((value[i] + 273.15) * 100))

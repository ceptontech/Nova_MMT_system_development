import ctypes

from .packet_common import *

__all__ = ["STDPPoint", "STDPPacket"]


class STDPPoint(ctypes.LittleEndianStructure):  # 9 bytes
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_int16),
        ("z", ctypes.c_int16),
        ("bit_field_buffer", ctypes.c_uint32),
        ("power", ctypes.c_uint8),
    ]
    distance = bit_field("bit_field_buffer", 19, 18)
    frame_bit = bit_field("bit_field_buffer", 1, 19)
    is_saturated = bit_field("bit_field_buffer", 1, 20)
    intensity = bit_field("bit_field_buffer", 8, 31)


class STDPPacket(ctypes.LittleEndianStructure):  # 22 + 9 * 144 = 1318 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("usec", ctypes.c_uint32),
        ("flags", ctypes.c_uint8),
        ("point_version", ctypes.c_uint8),
        ("hour", ctypes.c_uint32),
        ("reserved", ctypes.c_byte * 8),
        ("points", STDPPoint * 144),
    ]
    signature = str_property("signature_buffer", 4)
    sweep_dir = bit_field("flags", 1, 0)
    frame_start = bit_field("flags", 1, 1)
    header_contain_hour = bit_field("flags", 1, 2)

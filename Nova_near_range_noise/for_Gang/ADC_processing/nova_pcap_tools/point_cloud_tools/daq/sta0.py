import ctypes

from .packet_common import *

__all__ = ["STA0Point", "STA0Packet"]


class STA0Point(ctypes.LittleEndianStructure):  # 10 bytes
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_int16),
        ("y", ctypes.c_uint16),
        ("z", ctypes.c_int16),
        ("reflectivity", ctypes.c_uint8),
        ("relative_timestamp", ctypes.c_uint8),
        ("channel_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
    ]
    saturated = bit_field("flags", 1, 0)
    low_snr = bit_field("flags", 1, 1)
    frame_parity = bit_field("flags", 1, 2)
    frame_boundary = bit_field("flags", 1, 3)
    second_return = bit_field("flags", 1, 4)
    no_return = bit_field("flags", 1, 5)


class STA0Packet(ctypes.LittleEndianStructure):  # 60 + 10 * 6540 = 65460 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("signature_reserved", ctypes.c_byte * 4),
        ("model_number", ctypes.c_uint32),
        ("serial_number", ctypes.c_uint32),
        ("fsm_version", ctypes.c_uint32),
        ("apm_version", ctypes.c_uint32),
        ("iox_version", ctypes.c_uint32),
        ("acc_version", ctypes.c_uint32),
        ("nanosecond", ctypes.c_uint32),
        ("second_buffer", ctypes.c_byte * 6),
        ("sequence_id", ctypes.c_uint32),
        ("point_count", ctypes.c_uint16),
        ("proto_version", ctypes.c_uint16),
        ("part_number_buffer", ctypes.c_byte * 10),
        ("points", STA0Point * 6540),
    ]
    signature = str_property("signature_buffer", 4)
    second = int_property("second_buffer", 6)
    part_number = int_property("part_number_buffer", 10)

import ctypes

from .packet_common import *

__all__ = ["STDVPoint", "STDVPacket"]
__all__ += ["STDVTeraA1Point", "STDVTeraA1Packet"]
__all__ += ["STDVTeraCESPoint", "STDVTeraCESPacket"]


class STDVPoint(ctypes.LittleEndianStructure):  # 10 bytes
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_int16),
        ("y", ctypes.c_uint16),
        ("z", ctypes.c_int16),
        ("reflectivity", ctypes.c_uint8),
        ("relative_timestamp", ctypes.c_uint8),
        ("channel_id", ctypes.c_uint8),
        ("flags", ctypes.c_byte),
    ]
    saturated = bit_field("flags", 1, 0)
    low_snr = bit_field("flags", 1, 1)
    frame_parity = bit_field("flags", 1, 2)
    frame_boundary = bit_field("flags", 1, 3)
    second_return = bit_field("flags", 1, 4)
    no_return = bit_field("flags", 1, 5)


class STDVPacket(ctypes.LittleEndianStructure):  # 24 + 10 * 144 = 1464 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("header_version", ctypes.c_uint8),
        ("header_size", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
        ("reference_timestamp", ctypes.c_int64),
        ("point_version", ctypes.c_uint8),
        ("point_size", ctypes.c_uint8),
        ("point_count", ctypes.c_uint16),
        ("sequence_id", ctypes.c_uint32),
        ("points", STDVPoint * 144),
    ]
    signature = str_property("signature_buffer", 4)


class STDVTeraPointData(ctypes.LittleEndianStructure):  # 4 bytes
    _pack_ = 1
    _fields_ = [
        ("buffer", ctypes.c_uint32),
    ]
    intensity = bit_field("buffer", 9, 8)
    distance = bit_field("buffer", 17, 25)
    power = bit_field("buffer", 5, 30)
    saturated = bit_field("buffer", 1, 31)


class STDVTeraPoint(ctypes.LittleEndianStructure):  # 136 bytes
    _pack_ = 1
    _fields_ = [
        ("timestamp_rc_arm_buffer", ctypes.c_uint32),
        ("x_z_buffer", ctypes.c_uint32),
        ("data", STDVTeraPointData * 32),
    ]
    timestamp_offset_usec = bit_field("timestamp_rc_arm_buffer", 16, 15)
    rc = bit_field("timestamp_rc_arm_buffer", 2, 30)
    arm = bit_field("timestamp_rc_arm_buffer", 1, 31)
    z = bit_field("x_z_buffer", 8, 7)
    x = bit_field("x_z_buffer", 24, 31)


class STDVTeraPacket(ctypes.LittleEndianStructure):  # 24 + 34 + 10 * 136 = 1418 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("header_version", ctypes.c_uint8),
        ("header_size", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
        ("reference_timestamp", ctypes.c_int64),
        ("point_version", ctypes.c_uint8),
        ("point_size", ctypes.c_uint8),
        ("point_count", ctypes.c_uint16),
        ("sequence_id", ctypes.c_uint32),
        ("motor_speed", ctypes.c_uint16),
        ("reserved", ctypes.c_uint8 * 2),
        ("firing_time_offsets", ctypes.c_uint8 * 32),
        ("points", STDVTeraPoint * 10),
    ]
    signature = str_property("signature_buffer", 4)


class STDVTeraA1Point(ctypes.LittleEndianStructure):  # 9 bytes
    _pack_ = 1
    _fields_ = [
        ("intensity_distance_power_buffer", ctypes.c_uint32),
        ("laser_id_flag_buffer", ctypes.c_uint8),
        ("x_z_buffer", ctypes.c_uint32),
    ]
    intensity = bit_field("intensity_distance_power_buffer", 10, 9)
    distance = bit_field("intensity_distance_power_buffer", 17, 26)
    power = bit_field("intensity_distance_power_buffer", 5, 31)
    laser_id = bit_field("laser_id_flag_buffer", 6, 5)
    saturated = bit_field("laser_id_flag_buffer", 1, 6)
    z = bit_field("x_z_buffer", 8, 7)
    x = bit_field("x_z_buffer", 24, 31)


class STDVTeraA1Packet(ctypes.LittleEndianStructure):  # 24 + 9 * 160 = 1464 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("header_version", ctypes.c_uint8),
        ("header_size", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
        ("reference_timestamp", ctypes.c_int64),
        ("point_version", ctypes.c_uint8),
        ("point_size", ctypes.c_uint8),
        ("point_count", ctypes.c_uint16),
        ("sequence_id", ctypes.c_uint32),
        ("points", STDVTeraA1Point * 160),
    ]
    signature = str_property("signature_buffer", 4)


class STDVTeraCESPoint(ctypes.LittleEndianStructure):  # 8 bytes
    _pack_ = 1
    _fields_ = [
        ("intensity_distance_power_buffer", ctypes.c_uint32),
        ("laser_id_flag_encoder_timestamp_buffer", ctypes.c_uint32),
    ]
    intensity = bit_field("intensity_distance_power_buffer", 10, 9)
    distance = bit_field("intensity_distance_power_buffer", 17, 26)
    power = bit_field("intensity_distance_power_buffer", 5, 31)
    laser_id = bit_field("laser_id_flag_encoder_timestamp_buffer", 6, 5)
    saturated = bit_field("laser_id_flag_encoder_timestamp_buffer", 1, 6)
    x = bit_field("laser_id_flag_encoder_timestamp_buffer", 20, 27)
    relative_timestamp = bit_field("laser_id_flag_encoder_timestamp_buffer", 4, 31)


class STDVTeraCESPacket(ctypes.LittleEndianStructure):  # 24 + 8 * 180 = 1464 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("header_version", ctypes.c_uint8),
        ("header_size", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
        ("reference_timestamp", ctypes.c_int64),
        ("point_version", ctypes.c_uint8),
        ("point_size", ctypes.c_uint8),
        ("point_count", ctypes.c_uint16),
        ("sequence_id", ctypes.c_uint32),
        ("points", STDVTeraCESPoint * 180),
    ]
    signature = str_property("signature_buffer", 4)

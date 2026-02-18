import ctypes

__all__ = ["C_Point", "C_ImagePoint", "C_EncoderPoint"]


class C_Point(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("timestamp", ctypes.c_double),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("reflectivity", ctypes.c_float),
        ("laser_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("power", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("temperature", ctypes.c_float),
    ]


class C_ImagePoint(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("timestamp", ctypes.c_double),
        ("x", ctypes.c_float),
        ("z", ctypes.c_float),
        ("distance", ctypes.c_float),
        ("reflectivity", ctypes.c_float),
        ("laser_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("power", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("temperature", ctypes.c_float),
    ]


class C_EncoderPoint(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("timestamp", ctypes.c_double),
        ("x", ctypes.c_float),
        ("z", ctypes.c_float),
        ("distance", ctypes.c_float),
        ("intensity", ctypes.c_float),
        ("laser_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("power", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("temperature", ctypes.c_float),
    ]

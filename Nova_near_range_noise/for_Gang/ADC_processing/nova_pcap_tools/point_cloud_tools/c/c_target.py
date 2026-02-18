import ctypes

__all__ = ["C_Target"]


class C_Target(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("origin", ctypes.c_double * 3),
        ("yaw", ctypes.c_double),
        ("pitch", ctypes.c_double),
        ("roll", ctypes.c_double),
        ("sensor_offset", ctypes.c_double * 3),
    ]

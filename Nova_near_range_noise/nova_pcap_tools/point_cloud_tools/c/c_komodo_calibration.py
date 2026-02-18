import ctypes

from .common import load_c_lib
from .c_calibration import C_SensorCalibration

__all__ = ["C_KomodoCalibration"]
__all__ += ["c_calibration_to_komodo_calibration"]

cal_c_lib = load_c_lib("cepton_cal")


class C_KomodoCalibration(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("data", ctypes.c_uint32 * 32704),
    ]


c_komodo_calibration_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_komodo_calibration_size").value
assert ctypes.sizeof(C_KomodoCalibration) == c_komodo_calibration_size

c_calibration_to_komodo_calibration = cal_c_lib.c_calibration_to_komodo_calibration
c_calibration_to_komodo_calibration.argtypes = [
    ctypes.POINTER(C_SensorCalibration),
    ctypes.POINTER(C_KomodoCalibration),
]

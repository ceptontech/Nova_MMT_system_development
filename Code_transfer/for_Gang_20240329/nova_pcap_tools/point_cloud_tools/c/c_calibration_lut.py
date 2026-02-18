import ctypes

from .c_points import C_EncoderPoint, C_Point
from .common import load_c_lib

__all__ = [
    "MAX_LASER_COUNT_LUT",
    "EX_LUT_SIZE_X",
    "EX_LUT_SIZE_Z",
    "EX_LUT_PAR_COUNT_PER_GRID",
    "EY_LUT_SIZE_X",
    "EY_LUT_SIZE_Z",
    "EY_LUT_PAR_COUNT_PER_GRID",
    "EZ_LUT_SIZE_X",
    "EZ_LUT_SIZE_Z",
    "EZ_LUT_PAR_COUNT_PER_GRID",
    "REF_ENCODER_COR_LUT_SIZE_X",
    "REF_ENCODER_COR_LUT_SIZE_Z",
    "REF_ENCODER_COR_LUT_PAR_COUNT_PER_GRID",
    "REF_SHORT_RANGE_COR_LUT_SIZE",
    "REF_SHORT_RANGE_COR_LUT_PAR_COUNT_PER_GRID",
]
__all__ += ["C_SensorCalibrationLUT", "C_LaserCalibrationLUT"]
__all__ += ["c_calibrate_lut"]

cal_c_lib = load_c_lib("cepton_cal")

MAX_LASER_COUNT_LUT = ctypes.c_size_t.in_dll(cal_c_lib, "c_max_laser_count_lut").value
EX_LUT_SIZE_X = ctypes.c_size_t.in_dll(cal_c_lib, "c_ex_lut_size_x").value
EX_LUT_SIZE_Z = ctypes.c_size_t.in_dll(cal_c_lib, "c_ex_lut_size_z").value
EX_LUT_PAR_COUNT_PER_GRID = ctypes.c_size_t.in_dll(cal_c_lib, "c_ex_lut_par_count_per_grid").value
EY_LUT_SIZE_X = ctypes.c_size_t.in_dll(cal_c_lib, "c_ey_lut_size_x").value
EY_LUT_SIZE_Z = ctypes.c_size_t.in_dll(cal_c_lib, "c_ey_lut_size_z").value
EY_LUT_PAR_COUNT_PER_GRID = ctypes.c_size_t.in_dll(cal_c_lib, "c_ey_lut_par_count_per_grid").value
EZ_LUT_SIZE_X = ctypes.c_size_t.in_dll(cal_c_lib, "c_ez_lut_size_x").value
EZ_LUT_SIZE_Z = ctypes.c_size_t.in_dll(cal_c_lib, "c_ez_lut_size_z").value
EZ_LUT_PAR_COUNT_PER_GRID = ctypes.c_size_t.in_dll(cal_c_lib, "c_ez_lut_par_count_per_grid").value
REF_ENCODER_COR_LUT_SIZE_X = ctypes.c_size_t.in_dll(cal_c_lib, "c_ref_encoder_cor_lut_size_x").value
REF_ENCODER_COR_LUT_SIZE_Z = ctypes.c_size_t.in_dll(cal_c_lib, "c_ref_encoder_cor_lut_size_z").value
REF_ENCODER_COR_LUT_PAR_COUNT_PER_GRID = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_ref_encoder_cor_lut_par_count_per_grid"
).value
REF_SHORT_RANGE_COR_LUT_SIZE = ctypes.c_size_t.in_dll(cal_c_lib, "c_ref_short_range_cor_lut_size").value
REF_SHORT_RANGE_COR_LUT_PAR_COUNT_PER_GRID = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_ref_short_range_cor_lut_par_count_per_grid"
).value

MAX_LENS_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_max_lens_count").value
MAX_POWER_LEVEL_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_max_power_level_count").value


class C_LaserCalibrationLUT(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        # geometry part
        ("ex_lut", ctypes.c_int16 * (EX_LUT_SIZE_X * EX_LUT_SIZE_Z * EX_LUT_PAR_COUNT_PER_GRID)),
        ("ey_lut", ctypes.c_int16 * (EY_LUT_SIZE_X * EY_LUT_SIZE_Z * EY_LUT_PAR_COUNT_PER_GRID)),
        ("ez_lut", ctypes.c_int16 * (EZ_LUT_SIZE_X * EZ_LUT_SIZE_Z * EZ_LUT_PAR_COUNT_PER_GRID)),
        ("distance_offsets", ctypes.c_int16 * MAX_POWER_LEVEL_COUNT),
        ("lens_id", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        # reflectivity part
        ("reflectivity_scale_base", ctypes.c_uint8 * 2),
        ("reflectivity_scales", ctypes.c_int16 * MAX_POWER_LEVEL_COUNT),
        (
            "reflectivity_encoder_cor_lut",
            ctypes.c_int16
            * (REF_ENCODER_COR_LUT_SIZE_X * REF_ENCODER_COR_LUT_SIZE_Z * REF_ENCODER_COR_LUT_PAR_COUNT_PER_GRID),
        ),
        (
            "reflectivity_short_range_cor_lut",
            ctypes.c_int16 * (REF_SHORT_RANGE_COR_LUT_SIZE * REF_SHORT_RANGE_COR_LUT_PAR_COUNT_PER_GRID),
        ),
    ]


class C_SensorCalibrationLUT(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("model", ctypes.c_uint8),
        ("version", ctypes.c_uint8),
        ("laser_count", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("reserved_0", ctypes.c_uint8 * 4),
        #
        ("focal_length", ctypes.c_int32),
        #
        ("optical_centers", ctypes.c_int32 * (MAX_LENS_COUNT * 3)),
        #
        ("raw_x_min", ctypes.c_int32),
        ("raw_x_max", ctypes.c_int32),
        ("raw_z_min", ctypes.c_int32),
        ("raw_z_max", ctypes.c_int32),
        #
        ("ex_lut_shift_x", ctypes.c_uint8),
        ("ex_lut_shift_z", ctypes.c_uint8),
        ("ey_lut_shift_x", ctypes.c_uint8),
        ("ey_lut_shift_z", ctypes.c_uint8),
        ("ez_lut_shift_x", ctypes.c_uint8),
        ("ez_lut_shift_z", ctypes.c_uint8),
        #
        ("reflectivity_encoder_cor_lut_shift_x", ctypes.c_uint8),
        ("reflectivity_encoder_cor_lut_shift_z", ctypes.c_uint8),
        #
        ("reflectivity_short_range_cor_lut_shift", ctypes.c_uint8),
        ("reserved_1", ctypes.c_uint8 * 3),
        #
        ("lasers", C_LaserCalibrationLUT * MAX_LASER_COUNT_LUT),
    ]


c_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_point_size").value
assert ctypes.sizeof(C_Point) == c_point_size

c_encoder_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_encoder_point_size").value
assert ctypes.sizeof(C_EncoderPoint) == c_encoder_point_size

c_laser_calibration_lut_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_laser_calibration_lut_size").value
assert ctypes.sizeof(C_LaserCalibrationLUT) == c_laser_calibration_lut_size

c_sensor_calibration_lut_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_sensor_calibration_lut_size").value
assert ctypes.sizeof(C_SensorCalibrationLUT) == c_sensor_calibration_lut_size

c_calibrate_lut = cal_c_lib.c_calibrate_lut
c_calibrate_lut.argtypes = [
    ctypes.POINTER(C_SensorCalibrationLUT),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

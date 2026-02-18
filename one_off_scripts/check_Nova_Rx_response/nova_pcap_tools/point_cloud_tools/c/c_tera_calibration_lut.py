import ctypes

from .c_points import C_EncoderPoint, C_Point
from .common import load_c_lib

__all__ = [
    "TERA_LASER_COUNT_LUT",
    "TERA_SCAN_LINE_COUNT_LUT",
    "TERA_OX_LUT_SIZE",
    "TERA_OY_LUT_SIZE",
    "TERA_OZ_LUT_SIZE",
    "TERA_EX_LUT_SIZE",
    "TERA_EY_LUT_SIZE",
    "TERA_EZ_LUT_SIZE",
    "TERA_REFLECTIVITY_ENCODER_COR_LUT_SIZE",
    "TERA_REFLECTIVITY_SHORT_RANGE_COR_LUT_SIZE",
]
__all__ += ["C_TeraCalibrationLUT"]
__all__ += ["C_TeraScanLineLUT", "C_TeraLaserLUT"]
__all__ += ["c_tera_calibrate_lut"]

cal_c_lib = load_c_lib("cepton_cal")

TERA_LASER_COUNT_LUT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_laser_count_lut").value
TERA_SCAN_LINE_COUNT_LUT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_scan_line_count_lut").value
TERA_OX_LUT_SIZE = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_ox_lut_size").value
TERA_OY_LUT_SIZE = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_oy_lut_size").value
TERA_OZ_LUT_SIZE = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_oz_lut_size").value
TERA_EX_LUT_SIZE = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_ex_lut_size").value
TERA_EY_LUT_SIZE = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_ey_lut_size").value
TERA_EZ_LUT_SIZE = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_ez_lut_size").value
TERA_REFLECTIVITY_ENCODER_COR_LUT_SIZE = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_tera_reflectivity_encoder_cor_lut_size"
).value
TERA_REFLECTIVITY_SHORT_RANGE_COR_LUT_SIZE = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_tera_reflectivity_short_range_cor_lut_size"
).value

TERA_POWER_LEVEL_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_power_level_count").value
TERA_DISTANCE_COR_PAR_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_distance_cor_par_count").value

TERA_SCAN_LINE_COUNT_PER_LASER_LUT = TERA_SCAN_LINE_COUNT_LUT // TERA_LASER_COUNT_LUT


class C_TeraScanLineLUT(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        # geometry part
        # ('ex_base', ctypes.c_int16),
        # ('ey_base', ctypes.c_int16),
        ("ez_base", ctypes.c_int16),
        ("ox_base", ctypes.c_int16),
        ("oy_base", ctypes.c_int16),
        ("oz_base", ctypes.c_int16),
        ("ex_lut", ctypes.c_int16 * TERA_EX_LUT_SIZE),
        ("ey_lut", ctypes.c_int16 * TERA_EY_LUT_SIZE),
        ("ez_lut", ctypes.c_int8 * TERA_EZ_LUT_SIZE),
        ("ox_lut", ctypes.c_int8 * TERA_OX_LUT_SIZE),
        # ('oy_lut', ctypes.c_int8 * TERA_OY_LUT_SIZE),
        ("oz_lut", ctypes.c_int8 * TERA_OZ_LUT_SIZE),
        ("reserved", ctypes.c_uint8),
        # reflectivity part
        ("reflectivity_scale_base", ctypes.c_uint8 * 2),
        ("reflectivity_scales", ctypes.c_int16 * TERA_POWER_LEVEL_COUNT),
    ]


class C_TeraLaserLUT(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("distance_offsets", ctypes.c_int16 * TERA_POWER_LEVEL_COUNT),
        ("distance_cor_lut", ctypes.c_int16 * TERA_DISTANCE_COR_PAR_COUNT),
        ("reflectivity_encoder_cor_lut", ctypes.c_int16 * TERA_REFLECTIVITY_ENCODER_COR_LUT_SIZE),
        ("reflectivity_short_range_cor_lut", ctypes.c_int16 * TERA_REFLECTIVITY_SHORT_RANGE_COR_LUT_SIZE),
        ("scan_lines", C_TeraScanLineLUT * TERA_SCAN_LINE_COUNT_PER_LASER_LUT),
    ]


class C_TeraCalibrationLUT(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("model", ctypes.c_uint8),
        ("version", ctypes.c_uint8),
        ("laser_count", ctypes.c_uint8),
        ("dithering_mirror_count", ctypes.c_uint8),
        ("polygon_mirror_count", ctypes.c_uint8),
        ("scan_line_count_per_laser", ctypes.c_uint8),
        ("laser_count_left_side", ctypes.c_uint8),
        ("low_gain_power_level_count", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("reserved_0", ctypes.c_uint8 * 3),
        #
        ("focal_length", ctypes.c_int32),
        #
        ("encoder_count_per_polygon_mirror", ctypes.c_int32),
        #
        ("active_region_left", ctypes.c_int32 * 2),
        ("active_region_right", ctypes.c_int32 * 2),
        #
        ("ex_lut_shift", ctypes.c_uint8),
        ("ey_lut_shift", ctypes.c_uint8),
        ("ez_lut_shift", ctypes.c_uint8),
        ("ox_lut_shift", ctypes.c_uint8),
        ("oy_lut_shift", ctypes.c_uint8),
        ("oz_lut_shift", ctypes.c_uint8),
        #
        ("reflectivity_encoder_cor_lut_shift", ctypes.c_uint8),
        ("reflectivity_short_range_cor_lut_shift", ctypes.c_uint8),
        #
        ("lasers", C_TeraLaserLUT * TERA_LASER_COUNT_LUT),
    ]


c_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_point_size").value
assert ctypes.sizeof(C_Point) == c_point_size

c_encoder_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_encoder_point_size").value
assert ctypes.sizeof(C_EncoderPoint) == c_encoder_point_size

c_tera_scan_line_lut_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_scan_line_lut_size").value
assert ctypes.sizeof(C_TeraScanLineLUT) == c_tera_scan_line_lut_size

c_tera_laser_lut_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_laser_lut_size").value
assert ctypes.sizeof(C_TeraLaserLUT) == c_tera_laser_lut_size

c_tera_calibration_lut_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_calibration_lut_size").value
assert ctypes.sizeof(C_TeraCalibrationLUT) == c_tera_calibration_lut_size

c_tera_calibrate_lut = cal_c_lib.c_tera_calibrate_lut
c_tera_calibrate_lut.argtypes = [
    ctypes.POINTER(C_TeraCalibrationLUT),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

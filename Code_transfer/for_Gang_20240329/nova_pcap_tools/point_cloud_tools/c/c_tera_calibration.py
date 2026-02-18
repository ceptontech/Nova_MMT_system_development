import ctypes
import os

from .c_points import C_EncoderPoint, C_Point
from .common import load_c_lib

__all__ = [
    "TERA_LASER_COUNT",
    "TERA_DITHERING_MIRROR_COUNT",
    "TERA_POLYGON_MIRROR_COUNT",
    "TERA_SCAN_LINE_COUNT",
    "TERA_POWER_LEVEL_COUNT",
    "TERA_DISTANCE_COR_PAR_COUNT",
    "TERA_REFLECTIVITY_ENCODER_COR_PAR_COUNT",
    "TERA_REFLECTIVITY_SHORT_RANGE_COR_PAR_COUNT",
    "TERA_REFLECTIVITY_THERMAL_COR_PAR_COUNT",
]
__all__ += ["C_TeraCalibration"]
__all__ += ["C_TeraDitheringMirror", "C_TeraPolygonMirror", "C_TeraScanLine", "C_TeraLaser"]
__all__ += ["c_tera_calibrate_geometry", "c_tera_calibrate_reflectivity", "c_tera_calibrate"]

cal_c_lib = load_c_lib("cepton_cal")

TERA_LASER_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_laser_count").value
TERA_DITHERING_MIRROR_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_dithering_mirror_count").value
TERA_POLYGON_MIRROR_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_polygon_mirror_count").value
TERA_SCAN_LINE_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_scan_line_count").value
TERA_POWER_LEVEL_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_power_level_count").value
TERA_DISTANCE_COR_PAR_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_distance_cor_par_count").value
TERA_REFLECTIVITY_ENCODER_COR_PAR_COUNT = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_tera_reflectivity_encoder_cor_par_count"
).value
TERA_REFLECTIVITY_SHORT_RANGE_COR_PAR_COUNT = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_tera_reflectivity_short_range_cor_par_count"
).value
TERA_REFLECTIVITY_THERMAL_COR_PAR_COUNT = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_tera_reflectivity_thermal_cor_par_count"
).value


class C_TeraDitheringMirror(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("mirror_id", ctypes.c_uint8),
        ("encoder_offset", ctypes.c_int16),
        ("reserved", ctypes.c_uint8),
        ("encoder_scale", ctypes.c_float),
        ("position", ctypes.c_float * 3),
        ("orientation", ctypes.c_float * 2),
    ]


class C_TeraPolygonMirror(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("mirror_id", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 3),
        ("position", ctypes.c_float * 3),
        ("orientation", ctypes.c_float * 2),
        ("phi_offsets", ctypes.c_float * TERA_DITHERING_MIRROR_COUNT),
    ]


class C_TeraScanLine(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("scan_line_id", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 3),
        ("reflectivity_scales", ctypes.c_float * TERA_POWER_LEVEL_COUNT),
    ]


class C_TeraLaser(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("laser_id", ctypes.c_uint8),
        ("dithering_mirror_id", ctypes.c_uint8),
        ("scan_line_count", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("position", ctypes.c_float * 3),
        ("orientation", ctypes.c_float * 3),
        ("distance_offsets", ctypes.c_int16 * TERA_POWER_LEVEL_COUNT),
        ("distance_cor_pars", ctypes.c_float * TERA_DISTANCE_COR_PAR_COUNT),
        ("reflectivity_encoder_cor_pars", ctypes.c_float * TERA_REFLECTIVITY_ENCODER_COR_PAR_COUNT),
        ("reflectivity_short_range_cor_pars", ctypes.c_float * TERA_REFLECTIVITY_SHORT_RANGE_COR_PAR_COUNT),
        (
            "reflectivity_thermal_cor_pars",
            ctypes.c_float * (TERA_POWER_LEVEL_COUNT * TERA_REFLECTIVITY_THERMAL_COR_PAR_COUNT),
        ),
        ("scan_lines", C_TeraScanLine * TERA_SCAN_LINE_COUNT),
    ]


class C_TeraCalibration(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("model", ctypes.c_uint8),
        ("version", ctypes.c_uint8),
        ("laser_count", ctypes.c_uint8),
        ("dithering_mirror_count", ctypes.c_uint8),
        ("polygon_mirror_count", ctypes.c_uint8),
        ("scan_line_count_per_frame", ctypes.c_uint8),
        ("scan_line_count_per_dithering_mirror", ctypes.c_uint8),
        ("rotation_direction", ctypes.c_uint8),
        ("dithering_mirror_mmt_type", ctypes.c_uint8),
        ("reflectivity_encoder_cor_switch", ctypes.c_uint8),
        ("reflectivity_short_range_cor_switch", ctypes.c_uint8),
        ("reflectivity_thermal_cor_switch", ctypes.c_uint8),
        ("low_gain_power_level_count", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 3),
        #
        ("focal_length", ctypes.c_float),
        ("distance_scale", ctypes.c_float),
        #
        ("encoder_count_per_polygon_mirror", ctypes.c_uint32),
        ("polygon_mirror_encoder_offset", ctypes.c_int32),
        ("polygon_mirror_encoder_scale", ctypes.c_float),
        #
        ("dithering_mirrors", C_TeraDitheringMirror * TERA_DITHERING_MIRROR_COUNT),
        ("polygon_mirrors", C_TeraPolygonMirror * TERA_POLYGON_MIRROR_COUNT),
        ("lasers", C_TeraLaser * TERA_LASER_COUNT),
    ]


c_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_point_size").value
assert ctypes.sizeof(C_Point) == c_point_size

c_encoder_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_encoder_point_size").value
assert ctypes.sizeof(C_EncoderPoint) == c_encoder_point_size

c_tera_dithering_mirror_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_dithering_mirror_size").value
assert ctypes.sizeof(C_TeraDitheringMirror) == c_tera_dithering_mirror_size

c_tera_polygon_mirror_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_polygon_mirror_size").value
assert ctypes.sizeof(C_TeraPolygonMirror) == c_tera_polygon_mirror_size

c_tera_scan_line_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_scan_line_size").value
assert ctypes.sizeof(C_TeraScanLine) == c_tera_scan_line_size

c_tera_laser_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_laser_size").value
assert ctypes.sizeof(C_TeraLaser) == c_tera_laser_size

c_tera_calibration_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_tera_calibration_size").value
assert ctypes.sizeof(C_TeraCalibration) == c_tera_calibration_size

c_tera_calibrate_geometry = cal_c_lib.c_tera_calibrate_geometry
c_tera_calibrate_geometry.argtypes = [
    ctypes.POINTER(C_TeraCalibration),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

c_tera_calibrate_reflectivity = cal_c_lib.c_tera_calibrate_reflectivity
c_tera_calibrate_reflectivity.argtypes = [
    ctypes.POINTER(C_TeraCalibration),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

c_tera_calibrate = cal_c_lib.c_tera_calibrate
c_tera_calibrate.argtypes = [
    ctypes.POINTER(C_TeraCalibration),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

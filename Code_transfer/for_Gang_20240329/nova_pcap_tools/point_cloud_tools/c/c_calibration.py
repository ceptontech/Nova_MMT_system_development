import ctypes

from .c_points import C_EncoderPoint, C_ImagePoint, C_Point
from .c_target import C_Target
from .common import load_c_lib

__all__ = [
    "MAX_LENS_COUNT",
    "MAX_LASER_COUNT",
    "MAX_POWER_LEVEL_COUNT",
    "MAX_LENS_DISTORTION_PAR_COUNT",
    "MAX_FINE_TUNING_PAR_COUNT",
    "MAX_PER_LASER_LENS_DISTORTION_PAR_COUNT",
    "MAX_REFLECTIVITY_SHORT_RANGE_COR_PAR_COUNT",
    "MAX_REFLECTIVITY_ENCODER_COR_PAR_COUNT",
    "MAX_REFLECTIVITY_THERMAL_COR_PAR_COUNT",
]
__all__ += ["C_LaserCalibration", "C_SensorCalibration"]
__all__ += ["c_raw_to_image", "c_image_to_object", "c_object_to_image"]
__all__ += ["c_calibrate_geometry", "c_calibrate_reflectivity", "c_calibrate"]
__all__ += ["c_correct_orientation", "c_project_to_target"]

cal_c_lib = load_c_lib("cepton_cal")

MAX_LENS_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_max_lens_count").value
MAX_LASER_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_max_laser_count").value
MAX_POWER_LEVEL_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_max_power_level_count").value
MAX_LENS_DISTORTION_PAR_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_max_lens_distortion_par_count").value
MAX_FINE_TUNING_PAR_COUNT = ctypes.c_size_t.in_dll(cal_c_lib, "c_max_fine_tuning_par_count").value
MAX_PER_LASER_LENS_DISTORTION_PAR_COUNT = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_max_per_laser_lens_distortion_par_count"
).value
MAX_REFLECTIVITY_SHORT_RANGE_COR_PAR_COUNT = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_max_reflectivity_short_range_cor_par_count"
).value
MAX_REFLECTIVITY_ENCODER_COR_PAR_COUNT = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_max_reflectivity_encoder_cor_par_count"
).value
MAX_REFLECTIVITY_THERMAL_COR_PAR_COUNT = ctypes.c_size_t.in_dll(
    cal_c_lib, "c_max_reflectivity_thermal_cor_par_count"
).value


class C_LaserCalibration(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("lens_id", ctypes.c_int),
        ("encoder_scale", ctypes.c_double),
        ("encoder_offset", ctypes.c_double * 2),
        ("image_offset", ctypes.c_double * 2),
        ("distance_offset", ctypes.c_double),
        ("distance_corrections", ctypes.c_double * MAX_POWER_LEVEL_COUNT),
        ("reflectivity_scales", ctypes.c_double * MAX_POWER_LEVEL_COUNT),
        ("reflectivity_short_range_cor_pars", ctypes.c_double * MAX_REFLECTIVITY_SHORT_RANGE_COR_PAR_COUNT),
        ("reflectivity_encoder_cor_pars", ctypes.c_double * MAX_REFLECTIVITY_ENCODER_COR_PAR_COUNT),
        (
            "reflectivity_thermal_cor_pars",
            ctypes.c_double * (MAX_POWER_LEVEL_COUNT * MAX_REFLECTIVITY_THERMAL_COR_PAR_COUNT),
        ),
        ("fine_tuning_pars", ctypes.c_double * MAX_FINE_TUNING_PAR_COUNT),
        ("lens_distortion_pars", ctypes.c_double * MAX_PER_LASER_LENS_DISTORTION_PAR_COUNT),
    ]


class C_SensorCalibration(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("model", ctypes.c_int),
        ("lens_count", ctypes.c_int),
        ("laser_count", ctypes.c_int),
        ("focal_length", ctypes.c_double),
        ("image_scale", ctypes.c_double * 2),
        ("image_shear", ctypes.c_double * 2),
        ("distance_scale", ctypes.c_double),
        ("optical_centers", ctypes.c_double * (MAX_LENS_COUNT * 3)),
        ("lens_distortion_model", ctypes.c_int),
        ("lens_distortion_order", ctypes.c_int * 2),
        ("lens_distortion_par_count", ctypes.c_int),
        ("lens_distortion_pars", ctypes.c_double * MAX_LENS_DISTORTION_PAR_COUNT),
        ("lens_distortion_fine_tuning_switch", ctypes.c_int),
        ("reflectivity_short_range_cor_switch", ctypes.c_int),
        ("reflectivity_encoder_cor_switch", ctypes.c_int),
        ("reflectivity_thermal_cor_switch", ctypes.c_int),
        ("laser_calibrations", C_LaserCalibration * MAX_LASER_COUNT),
    ]


c_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_point_size").value
assert ctypes.sizeof(C_Point) == c_point_size

c_image_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_image_point_size").value
assert ctypes.sizeof(C_ImagePoint) == c_image_point_size

c_encoder_point_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_encoder_point_size").value
assert ctypes.sizeof(C_EncoderPoint) == c_encoder_point_size

c_laser_calibration_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_laser_calibration_size").value
assert ctypes.sizeof(C_LaserCalibration) == c_laser_calibration_size

c_sensor_calibration_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_sensor_calibration_size").value
assert ctypes.sizeof(C_SensorCalibration) == c_sensor_calibration_size

c_calibration_target_size = ctypes.c_size_t.in_dll(cal_c_lib, "c_calibration_target_size").value
assert ctypes.sizeof(C_Target) == c_calibration_target_size

c_raw_to_image = cal_c_lib.c_raw_to_image
c_raw_to_image.argtypes = [
    ctypes.POINTER(C_SensorCalibration),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_ImagePoint),
]

c_image_to_object = cal_c_lib.c_image_to_object
c_image_to_object.argtypes = [
    ctypes.POINTER(C_SensorCalibration),
    ctypes.POINTER(C_ImagePoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

c_object_to_image = cal_c_lib.c_object_to_image
c_object_to_image.argtypes = [
    ctypes.POINTER(C_SensorCalibration),
    ctypes.POINTER(C_Point),
    ctypes.c_int,
    ctypes.POINTER(C_ImagePoint),
]

c_calibrate_geometry = cal_c_lib.c_calibrate_geometry
c_calibrate_geometry.argtypes = [
    ctypes.POINTER(C_SensorCalibration),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

c_calibrate_reflectivity = cal_c_lib.c_calibrate_reflectivity
c_calibrate_reflectivity.argtypes = [
    ctypes.POINTER(C_SensorCalibration),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

c_calibrate = cal_c_lib.c_calibrate
c_calibrate.argtypes = [
    ctypes.POINTER(C_SensorCalibration),
    ctypes.POINTER(C_EncoderPoint),
    ctypes.c_int,
    ctypes.POINTER(C_Point),
]

c_correct_orientation = cal_c_lib.c_correct_orientation
c_correct_orientation.argtypes = [
    ctypes.POINTER(C_Target),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
]

c_project_to_target = cal_c_lib.c_project_to_target
c_project_to_target.argtypes = [
    ctypes.POINTER(C_SensorCalibration),
    ctypes.POINTER(C_Target),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(C_Point),
    ctypes.c_int,
]

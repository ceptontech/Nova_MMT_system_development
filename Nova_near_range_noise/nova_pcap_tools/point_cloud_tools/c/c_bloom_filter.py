import ctypes

from .c_points import C_Point
from .common import load_c_lib

__all__ = ["c_apply_bloom_filter"]

filters_c_lib = load_c_lib("filters")

c_point_size = ctypes.c_size_t.in_dll(filters_c_lib, "c_point_size").value
assert ctypes.sizeof(C_Point) == c_point_size

c_apply_bloom_filter = filters_c_lib.c_apply_bloom_filter
c_apply_bloom_filter.argtypes = [ctypes.POINTER(C_Point), ctypes.c_int32]

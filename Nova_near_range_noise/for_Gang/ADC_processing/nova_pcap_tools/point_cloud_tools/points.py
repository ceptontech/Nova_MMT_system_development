import ctypes
import enum

import numpy as np

try:
    from numpy.typing import NDArray
except ImportError:
    from numpy.typing import ArrayLike as NDArray

from .c import *

__all__ = ["PointFlags"]
__all__ += ["EncoderPoints", "ImagePoints", "Points"]


@enum.unique
class PointFlags(enum.IntFlag):
    CEPTON_POINT_SATURATED = 1 << 0
    CEPTON_POINT_BLOOMING = 1 << 1
    CEPTON_POINT_FRAME_PARITY = 1 << 2
    CEPTON_POINT_FRAME_BOUNDARY = 1 << 3
    CEPTON_POINT_SECOND_RETURN = 1 << 4
    CEPTON_POINT_NO_RETURN = 1 << 5
    CEPTON_POINT_NOISE = 1 << 6
    CEPTON_POINT_BLOCKED = 1 << 7


class Points(np.recarray):
    __slots__ = ("timestamp", "x", "y", "z", "reflectivity", "laser_id", "flags", "power", "temperature")

    def __new__(subtype, count: int = 0, **kwargs) -> NDArray:
        obj = super().__new__(subtype, (count,), dtype=np.dtype(C_Point), **kwargs)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return

    def from_c(self, c_points: ctypes.Array, n_points: int):
        self[:] = convert_c_array_to_ndarray(c_points, n_points)

    def to_c(self) -> ctypes.Array:
        c_points_ptr = convert_ndarray_to_c_array(self, C_Point)
        return c_points_ptr


class ImagePoints(np.recarray):
    __slots__ = ("timestamp", "x", "z", "distance", "reflectivity", "laser_id", "flags", "power", "temperature")

    def __new__(subtype, count: int = 0, **kwargs) -> NDArray:
        obj = super().__new__(subtype, (count,), dtype=np.dtype(C_ImagePoint), **kwargs)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return

    def from_c(self, c_points: ctypes.Array, n_points: int):
        self[:] = convert_c_array_to_ndarray(c_points, n_points)

    def to_c(self) -> ctypes.Array:
        c_points_ptr = convert_ndarray_to_c_array(self, C_ImagePoint)
        return c_points_ptr


class EncoderPoints(np.recarray):
    __slots__ = ("timestamp", "x", "z", "distance", "intensity", "laser_id", "flags", "power", "temperature")

    def __new__(subtype, count: int = 0, **kwargs) -> NDArray:
        obj = super().__new__(subtype, (count,), dtype=np.dtype(C_EncoderPoint), **kwargs)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return

    def from_c(self, c_points: ctypes.Array, n_points: int):
        self[:] = convert_c_array_to_ndarray(c_points, n_points)

    def to_c(self) -> ctypes.Array:
        c_points_ptr = convert_ndarray_to_c_array(self, C_EncoderPoint)
        return c_points_ptr

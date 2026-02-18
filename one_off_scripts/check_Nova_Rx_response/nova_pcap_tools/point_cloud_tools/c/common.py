import ctypes
import sys
import os

import numpy as np

try:
    from numpy.typing import NDArray
except ImportError:
    from numpy.typing import ArrayLike as NDArray

__all__ = ["convert_c_array_to_ndarray", "convert_ndarray_to_c_array"]

_c_lib_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "lib")


def load_c_lib(name: str, *, multi_platform: bool = True, lib_dir: str = _c_lib_dir) -> ctypes.CDLL:
    platform = sys.platform
    if platform == "linux":
        lib_name = "lib{}.so".format(name)
    elif platform == "darwin":
        lib_name = "lib{}.dylib".format(name)
    elif platform == "win32":
        lib_name = "{}.dll".format(name)
    else:
        raise NotImplementedError("platform not supported")
    if multi_platform:
        lib_sub_dir = f"{platform}-x64"  # only support 64-bit architectures
        path = os.path.join(lib_dir, lib_sub_dir, lib_name)
    else:
        path = os.path.join(lib_dir, lib_name)
    if not os.path.exists(path):
        path = lib_name
    return ctypes.CDLL(path)


def convert_bytes_to_ndarray(a_bytes: NDArray, c_type: type) -> NDArray:
    a_type = np.dtype(c_type)
    a = np.frombuffer(a_bytes, a_type)
    assert len(a_bytes) == len(a) * ctypes.sizeof(c_type)
    return a


def convert_ndarray_to_bytes(a: NDArray) -> NDArray:
    return a.view(np.byte)


def convert_c_array_to_ndarray(c_a: ctypes.Array, n: int) -> NDArray:
    c_a_type = c_a._type_
    n_bytes = n * ctypes.sizeof(c_a_type)
    a_bytes = np.ctypeslib.as_array(ctypes.cast(c_a, ctypes.POINTER(ctypes.c_byte)), shape=(n_bytes,))
    return convert_bytes_to_ndarray(a_bytes, c_a_type)


def convert_ndarray_to_c_array(a: NDArray, c_type: type) -> ctypes.Array:
    a_bytes = convert_ndarray_to_bytes(a)
    assert len(a_bytes) == len(a) * ctypes.sizeof(c_type)
    c_a_bytes = np.ctypeslib.as_ctypes(a_bytes)
    c_a = ctypes.cast(c_a_bytes, ctypes.POINTER(c_type))
    return c_a

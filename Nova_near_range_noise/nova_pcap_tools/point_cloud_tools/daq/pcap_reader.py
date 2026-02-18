import ctypes
from typing import Union

import numpy as np

try:
    from numpy.typing import NDArray
except ImportError:
    from numpy.typing import ArrayLike as NDArray

from ..c.common import load_c_lib
from .sensor_info import C_CeptonSensor

__all__ = ["CeptonPcapReader"]

parsers_c_library = load_c_lib("parsers")


# Opaque class
class _CeptonPcapReader(ctypes.Structure):
    pass


SENSOR_INFO_SIZE = ctypes.c_size_t.in_dll(parsers_c_library, "sensor_info_size").value
assert ctypes.sizeof(C_CeptonSensor) == SENSOR_INFO_SIZE

PARSER_PASS = ctypes.c_int32.in_dll(parsers_c_library, "parser_pass").value
PARSER_FAIL = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail").value
PARSER_FAIL_EOF = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail_eof").value
PARSER_FAIL_NULL_POINTER = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail_null_pointer").value
PARSER_FAIL_BUFFER_TOO_SMALL = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail_buffer_too_small").value
PARSER_FAIL_RETURN_NOT_READY = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail_return_not_ready").value

cepton_pcap_reader_new = parsers_c_library.cepton_pcap_reader_new
cepton_pcap_reader_new.argtypes = [
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.POINTER(_CeptonPcapReader)),
    ctypes.POINTER(ctypes.c_char_p),
]
cepton_pcap_reader_new.restype = ctypes.c_int32

cepton_pcap_reader_free = parsers_c_library.cepton_pcap_reader_free
cepton_pcap_reader_free.argtypes = [ctypes.POINTER(_CeptonPcapReader)]

cepton_pcap_reader_buffer_size = parsers_c_library.cepton_pcap_reader_buffer_size
cepton_pcap_reader_buffer_size.argtypes = [
    ctypes.POINTER(_CeptonPcapReader),
    ctypes.POINTER(ctypes.c_uint64),
]
cepton_pcap_reader_buffer_size.restype = ctypes.c_int32

cepton_pcap_reader_point_type = parsers_c_library.cepton_pcap_reader_point_type
cepton_pcap_reader_point_type.argtypes = [
    ctypes.POINTER(_CeptonPcapReader),
    ctypes.POINTER(ctypes.c_uint8),
]
cepton_pcap_reader_point_type.restype = ctypes.c_int32

cepton_pcap_reader_timestamp = parsers_c_library.cepton_pcap_reader_timestamp
cepton_pcap_reader_timestamp.argtypes = [
    ctypes.POINTER(_CeptonPcapReader),
    ctypes.POINTER(ctypes.c_double),
]
cepton_pcap_reader_timestamp.restype = ctypes.c_int32

cepton_pcap_reader_sensor_info = parsers_c_library.cepton_pcap_reader_sensor_info
cepton_pcap_reader_sensor_info.argtypes = [
    ctypes.POINTER(_CeptonPcapReader),
    ctypes.POINTER(C_CeptonSensor),
]
cepton_pcap_reader_sensor_info.restype = ctypes.c_int32

cepton_pcap_reader_next_packet = parsers_c_library.cepton_pcap_reader_next_packet
cepton_pcap_reader_next_packet.argtypes = [
    ctypes.POINTER(_CeptonPcapReader),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_char_p),
]
cepton_pcap_reader_next_packet.restype = ctypes.c_int32

cepton_error_message_free = parsers_c_library.cepton_error_message_free
cepton_error_message_free.argtypes = [ctypes.c_char_p]


class ErrorMsg:
    def __init__(self):
        self._c_error_msg = ctypes.c_char_p()

    def __del__(self):
        cepton_error_message_free(self._c_error_msg)

    @property
    def ref(self):
        return ctypes.byref(self._c_error_msg)

    @property
    def value(self):
        return self._c_error_msg.value


class CeptonPcapReader:
    def __init__(self, pcap_file: str):
        self._c_reader = ctypes.POINTER(_CeptonPcapReader)()
        error_msg = ErrorMsg()
        rc = cepton_pcap_reader_new(
            pcap_file.encode(),
            ctypes.byref(self._c_reader),
            error_msg.ref,
        )
        self._error(rc, error_msg.value)

        buffer_size = ctypes.c_uint64(0)
        rc = cepton_pcap_reader_buffer_size(
            self._c_reader,
            ctypes.byref(buffer_size),
        )
        self._error(rc, None)
        self.buffer_size = buffer_size.value

        self.buffer = (ctypes.c_uint8 * self.buffer_size)()
        self.buffer_len = ctypes.c_uint64(self.buffer_size)

    def __del__(self):
        cepton_pcap_reader_free(self._c_reader)

    def _error(self, rc: int, error_msg: str):
        if rc != PARSER_PASS:
            if error_msg:
                raise RuntimeError(error_msg.decode())
            else:
                raise RuntimeError(f"error {rc}")

    def point_type(self) -> int:
        point_type = ctypes.c_uint8(0)
        rc = cepton_pcap_reader_point_type(
            self._c_reader,
            ctypes.byref(point_type),
        )
        if rc == PARSER_FAIL_RETURN_NOT_READY:
            return None
        else:
            self._error(rc, None)
        return point_type.value

    def timestamp(self) -> float:
        timestamp = ctypes.c_double(0)
        rc = cepton_pcap_reader_timestamp(
            self._c_reader,
            ctypes.byref(timestamp),
        )
        if rc == PARSER_FAIL_RETURN_NOT_READY:
            return None
        else:
            self._error(rc, None)
        return timestamp.value

    def sensor_info(self) -> Union[C_CeptonSensor, None]:
        sensor_info = C_CeptonSensor()
        rc = cepton_pcap_reader_sensor_info(
            self._c_reader,
            ctypes.byref(sensor_info),
        )
        if rc == PARSER_FAIL_RETURN_NOT_READY:
            return None
        else:
            self._error(rc, None)
        return sensor_info

    def next_packet(self) -> Union[NDArray, None]:
        count = ctypes.c_uint64(0)
        error_msg = ErrorMsg()
        rc = cepton_pcap_reader_next_packet(
            self._c_reader,
            self.buffer,
            self.buffer_len,
            ctypes.byref(count),
            error_msg.ref,
        )
        if rc == PARSER_FAIL_EOF:  # no more packets
            return None
        else:
            self._error(rc, error_msg.value)
        # convert received buffer to numpy array
        points_byte = np.ndarray((count.value,), dtype=np.uint8)
        points_byte[:] = np.ctypeslib.as_array(
            ctypes.cast(self.buffer, ctypes.POINTER(ctypes.c_uint8)),
            shape=(count.value,),
        )
        return points_byte

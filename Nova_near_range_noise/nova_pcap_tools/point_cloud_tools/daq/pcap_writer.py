import ctypes
from typing import Union

import numpy as np

from ..c.common import load_c_lib
from ..points import EncoderPoints, Points
from .sensor_info import C_CeptonSensor

__all__ = ["CeptonPcapWriter"]

parsers_c_library = load_c_lib("parsers")


# Opaque class
class _CeptonPcapWriter(ctypes.Structure):
    pass


SENSOR_INFO_SIZE = ctypes.c_size_t.in_dll(parsers_c_library, "sensor_info_size").value
assert ctypes.sizeof(C_CeptonSensor) == SENSOR_INFO_SIZE

PARSER_PASS = ctypes.c_int32.in_dll(parsers_c_library, "parser_pass").value
PARSER_FAIL = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail").value
PARSER_FAIL_EOF = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail_eof").value
PARSER_FAIL_NULL_POINTER = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail_null_pointer").value
PARSER_FAIL_BUFFER_TOO_SMALL = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail_buffer_too_small").value
PARSER_FAIL_RETURN_NOT_READY = ctypes.c_int32.in_dll(parsers_c_library, "parser_fail_return_not_ready").value

cepton_pcap_writer_new = parsers_c_library.cepton_pcap_writer_new
cepton_pcap_writer_new.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.POINTER(ctypes.POINTER(_CeptonPcapWriter)),
    ctypes.POINTER(ctypes.c_char_p),
]
cepton_pcap_writer_new.restype = ctypes.c_int32

cepton_pcap_writer_free = parsers_c_library.cepton_pcap_writer_free
cepton_pcap_writer_free.argtypes = [ctypes.POINTER(_CeptonPcapWriter)]

cepton_pcap_writer_set_sensor_info = parsers_c_library.cepton_pcap_writer_set_sensor_info
cepton_pcap_writer_set_sensor_info.argtypes = [
    ctypes.POINTER(_CeptonPcapWriter),
    ctypes.POINTER(C_CeptonSensor),
]
cepton_pcap_writer_set_sensor_info.restype = ctypes.c_int32

cepton_pcap_writer_write_packet = parsers_c_library.cepton_pcap_writer_write_packet
cepton_pcap_writer_write_packet.argtypes = [
    ctypes.POINTER(_CeptonPcapWriter),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_char_p),
]
cepton_pcap_writer_write_packet.restype = ctypes.c_int32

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


class CeptonPcapWriter:
    def __init__(self, pcap_file: str, point_type: int):
        self._c_writer = ctypes.POINTER(_CeptonPcapWriter)()
        c_point_type = ctypes.c_uint8(point_type)
        error_msg = ErrorMsg()
        rc = cepton_pcap_writer_new(
            pcap_file.encode(),
            c_point_type,
            ctypes.byref(self._c_writer),
            error_msg.ref,
        )
        self._error(rc, error_msg.value)

    def __del__(self):
        cepton_pcap_writer_free(self._c_writer)

    def _error(self, rc: int, error_msg: str):
        if rc != PARSER_PASS:
            if error_msg:
                raise RuntimeError(error_msg.decode())
            else:
                raise RuntimeError(f"error {rc}")

    def set_sensor_info(self, sensor_info: C_CeptonSensor):
        rc = cepton_pcap_writer_set_sensor_info(
            self._c_writer,
            ctypes.byref(sensor_info),
        )
        self._error(rc, None)

    def write_packet(self, points: Union[EncoderPoints, Points]):
        points_byte = points.view(np.uint8)
        c_points_len = ctypes.c_uint64(len(points_byte))
        c_points = np.ctypeslib.as_ctypes(points_byte)
        count = ctypes.c_uint64(0)
        error_msg = ErrorMsg()
        rc = cepton_pcap_writer_write_packet(
            self._c_writer,
            c_points,
            c_points_len,
            ctypes.byref(count),
            error_msg.ref,
        )
        self._error(rc, error_msg.value)
        return count.value

import ctypes

from ..c.common import load_c_lib

__all__ = ["CeptonSniffer"]

sniffer_c_library = load_c_lib("sniffer")


# Opaque class
class _CeptonSniffer(ctypes.Structure):
    pass


SNIFFER_PASS = ctypes.c_int32.in_dll(sniffer_c_library, "sniffer_pass").value
SNIFFER_FAIL = ctypes.c_int32.in_dll(sniffer_c_library, "sniffer_fail").value
SNIFFER_FAIL_NULL_POINTER = ctypes.c_int32.in_dll(sniffer_c_library, "sniffer_fail_null_pointer").value

cepton_sniffer_new = sniffer_c_library.cepton_sniffer_new
cepton_sniffer_new.argtypes = [
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.POINTER(_CeptonSniffer)),
    ctypes.POINTER(ctypes.c_char_p),
]
cepton_sniffer_new.restype = ctypes.c_int32

cepton_sniffer_free = sniffer_c_library.cepton_sniffer_free
cepton_sniffer_free.argtypes = [ctypes.POINTER(_CeptonSniffer)]

cepton_sniffer_start_capture = sniffer_c_library.cepton_sniffer_start_capture
cepton_sniffer_start_capture.argtypes = [
    ctypes.POINTER(_CeptonSniffer),
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char_p),
]
cepton_sniffer_start_capture.restype = ctypes.c_int32

cepton_sniffer_stop_capture = sniffer_c_library.cepton_sniffer_stop_capture
cepton_sniffer_stop_capture.argtypes = [
    ctypes.POINTER(_CeptonSniffer),
    ctypes.POINTER(ctypes.c_char_p),
]
cepton_sniffer_stop_capture.restype = ctypes.c_int32

cepton_error_message_free = sniffer_c_library.cepton_error_message_free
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


class CeptonSniffer:
    def __init__(self, address: str):
        self._c_sniffer = ctypes.POINTER(_CeptonSniffer)()
        error_msg = ErrorMsg()
        rc = cepton_sniffer_new(
            address.encode(),
            ctypes.byref(self._c_sniffer),
            error_msg.ref,
        )
        self._error(rc, error_msg.value)

    def __del__(self):
        cepton_sniffer_free(self._c_sniffer)

    def _error(self, rc: int, error_msg: str):
        if rc != SNIFFER_PASS:
            if error_msg:
                raise RuntimeError(error_msg.decode())
            else:
                raise RuntimeError(f"error {rc}")

    def start_capture(self, pcap_file: str):
        error_msg = ErrorMsg()
        rc = cepton_sniffer_start_capture(
            self._c_sniffer,
            pcap_file.encode(),
            error_msg.ref,
        )
        self._error(rc, error_msg.value)

    def stop_capture(self):
        error_msg = ErrorMsg()
        rc = cepton_sniffer_stop_capture(
            self._c_sniffer,
            error_msg.ref,
        )
        self._error(rc, error_msg.value)

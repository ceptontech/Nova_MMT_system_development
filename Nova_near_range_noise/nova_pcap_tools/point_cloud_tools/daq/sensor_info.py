import ctypes


class C_CeptonSensor(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("info_size", ctypes.c_uint32),
        ("serial_number", ctypes.c_uint32),
        ("handle", ctypes.c_uint64),
        ("model_name", ctypes.c_uint8 * 28),
        ("model", ctypes.c_uint16),
        ("model_reserved", ctypes.c_uint16),
        ("part_number", ctypes.c_uint32),
        ("firmware_version", ctypes.c_uint32),
        ("power_up_timestamp", ctypes.c_uint64),
        ("time_sync_offset", ctypes.c_uint64),
        ("time_sync_drift", ctypes.c_uint64),
        ("return_count", ctypes.c_uint8),
        ("channel_count", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 2),
        ("status_flags", ctypes.c_uint32),
        ("temperature", ctypes.c_uint16),
        ("payload", ctypes.c_uint8 * 1476),
    ]

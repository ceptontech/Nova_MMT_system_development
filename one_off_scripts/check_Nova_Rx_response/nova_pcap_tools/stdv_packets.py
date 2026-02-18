import ctypes
import dpkt
import os

STDV_SIGNATURE = b"STDV"

# # Nightly build 1/15
# N_POINTS_PER_PACKET = 144
# N_UNKNOWN = 0

# v2.1.0.6
N_POINTS_PER_PACKET = 140
N_UNKNOWN = 12

# FUNCTION DEFS

def isSTDV_Packet(raw_bytes):
    return raw_bytes[:4] == STDV_SIGNATURE

def bit_field(buffer: str, length: int, start: int):
    mask = (1 << length) - 1
    offset = start - length + 1

    @property
    def prop(self) -> int:
        return (getattr(self, buffer) >> offset) & mask

    @prop.setter
    def prop(self, value: int):
        buffer_value = getattr(self, buffer)
        buffer_mask = mask << offset
        buffer_value = (buffer_value & (~buffer_mask)) | ((value << offset) & buffer_mask)
        setattr(self, buffer, buffer_value)

    return prop

def str_property(buffer: str, buffer_size: int, encoding: str = "ascii"):
    @property
    def prop(self) -> str:
        return bytes(getattr(self, buffer)).decode()

    @prop.setter
    def prop(self, value: str):
        setattr(
            self,
            buffer,
            (ctypes.c_byte * buffer_size).from_buffer_copy(value.encode(encoding=encoding)),
        )

    return prop

# POINT DEFS

class STDVPoint(ctypes.LittleEndianStructure):  # 10 bytes
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_int16),
        ("y", ctypes.c_uint16),
        ("z", ctypes.c_int16),
        ("reflectivity", ctypes.c_uint8),
        ("relative_timestamp", ctypes.c_uint8),
        ("channel_id", ctypes.c_uint8),
        ("flags", ctypes.c_byte),
    ]
    saturated = bit_field("flags", 1, 0)
    low_snr = bit_field("flags", 1, 1)
    frame_parity = bit_field("flags", 1, 2)
    frame_boundary = bit_field("flags", 1, 3)
    second_return = bit_field("flags", 1, 4)
    no_return = bit_field("flags", 1, 5)
    noise_point = bit_field("flags", 1, 6)
    blockage = bit_field("flags", 1, 7)

# PACKET DEFS

class STDVPacket(ctypes.LittleEndianStructure):  # 24 + 10 * 144 = 1464 bytes
    _pack_ = 1
    _fields_ = [
        ("signature_buffer", ctypes.c_byte * 4),
        ("header_version", ctypes.c_uint8),
        ("header_size", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
        ("reference_timestamp", ctypes.c_int64),
        ("point_version", ctypes.c_uint8),
        ("point_size", ctypes.c_uint8),
        ("point_count", ctypes.c_uint16),
        ("sequence_id", ctypes.c_uint32),
        ("unknown", ctypes.c_uint8 * N_UNKNOWN),
        ("points", STDVPoint * N_POINTS_PER_PACKET),
    ]
    signature = str_property("signature_buffer", 4)

# ITERATOR DEF

def new_STDV_iter(filename):
    assert os.path.isfile(filename)

    with open(filename, "rb") as fd:
        reader = dpkt.pcap.Reader(fd)

        for _, rawdata in reader:
            eth_frame = dpkt.ethernet.Ethernet(rawdata)

            if eth_frame.type == dpkt.ethernet.ETH_TYPE_IP:
                ip_frame = eth_frame.data

                if ip_frame.p == dpkt.ip.IP_PROTO_UDP and (
                    not ip_frame.mf and ip_frame.offset == 0
                ):  # not a fragment:

                    dgram = ip_frame.udp

                    if isSTDV_Packet(dgram.data):
                        yield STDVPacket.from_buffer_copy(dgram.data)


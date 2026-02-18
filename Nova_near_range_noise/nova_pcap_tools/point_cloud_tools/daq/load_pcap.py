import ctypes
from typing import Union

import numpy as np

from ..c import C_EncoderPoint, C_Point
from ..points import EncoderPoints, Points
from ..sensor_info import SensorInfo
from ..model import SensorModel
from .pcap_reader import CeptonPcapReader
from .srax import SRAXPacket
from .sta0 import STA0Packet
from .stdp import STDPPacket
from .stdv import STDVPacket, STDVTeraA1Packet, STDVTeraPacket

__all__ = ["load_pcap"]

SRAX_SIZE = ctypes.sizeof(SRAXPacket)
STA0_SIZE = ctypes.sizeof(STA0Packet)
STDP_SIZE = ctypes.sizeof(STDPPacket)
STDV_SIZE = ctypes.sizeof(STDVPacket)
STDV_TERA_SIZE = ctypes.sizeof(STDVTeraPacket)
STDV_TERA_A1_SIZE = ctypes.sizeof(STDVTeraA1Packet)


def load_pcap(
    pcap_file: str, *, packet_count: int = -1, time: float = -1, get_info: bool = False
) -> Union[EncoderPoints, Points]:
    packets = []
    reader = CeptonPcapReader(pcap_file)
    begin = None
    while True:
        packet = reader.next_packet()
        if packet is None:
            break
        packets.append(packet)
        if len(packets) % 5000 == 0:
            print(len(packets))
        if packet_count > 0 and len(packets) >= packet_count:
            break
        if time > 0:
            current = reader.timestamp()
            if begin is None:
                begin = current
            if current - begin > time:
                break
    print(f"{len(packets)} packets loaded from {pcap_file}")

    c_sensor_info = reader.sensor_info()
    if c_sensor_info is not None:
        sensor_info = SensorInfo.from_c(c_sensor_info)
    else:
        sensor_info = None

    points_byte = np.concatenate(packets)
    point_type = reader.point_type()
    if point_type == 0:
        point_type = np.dtype(C_EncoderPoint)
        points = np.frombuffer(points_byte, point_type)
        assert len(points_byte) == len(points) * ctypes.sizeof(C_EncoderPoint)
        points = points.view(EncoderPoints)
        if sensor_info.model == int(SensorModel.NOVA_B2):
            points.x /= 2
            points.z /= 2
        if get_info:
            return points, sensor_info
        else:
            return points
    else:
        point_type = np.dtype(C_Point)
        points = np.frombuffer(points_byte, point_type)
        assert len(points_byte) == len(points) * ctypes.sizeof(C_Point)
        if get_info:
            return points.view(Points), sensor_info
        else:
            return points.view(Points)

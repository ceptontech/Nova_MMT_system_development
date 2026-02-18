from typing import Union

import numpy as np

from ..points import EncoderPoints, Points
from ..sensor_info import SensorInfo
from .pcap_writer import CeptonPcapWriter

__all__ = ["dump_pcap"]


def dump_pcap(
    pcap_file: str, points: Union[EncoderPoints, Points], *, interval: float = -1, sensor_info: SensorInfo = None
):
    if isinstance(points, EncoderPoints):
        writer = CeptonPcapWriter(pcap_file, 0)
    else:
        writer = CeptonPcapWriter(pcap_file, 1)
    if interval > 0:
        timestamp = points.timestamp[0]
        points.timestamp[:] = timestamp + np.arange(0, len(points)) * interval * 1e-6
    if sensor_info is not None:
        writer.set_sensor_info(sensor_info.to_c())
    count = writer.write_packet(points)
    print(f"{count} packets written to {pcap_file}")

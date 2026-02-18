import numpy as np
from typing import Union

from .. import model
from ..points import EncoderPoints, Points
from ..model import SensorModel

__all__ = ["load_npz"]


def load_npz(npz_file: str, *, marker: str = "points") -> Union[EncoderPoints, Points]:
    npz_data = np.load(npz_file)
    if not marker in npz_data.keys():
        raise RuntimeError(f"data in {npz_file} does not have proper format")
    data = npz_data[marker]
    if data.ndim != 2:
        raise RuntimeError(f"data in {npz_file} does not have proper format")
    shape = data.shape
    points = None
    if shape[1] == 7:
        points = Points(shape[0])
        points.timestamp = data[:, 0].astype(np.float64)
        points.x = data[:, 1].astype(np.float32)
        points.y = data[:, 2].astype(np.float32)
        points.z = data[:, 3].astype(np.float32)
        points.reflectivity = data[:, 4].astype(np.float32)
        points.laser_id = data[:, 5].astype(np.uint8)
        points.flags = data[:, 6].astype(np.uint8)
        points.power = 0
        points.temperature = 0
    elif shape[1] == 8:
        points = EncoderPoints(shape[0])
        points.timestamp = data[:, 0].astype(np.float64)
        points.x = data[:, 1].astype(np.float32)
        points.z = data[:, 2].astype(np.float32)
        points.distance = data[:, 3].astype(np.float32)
        points.intensity = data[:, 4].astype(np.float32)
        points.laser_id = data[:, 5].astype(np.uint8)
        points.flags = data[:, 7].astype(np.uint8)
        points.power = data[:, 6].astype(np.uint8)
        points.temperature = 0
    else:
        raise RuntimeError("data in {npz_file} does not have proper format")
    if "model" in npz_data.keys() and f"{marker}_temperatures" in npz_data.keys():
        sensor_model = SensorModel(int(npz_data["model"]))
        if model.is_apex(sensor_model):
            temperatures = npz_data[f"{marker}_temperatures"]
            blade_id = np.clip(points.laser_id // 4, 0, temperatures.shape[0] - 1)
            points.temperature = temperatures[blade_id].astype(np.float32)
        elif model.is_tera(sensor_model):
            temperatures = npz_data[f"{marker}_temperatures"]
            temperature = np.average(temperatures)
            points.temperature = np.full_like(points.timestamp, temperature, dtype=np.float32)
    return points

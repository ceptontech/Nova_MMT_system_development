import numpy as np
from typing import Union

from ..points import EncoderPoints, Points

__all__ = ["dump_npz"]


def dump_npz(npz_file: str, points: Union[EncoderPoints, Points], *, marker: str = "points"):
    if isinstance(points, EncoderPoints):
        data = np.zeros((len(points), 8), dtype=np.float64)
        data[:, 0] = points.timestamp.astype(np.float64)
        data[:, 1] = points.x.astype(np.float64)
        data[:, 2] = points.z.astype(np.float64)
        data[:, 3] = points.distance.astype(np.float64)
        data[:, 4] = points.intensity.astype(np.float64)
        data[:, 5] = points.laser_id.astype(np.float64)
        data[:, 6] = points.power.astype(np.float64)
        data[:, 7] = points.flags.astype(np.float64)
    elif isinstance(points, Points):
        data = np.zeros((len(points), 7), dtype=np.float64)
        data[:, 0] = points.timestamp.astype(np.float64)
        data[:, 1] = points.x.astype(np.float64)
        data[:, 2] = points.y.astype(np.float64)
        data[:, 3] = points.z.astype(np.float64)
        data[:, 4] = points.reflectivity.astype(np.float64)
        data[:, 5] = points.laser_id.astype(np.float64)
        data[:, 6] = points.flags.astype(np.float64)
    else:
        raise RuntimeError("points should be EncoderPoints or Points")
    data_with_marker = {marker: data}
    np.savez_compressed(npz_file, **data_with_marker)

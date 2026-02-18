import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
import os
from dataclasses import dataclass
from typing import Optional

# CLASS DEFS

@dataclass
class AnalysisConstants:
    ADC_ZERO_DISTANCE: float = 90 # TDC counts
    ADC_FULL_TICK_DISTANCE: float = 0.075 # [m]
    INTERPOLATED_DISTANCE_PER_COUNT: float = 0.0025 # [m]

CONSTANTS = AnalysisConstants()

@dataclass
class AnalysisConfig:
    # Test and analysis setup
    N_frames: int = 100 # Max number of frames to analyze
    target_distance: Optional[float] = 40. # [m]
    target_distance_tolerance: float = 1 # [m]
    roi_size: tuple[float] = (200, 200) # (x width, z height) [enc counts]
    roi_max_center_offset: tuple[float] = (800, 800)

    # Clustering for target detection
    cluster_eps: float = 100 # Point clustering distance
    cluster_min_pts: int = 20 # Minimum number of points to qualifty a cluster
    show_clusters: bool = False

    # Plot generation and saving
    make_plots: bool = True
    display_plots: bool = True
    save_folder: Optional[str] = None
    show_heatmap: bool = True

@dataclass
class ChannelResult:
    channel: Optional[int] = None
    roi_data: Optional[pd.DataFrame] = None
    PL31_fraction: Optional[float] = None
    PD: Optional[float] = None
    N_PL31: Optional[float] = None
    N_valid: Optional[float] = None
    N_invalid: Optional[float] = None

# FUNCTIONS

def convert_ADC_distance(adc_distance_counts):
    return adc_distance_counts * CONSTANTS.INTERPOLATED_DISTANCE_PER_COUNT - CONSTANTS.ADC_ZERO_DISTANCE * CONSTANTS.ADC_FULL_TICK_DISTANCE


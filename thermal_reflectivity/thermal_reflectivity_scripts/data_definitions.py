import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
import os
from dataclasses import dataclass
from typing import Optional
from enum import Enum, auto

# CLASS DEFS

@dataclass
class AnalysisConstants:
    ADC_ZERO_DISTANCE: float = 90 # TDC counts
    ADC_FULL_TICK_DISTANCE: float = 0.075 # [m]
    INTERPOLATED_DISTANCE_PER_COUNT: float = 0.0025 # [m]

CONSTANTS = AnalysisConstants()

@dataclass
class AnalysisConfig:
    # Channel 
    Rx_ch: int = 14 # Rx Channel number

    # Test and analysis setup
    N_frames: int = 100 # Max number of frames to analyze
    target_distance: Optional[float] = None # [m]
    target_distance_tolerance: float = 2.0 # [m]
    roi_size: tuple[float] = (350, 350) # (x width, z height) [enc counts]
    roi_center: tuple[float] = (0, 0) # (x0, z0) [enc counts]

    # Analysis parameters
    use_linear_fit: bool = False # Flag to interpolate pivot point from linear trend
    pivot_temperature: float = 45.0 # [degC]
    max_saturated_rate: float = 0.1 # Remove points flagged as saturated
    max_invalid_rate: float = 0.05 # Filter out points below a minimum intensity

    # Plot generation and saving
    verbose: bool = True
    make_plots: bool = True
    display_plots: bool = True
    save_folder: Optional[str] = None
    save_name: Optional[str] = None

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


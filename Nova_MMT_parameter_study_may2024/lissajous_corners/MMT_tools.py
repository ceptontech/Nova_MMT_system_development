import numpy as np
from dataclasses import dataclass, field

import sensor_elements as sensor
import perturbation_tools as prt

# CLASS DEFS

# Config for defining MMT parameters
@dataclass
class MMTconfig:
    # Frequencies
    fx: float = 135. # [Hz]
    fz: float = 140. # [Hz]
    # Initial phases
    phi0: float = 0. # [rads]
    phix: float = 0. # [rads]
    phiz: float = 0. # [rads]
    # MMT amplitudes
    ax: float = 1.0 # [mm]
    az: float = 1.0 # [mm]
    # Frequency noise levels
    sigma_fx: float = 0.0 # [Hz]
    sigma_fz: float = 0.0 # [Hz]
    # Position noise levels
    sigma_x: float = 0.0 # [mm]
    sigma_z: float = 0.0 # [mm]

# Class for tracking MMT scan direction state
@dataclass
class MMTstate:
    # Time of sim state
    t: float = 0.0 # [sec]
    # Total phase accumulated in each direction
    Phi_x: float = 0.0 # [rad]
    Phi_z: float = 0.0 # [rad]
    # Position error for this point
    error_x: float = 0.0 # [mm]
    error_z: float = 0.0 # [mm]

# FUNCTION DEFS
    
def generate_mmt_state(mmt_config: MMTconfig, ti: float = 0.0) -> MMTstate:
    initial_state = MMTstate(
        t = ti,
        Phi_x = mmt_config.phix + mmt_config.phi0,
        Phi_z = mmt_config.phiz + mmt_config.phi0
    )
    return initial_state
    
# Function to generate frequency noise
def frequency_noise(mmt_config: MMTconfig, mmt_state: MMTstate, t_step):
    return 0.0, 0.0

# Function to generate position noise
def position_noise(mmt_config: MMTconfig, mmt_state: MMTstate, t_step) -> None:
    mmt_state.error_x = 0.0
    mmt_state.error_z = 0.0
    
# Function to update the MMT state
def update_MMT_state(mmt_config: MMTconfig, mmt_state: MMTstate, t_step) -> None:

    # Compute frequency noise
    dfx, dfz = frequency_noise(mmt_config, mmt_state, t_step)

    # Compute positional noise
    position_noise(mmt_config, mmt_state, t_step) # Loads straight into the state object

    # Compute the changes in accumulated phase for each coordinate
    dPhi_x = 2 * np.pi * (mmt_config.fx + dfx) * t_step
    dPhi_z = 2 * np.pi * (mmt_config.fz + dfz) * t_step

    # Update state parameters
    mmt_state.Phi_x += dPhi_x
    mmt_state.Phi_z += dPhi_z
    mmt_state.t += t_step

    pass

# Shift channels based on MMT state
def get_MMT_shifted_channels(channels, mmt_config: MMTconfig, mmt_state: MMTstate):

    # Compute the MMT shifts for each coordinate
    dx = mmt_config.ax * np.sin(mmt_state.Phi_x) + mmt_state.error_x
    dz = mmt_config.az * np.sin(mmt_state.Phi_z) + mmt_state.error_z

    return prt.MMT_shift(channels, dx, dz)



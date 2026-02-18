import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing import Union

import matplotlib.pyplot as plt
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# PARAMETERS

# Linear fit for MTF -> PSF width (1/e²); Units = micrometers
# This comes from Joshua's Zemax analysis
# I'm assuming this is a simple linear fit, but can be made more complicated
# Form of model: PSF = A * MTF + B 
A = -30 # [um]
B = 50  # [um]

# Effective focal length
EFL = 7.49 # [mm]

# Initial MTF corresponding to current beam spot with MaxEmil lens
MTF_1 = 0.6

# Initial beam spot sizes associated with MaxEmil lens from 
w_s0x = 0.258 # [deg]
w_s0z = 0.144 # [deg]

# FUNCTION DEFS

poly_coefs = np.array((A, B)) # Put into numpy array for polyval function


# Apply Joshua's model for MTF to PSF
def MTF_to_PSF(mtf: Union[float,ArrayLike]) -> Union[float,ArrayLike]:
    # Apply polynomial (probably linear) model to convert MTF to PSF width (1/e²)
    return np.polyval(poly_coefs, mtf) # Apply linear fit


# Convert PSF width to angular blur
def PSF_to_angular(psf: Union[float,ArrayLike]) -> Union[float,ArrayLike]:
    return np.rad2deg(np.arctan(psf / (EFL * 1000))) # Convert to angular size in degrees


# Chained functions to go from MTF to angular blur
def MTF_to_angular(mtf: Union[float,ArrayLike]) -> Union[float,ArrayLike]:
    return PSF_to_angular(MTF_to_PSF(mtf)) # Returns angular size in degrees


# Compute w_1 as reference for model
w_1 = MTF_to_angular(MTF_1)


# Predict new beam spot size from new blur size
def angular_to_beam_spot(w_ang: Union[float,ArrayLike], w_s0: float) -> Union[float,ArrayLike]:
    return w_s0 * np.sqrt(1 + (w_ang**2 - w_1**2) / w_s0**2) # Units = [deg]


# Predict Nova beam spot sizes 
def Nova_beam_size_from_MTF(mtf: Union[float,ArrayLike]) -> tuple[Union[float,ArrayLike],Union[float,ArrayLike]]:
    # X size
    wx = angular_to_beam_spot(MTF_to_angular(mtf), w_s0x)
    # Z size
    wz = angular_to_beam_spot(MTF_to_angular(mtf), w_s0z)
    return wx, wz


# Script for testing, only runs if you run this file as a script
if __name__ == '__main__':
    # Range of MTF values
    mtf_test_values = np.linspace(0.1,0.9,50)
    
    # Compute beam spot sizes
    w_x, w_z = Nova_beam_size_from_MTF(mtf_test_values)

    # Plot results
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(mtf_test_values, w_x, '-o', c='C0', linewidth=1.0, markersize=3, zorder=5, label='X width')
    ax.plot(mtf_test_values, w_z, '-o', c='C3', linewidth=1.0, markersize=3, zorder=5, label='Z width')

    GRID_COLOR = '#DDDDDD'
    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

    ax.set_xlabel('Lens MTF')
    ax.set_ylabel('Spot size (1/e²) [deg]')
    ax.set_title('Beam spot size MTF dependence')

    plt.show()
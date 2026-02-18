import numpy as np
import pandas as pd
import os

import matplotlib.patches as patches

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Distance from surface to parallel
D = 2 # [m]

# Range of phi angles to consider
phi_range = 90 / 6 * 1.5 # [deg]
phi0 = 45 - phi_range / 2 # [deg]
sensor_tilt = 5 # [deg]

# Uncertainty in range
d_L = 10 # [cm]

# PROCESSES

# Construct phi arrays
phi_deg = np.arange(phi0 - phi_range / 2 - sensor_tilt, phi0 + phi_range / 2 - sensor_tilt, 0.01)
phi_rad = np.deg2rad(phi_deg)

# Construct L array
L = D / np.sin(phi_rad)

# Convert L uncertainty to meters
sigma_L = d_L / 100

# Compute phi uncertainty as a function of phi
sigma_phi_rad = np.tan(phi_rad) * np.sin(phi_rad) * sigma_L / D
sigma_phi_deg = np.rad2deg(sigma_phi_rad)

# Display results

# L vs phi
fig = plt.figure(figsize=(5,3), dpi=300)
ax = fig.add_subplot(111)

ax.plot(phi_deg + sensor_tilt, L)

ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
ax.minorticks_on()
ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

ax.set_xlabel('theta [deg]')
ax.set_ylabel('Distance [m]')

plt.show()

# sigma_phi vs phi
fig = plt.figure(figsize=(5,3), dpi=300)
ax = fig.add_subplot(111)

ax.plot(phi_deg + sensor_tilt, sigma_phi_deg)

ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
ax.minorticks_on()
ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

ax.set_xlabel('θ [deg]')
ax.set_ylabel('θ uncertainty [deg]')
ax.set_title(f'Angle uncertainty ({d_L} cm distance uncertainty)', fontsize=16)

plt.show()



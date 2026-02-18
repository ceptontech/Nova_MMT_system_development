import numpy as np
import os

import sensor_elements as sensor

import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# TEST INPUTS

# PARAMETERS

# Lens parameters
LENS_PITCH = 20.0
LENS_EFL = 7.49747
ENTRANCE_PUPIL_Y = 20
EXIT_PUPIL_Y = -20
LENS_DISTORTION_COEFS = np.array(( # Use 5th order polynomial fit
    3.00447323e-08, -1.78940389e-06,  1.34579985e-04, -6.94558176e-04, 1.00285143e+00, 0
))
LENS_TELECENTRIC = True

# OM PARAMETERS
N_BLADES_PER_EYE = 3
N_CHANNELS_PER_BLADE = 8
HORIZONTAL_LASER_PITCH = 2.10
VERTICAL_LASER_PITCH = 2.03
# VERTICAL_OM_OFFSET = 0
APD_RADIUS = 0.250

# Top eye laser layout
TOP_EYE_LASER_CONFIG_FILE = r'.\channel_configs\NovaB2_top_eye_channels.csv'
TOP_EYE_LASER_LAYOUT = np.genfromtxt(TOP_EYE_LASER_CONFIG_FILE, delimiter=',').astype(int)

# Bottom eye laser layout
BOTTOM_EYE_LASER_CONFIG_FILE = r'.\channel_configs\NovaB2_bottom_eye_channels.csv'
BOTTOM_EYE_LASER_LAYOUT = np.genfromtxt(BOTTOM_EYE_LASER_CONFIG_FILE, delimiter=',').astype(int)

# EXCEPTIONS

class ChannelValueError(ValueError):
    """Exception class for invalid channel numbers."""

    def __init__(self, message, extra_info=None):
        super().__init__(message)
        self.extra_info = extra_info

# FUNCTION DEFS
        
# Laser beam spot function
# beam_fldr = r'C:\Users\Logan\Data\vector_tracking_models\Nova_beamSpot_Data\preliminary_beamSpot'
beam_fldr = r'.\beam_data\prelim_Nova_beamSpot'
beam_file = 'IR_beamSpot_prelim.npz'
beam_scale = 2.0
with np.load(os.path.join(beam_fldr, beam_file)) as file:
    beam_x_ang = file['x_ang'] * beam_scale
    beam_z_ang = file['z_ang'] * beam_scale
    beam_data = file['beam']
def laser_beam_profile(channel_obj, distance):
    return [beam_x_ang, beam_z_ang, beam_data]

# Function to get indices of particular value in array
def get_array_indices(array, value):
    idxs = np.where(array == value)
    row = idxs[0][0]
    column = idxs[1][0]
    return row, column

def is_top_eye_laser(channel_number):
    return channel_number in TOP_EYE_LASER_LAYOUT

def get_channel_row_column(channel_number):
    # Handle invalid channel numbers
    if channel_number < 0 or channel_number > 47:
        raise ChannelValueError("Invalid channel number. Nova channels must be within 0 to 47.")

    if channel_number in TOP_EYE_LASER_LAYOUT:
        ch_row, ch_col = get_array_indices(TOP_EYE_LASER_LAYOUT, channel_number)
    else:
        ch_row, ch_col = get_array_indices(BOTTOM_EYE_LASER_LAYOUT, channel_number)

    return ch_row, ch_col

# Get horizontal location of element
def get_horizontal_location(element_column):
    return (element_column - (N_CHANNELS_PER_BLADE - 1) / 2) * HORIZONTAL_LASER_PITCH

# Get vertical location of element
def get_vertical_location(element_row, top_eye=True):
    # Account for different vertical shifts in each eye
    vertical_shift = - int(top_eye)

    return (N_BLADES_PER_EYE / 2 + 1 - 2 * element_row + vertical_shift) * VERTICAL_LASER_PITCH

# Function to get laser and apd locations
def get_laser_location(channel_number):
    # Get laser row and column
    laser_row, laser_column = get_channel_row_column(channel_number)

    # Get laser horizontal and vertical positions
    laser_x = get_horizontal_location(laser_column)
    laser_z = get_vertical_location(laser_row, channel_number in TOP_EYE_LASER_LAYOUT)

    return laser_x, laser_z

# Function to generate channel object from channel number
def make_channel(channel_number) -> sensor.Channel:

    # Make top lens 
    Top_lens = sensor.Lens(
        axis_point = np.array((0.0, LENS_PITCH / 2)),
        entrance_y = ENTRANCE_PUPIL_Y,
        exit_y = EXIT_PUPIL_Y,
        EFL = LENS_EFL,
        distortion_coefs = LENS_DISTORTION_COEFS,
        telecentric = LENS_TELECENTRIC,
    )

    # Make bottom lens 
    Bottom_lens = sensor.Lens(
        axis_point = np.array((0.0, -LENS_PITCH / 2)),
        entrance_y = ENTRANCE_PUPIL_Y,
        exit_y = EXIT_PUPIL_Y,
        EFL = LENS_EFL,
        distortion_coefs = LENS_DISTORTION_COEFS,
        telecentric = LENS_TELECENTRIC,
    )

    # Decide which lens is TX and RX
    if channel_number in TOP_EYE_LASER_LAYOUT:
        tx_lens = Top_lens
        rx_lens = Bottom_lens
    else:
        tx_lens = Bottom_lens
        rx_lens = Top_lens

    # Get channel laser offsets
    laser_x, laser_z = get_laser_location(channel_number)
    
    # Determine vertical shifts of laser and apd location based on 
    if channel_number in TOP_EYE_LASER_LAYOUT:
        laser_v_shift = LENS_PITCH / 2
        apd_v_shift = -LENS_PITCH / 2
    else:
        laser_v_shift = -LENS_PITCH / 2
        apd_v_shift = LENS_PITCH / 2

    # Make the channel's laser
    laser = sensor.Laser(
        location = np.array((laser_x, EXIT_PUPIL_Y - LENS_EFL, laser_z + laser_v_shift))
    )

    # Make the channel's APD
    apd = sensor.APD(
        location = np.array((laser_x, EXIT_PUPIL_Y - LENS_EFL, laser_z + apd_v_shift)),
        radius = APD_RADIUS
    )

    # Construct channel object
    channel = sensor.Channel(
        channel_number=channel_number,
        laser = laser,
        apd = apd,
        laser_lens = tx_lens,
        apd_lens = rx_lens,
        beam_spot_model = laser_beam_profile
    )

    return channel

def make_sensor_channels():
    n_channels = 2 * N_BLADES_PER_EYE * N_CHANNELS_PER_BLADE

    # Make a channel for each in Nova sensor
    sensor_channels = [make_channel(ch_num) for ch_num in range(n_channels)]
    
    return tuple(sensor_channels)


# TEST PROCESSES

if __name__ == '__main__':

    pass
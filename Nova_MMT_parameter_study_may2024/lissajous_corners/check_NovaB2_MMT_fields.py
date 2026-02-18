import numpy as np

import sensor_elements as sensor
import NovaB2_channel_factory as NovaB2
import NovaB3_channel_factory as NovaB3
import perturbation_tools as prt

import matplotlib.pyplot as plt
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# MMT amplitudes
overscan = 10 # [%]

a_x_B2 = NovaB2.HORIZONTAL_LASER_PITCH / 2 * (1 + overscan / 100)
a_z_B2 = NovaB2.VERTICAL_LASER_PITCH / 2 * (1 + overscan / 100)

a_x_B3 = a_x_B2 * 1.10
a_z_B3 = a_z_B2 * 1.13

# a_x_B3 = NovaB3.HORIZONTAL_LASER_PITCH / 2 * (1 + overscan / 100)
# a_z_B3 = NovaB3.VERTICAL_LASER_PITCH / 2 * (1 + overscan / 100)

# Target
screen_distance = 5 # [m]

# PARAMETERS

FOV_PARAMETERS = {
    'min_x': (14, (1, -1)),
    'max_x': (11, (-1, -1)),
    'min_z': (23, (-1, 1)),
    'max_z': (30, (-1, -1))
}

# FUNCTION DEFS

def make_subfield_points(a_x, a_z):
    subfield_points = (
        (a_x, 0),
        (a_x, a_z / 2),
        (a_x, a_z),
        (a_x / 2, a_z),
        (0, a_z),
        (-a_x / 2, a_z),
        (-a_x, a_z),
        (-a_x, a_z / 2),
        (-a_x, 0),
        (-a_x, -a_z / 2),
        (-a_x, -a_z),
        (-a_x / 2, -a_z),
        (0, -a_z),
        (a_x / 2, -a_z),
        (a_x, -a_z),
        (a_x, -a_z / 2),
        (a_x, 0),
    )
    return subfield_points

def get_screen_points(channel, mmt_points, distance_to_screen):
    screen_points = []
    for mmt_pt in mmt_points:
        mmt_channel = prt.MMT_shift(channel, mmt_pt[0], mmt_pt[1])
        screen_point = mmt_channel.project_laser_center(distance_to_screen * 1000)
        screen_points.append((screen_point[0], screen_point[2]))
    return screen_points

def plot_mmt(ax, channels, subfield_points, distance_to_screen):
    d2s = distance_to_screen * 1000
    for i, channel in enumerate(channels):
        s_points = get_screen_points(channel, subfield_points, distance_to_screen)
        x, z = zip(*s_points)
        ax.plot(sensor.atand(np.array(x) / d2s), sensor.atand(np.array(z) / d2s), '-', c=f'C{i%10}', linewidth=1.0, zorder=4)

def get_FOV(sensor_factory, a_x, a_z):
    s_dist = 6000
    # Get min x point
    fov_params = FOV_PARAMETERS['min_x']
    min_x_channel = sensor_factory.make_channel(fov_params[0])
    shifted_channel = prt.MMT_shift(min_x_channel, fov_params[1][0] * a_x, fov_params[1][1] * a_z)
    min_x = sensor.atand(shifted_channel.project_laser_center(s_dist)[0] / s_dist)
    # Get max x point
    fov_params = FOV_PARAMETERS['max_x']
    max_x_channel = sensor_factory.make_channel(fov_params[0])
    shifted_channel = prt.MMT_shift(max_x_channel, fov_params[1][0] * a_x, fov_params[1][1] * a_z)
    max_x = sensor.atand(shifted_channel.project_laser_center(s_dist)[0] / s_dist) 
    # Get min z point
    fov_params = FOV_PARAMETERS['min_z']
    min_z_channel = sensor_factory.make_channel(fov_params[0])
    shifted_channel = prt.MMT_shift(min_z_channel, fov_params[1][0] * a_x, fov_params[1][1] * a_z)
    min_z = sensor.atand(shifted_channel.project_laser_center(s_dist)[2] / s_dist)
    # Get max z point
    fov_params = FOV_PARAMETERS['max_z']
    max_z_channel = sensor_factory.make_channel(fov_params[0])
    shifted_channel = prt.MMT_shift(max_z_channel, fov_params[1][0] * a_x, fov_params[1][1] * a_z)
    max_z = sensor.atand(shifted_channel.project_laser_center(s_dist)[2] / s_dist) 
    # Take differences to find FOVs
    fov_x = max_x - min_x
    fov_z = max_z - min_z
    return fov_x, fov_z

# PROCESSES

if __name__ == '__main__':

    ### NOVA B2 ###
    # Get nominal sensor channels 
    channels_B2 = NovaB2.make_sensor_channels()

    # Generate points on sub-fields on screen plot
    fig = plt.figure(figsize=(5.5,7), dpi=300)
    ax = fig.add_subplot(111)

    plot_mmt(ax, channels_B2, make_subfield_points(a_x_B2, a_z_B2), screen_distance)

    ax.set_xlabel('X angle [deg]')
    ax.set_ylabel('Z angle [deg]')
    ax.set_title(f'NovaB2 sub-fields ({overscan}% overscan)')

    ax.set_xlim(-80, 80)
    ax.set_ylim(-75, 75)
    ax.set_aspect('equal')

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    plt.show()

    ### NOVA B3 ###
    # Get nominal sensor channels 
    channels_B3 = NovaB3.make_sensor_channels()

    # Generate points on sub-fields on screen plot
    fig = plt.figure(figsize=(5.5,7), dpi=300)
    ax = fig.add_subplot(111)

    plot_mmt(ax, channels_B3, make_subfield_points(a_x_B3, a_z_B3), screen_distance)

    ax.set_xlabel('X angle [deg]')
    ax.set_ylabel('Z angle [deg]')
    ax.set_title(f'NovaB3 sub-fields (≈{overscan}% overscan)')

    ax.set_xlim(-80, 80)
    ax.set_ylim(-75, 75)
    ax.set_aspect('equal')

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    plt.show()

    # Compare parallax between designs
    parallax_channel = 10
    channel_B2 = NovaB2.make_channel(parallax_channel)
    channel_B3 = NovaB3.make_channel(parallax_channel)
    distances = np.arange(0.1, 1.5, 0.005) # [m]

    power_B2 = []
    power_B3 = []

    for distance in distances:
        power_B2.append(channel_B2.compute_collected_laser_power(distance * 1000))
        power_B3.append(channel_B3.compute_collected_laser_power(distance * 1000))

    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(distances, power_B2, '-', c='C0', zorder=5, label='NovaB2')
    ax.plot(distances, power_B3, '-', c='C3', zorder=5, label='NovaB3')

    ax.set_xlabel('Distance [m]')
    ax.set_ylabel('Power collected in APD [%]')

    ax.legend()

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    plt.show()

    # Get and compare FOVs
    fov_x_B2, fov_z_B2 = get_FOV(NovaB2, a_x_B2, a_z_B2)
    fov_x_B3, fov_z_B3 = get_FOV(NovaB3, a_x_B3, a_z_B3)

    print('FOV comparison:')
    print(f'Assuming {overscan}% overscan \n')

    print('=== Nova B2 ===')
    print(f'Horizontal FOV = {fov_x_B2:.2f}°')
    print(f'Vertical FOV = {fov_z_B2:.2f}°')

    print('\n=== Nova B3 ===')
    print(f'Horizontal FOV = {fov_x_B3:.2f}°')
    print(f'Vertical FOV = {fov_z_B3:.2f}°')


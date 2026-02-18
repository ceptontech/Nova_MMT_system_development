import numpy as np
import pandas as pd
from scipy.signal import convolve2d
import copy
import datetime
import pickle
import os

import sensor_elements as sensor
import NovaB2_channel_factory as NovaB2
import NovaB3_channel_factory as NovaB3
import perturbation_tools as prt
import MMT_tools as mmt
import point_counting as ptc
from MMT_sim_elements import ray_plane_intersections, transform_to_plane_coordinates

from dataclasses import dataclass

import time
from tqdm import tqdm

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Choose sensor design
sensor_design = NovaB3 # This needs to be a sensor design module with a "make_channel" function

# Choose channel to plot
ch_num = 10 # TX channel number

# Sensor max distance sense for given target reflectivity
max_distance_sense = 40 # [m] Need to manually change for different channels for RI rolloff

# Define MMT config
df = 195. # Frequency offset for both directions
overscan = 15 # [%]
mmt_config = mmt.MMTconfig(
    # Frequencies
    fx = 0 + df, # [Hz]
    fz = 5 + df, # [Hz]
    # Initial phases
    phi0 = 2 * np.pi * -0.15, # [rads] Phase added to both directions
    phix = 2 * np.pi * 0.0, # [rad] Phase added to x direction
    phiz = 2 * np.pi * 0.0, # [rad] Phase added to z direction
    # MMT amplitudes
    ax = sensor_design.HORIZONTAL_LASER_PITCH / 2 * (1 + overscan / 100), # [mm]
    az = sensor_design.VERTICAL_LASER_PITCH / 2 * (1 + overscan / 100), # [mm]
    # Frequency noise levels -- NOT IMPLEMENTED
    sigma_fx = 0.0, # [Hz]
    sigma_fz = 0.0, # [Hz]
    # Position noise levels -- NOT IMPLEMENTED
    sigma_x = 0.0, # [mm]
    sigma_z = 0.0, # [mm]
)

# Data rate
N_fire = 1 # Number of lasers fired simultaneously
data_rate = 3 # [Mega-samples/sec]

# Sim properties

# Target size
target_name = 'Lost Cargo'
target_size = (0.5, 0.12) # (x width, z height) [m]

# Option to convolve target with Gaussian beam shape
use_beam_convolution = True
beam_size = (0.32, 0.20) # (1/e^2 x, 1/e^2 z) [deg] Gaussian 1/e^2 half-width for each direction (angular)

# Distance to target
target_distance = 14.4 # [m]

# Timing
N_frames = 1

# Fractional target shift numbers
N_frac_shift = (20,6) # (Nx, Nz) number of shifts to divide the target into for better resolution

# Buffer for searching for worst case detection
buffer = 0.25 # [1] Amount of FoV to crop from each side

# Minimum detection points
min_detect_points = 6

# Option to compute MMT frequency sweep -- MIGHT BE SLOW
compute_2D_map = True

beam_size_x_sweep = np.arange(0.17, 0.38, 0.01)
beam_size_z_sweep = np.arange(0.06, 0.27, 0.01)

# beam_size_x_sweep = (0.17, 0.27, 0.37)
# beam_size_z_sweep = (0.06, 0.16, 0.26)

# mmt_freq_sweep = (190, 195, 200, 205)
# overscan_sweep = (10, 12, 15)

# Bisection solver settings
low_dist = 10.0
high_dist = 20.0
tolerance = 0.1
desired_pass_rate = 0.95

# END OF INPUTS
###################################

# Construct timing object
dt = 1 / (data_rate * 1e6) # Time between average laser firing
@dataclass
class SimTiming:
    t0: float = 0. # [sec]
    tf: float = 0.25 / np.abs(mmt_config.fx - mmt_config.fz) * (N_frames + 0.0) # [sec]
    t_step: float = 48 * dt # [sec]

sim_timing = SimTiming()

# PARAMETER AND DATA LOADING

# Convert beam size to 1 sigma
beam_size = (beam_size[0] / 2, beam_size[1] / 2)

# Lens RI data location
lens_RI_file = r'.\beam_data\lens_RI\NovaB3_lensRIdata.csv'

# Load in lens RI data
lens_RI_data = pd.read_csv(lens_RI_file, header=0)
lens_FA = lens_RI_data['field_angle'].values
lens_x_RI = lens_RI_data['uncut_RI'].values
lens_z_RI = lens_RI_data['cut_RI'].values

# Interpolation function to pulse RI values
def get_RI_values(ang_x, ang_z):
    RI_x = np.interp(ang_x, lens_FA, lens_x_RI)
    RI_z = np.interp(ang_z, lens_FA, lens_z_RI)
    return RI_x, RI_z

# Get laser vector for center of channel
def get_channel_RI(channel):
        pt_center = channel.project_laser_center(10000) # Project to an arbitrary distance
        # Compute x, z field angles
        fa_x = np.rad2deg(np.arctan((pt_center[0] - channel.laser_lens_entrance_pupil[0]) / (pt_center[1] - channel.laser_lens_entrance_pupil[1])))
        fa_z = np.rad2deg(np.arctan((pt_center[2] - channel.laser_lens_entrance_pupil[2]) / (pt_center[1] - channel.laser_lens_entrance_pupil[1])))
        
        return get_RI_values(np.abs(fa_x), np.abs(fa_z))

# FUNCTION DEFS

def plot_rectangle(ax, center, width, height, linestyle='-', color='k', linewidth=2, zorder=3):
    """
    Plots a rectangle on the given axis 'ax'.
    
    Parameters:
    - ax: Matplotlib axis object where the rectangle will be added.
    - center: Tuple (x, y) representing the center of the rectangle.
    - width: Width of the rectangle.
    - height: Height of the rectangle.
    - linestyle: (Optional) Line style of the rectangle's outline.
    - color: (Optional) Color of the rectangle's outline.
    - linewidth: (Optional) Width of the rectangle's outline.
    """
    # Calculate the lower-left corner of the rectangle
    lower_left = (center[0] - width / 2, center[1] - height / 2)
    
    # Create a Rectangle patch
    rect = patches.Rectangle(lower_left, width, height, 
                             linestyle=linestyle, edgecolor=color, 
                             linewidth=linewidth, facecolor='none', 
                             zorder=zorder)
    
    # Add the rectangle to the axis
    ax.add_patch(rect)

def run_mmt_ch_sim(nom_ch: sensor.Channel, timing_obj: SimTiming, mmt_config: mmt.MMTconfig, screen_distance: float=5.):
    # Instantiate the MMT state object
    mmt_state = mmt.generate_mmt_state(mmt_config, timing_obj.t0)

    # Instantiate laser points
    laser_points = []
    t_fire = []

    # Loop through time points until the final time is reached
    while mmt_state.t <= timing_obj.tf:
        # Get the MMT-shifted channel
        shifted_ch = mmt.get_MMT_shifted_channels(nom_ch, mmt_config, mmt_state)

        # Get the laser point
        spot_center = shifted_ch.project_laser_center(screen_distance * 1000)
        
        # Store the result
        laser_points.append((spot_center[0] / 1000, spot_center[1] / 1000, spot_center[2] / 1000))
        t_fire.append(mmt_state.t)

        # Update the MMT state
        mmt.update_MMT_state(mmt_config, mmt_state, timing_obj.t_step)

    return np.array(t_fire), np.array(laser_points)

# Function to simulate effective target size based on distance sense
def compute_effective_target_size(target_size, target_distance, beam_size, power_fraction, display=False):

    def gaussian_2d(x, y, sigma_x, sigma_z):
        g = np.exp(-((x / sigma_x) ** 2 + (y / sigma_z) ** 2) / 2)
        return g / g.sum()

    def rectangle_2d(x, y, dx, dz):
        return (np.abs(x) <= dx / 2) & (np.abs(y) <= dz / 2)

    def contour_dimensions(contour):
        vertices = contour.collections[0].get_paths()[0].vertices
        min_x, max_x = vertices[:, 0].min(), vertices[:, 0].max()
        min_z, max_z = vertices[:, 1].min(), vertices[:, 1].max()
        width = max_x - min_x
        height = max_z - min_z
        return width, height
    
    # Compute beam size at target distance
    sigma_x = target_distance * np.tan(np.deg2rad(beam_size[0]))
    sigma_z = target_distance * np.tan(np.deg2rad(beam_size[1]))

    # Grid for profiles
    x = np.linspace(-target_size[0]*1.5, target_size[0]*1.5, 120)
    z = np.linspace(-target_size[1]*1.5, target_size[1]*1.5, 120)
    X, Z = np.meshgrid(x, z)

    # Create profiles
    rect_profile = rectangle_2d(X, Z, target_size[0], target_size[1])
    gaussian_profile = gaussian_2d(X, Z, sigma_x, sigma_z)

    # Convolution
    convolved = convolve2d(rect_profile, gaussian_profile, mode='same')

    # Check for too low of signal
    if convolved.max() < power_fraction:
        raise ValueError('Max signal is below detection threshold.')

    # Display result
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    contour = ax.contour(X, Z, convolved, levels=[power_fraction], colors='red', zorder=4)

    # Get contour dimensions
    width, height = contour_dimensions(contour)

    cax = ax.pcolor(x, z, convolved, cmap='viridis', zorder=3)

    plot_rectangle(ax, (0, 0), target_size[0], target_size[1], linestyle='--', linewidth=1.0, color='w', zorder=5)

    ax.axis('scaled')

    cbar = plt.colorbar(cax)
    cbar.set_label('Relative return strength')

    ax.set_xlabel('x [m]')
    ax.set_ylabel('z [m]')

    ax.set_title(f'Convolution of beam and target (Red = Effective size)', fontsize=10)

    if display:
        plt.show()
    else:
        plt.close(fig)

    return (width, height)


def get_scan_xz(channel, sim_timing, mmt_config, target_distance):
    # Get laser vector for center of channel
    pt_center = channel.project_laser_center(target_distance * 1000)

    # Run MMT sim
    t, laser_points = run_mmt_ch_sim(channel, sim_timing, mmt_config, target_distance)

    # Get the normalized channel center vector
    v_channel = pt_center - channel.laser_lens_entrance_pupil
    v_channel = v_channel / np.linalg.norm(v_channel)

    # Find point in target plane
    pt_target_plane = channel.laser_lens_entrance_pupil + target_distance * 1000 * v_channel
    target_scan_pts = ray_plane_intersections(channel.laser_lens_entrance_pupil, laser_points*1000, pt_target_plane, -v_channel)

    # Transform the coordinates into the target plane x, z coordinates
    laser_points = transform_to_plane_coordinates(target_scan_pts, pt_target_plane, -v_channel) / 1000

    # Plot the scan pattern
    x = laser_points[:,0]
    z = laser_points[:,1]

    return x, z, t

def calc_pass_rate(channel, sim_timing, mmt_config, target_distance, target_size, beam_size, use_eff_beam=True, **kwargs):
    # Calculations for effective beam size
    if use_eff_beam:
        # Compute channel center RI values in case they are needed
        RI_x, RI_z = get_channel_RI(channel)

        # Compute required power fraction
        if target_distance > max_distance_sense:
            raise ValueError('Target distance exceeds max distance sense')
        power_frac = (target_distance / max_distance_sense)**2 / min((RI_x, RI_z))**2

        # Compute effective target size
        target_size = compute_effective_target_size(target_size, target_distance, beam_size, power_frac, display=False)

    # Compute the scan pattern
    x, z, _ = get_scan_xz(channel, sim_timing, mmt_config, target_distance)

    # Compute point count map
    pt_count, x_box, z_box = ptc.fraction_step_point_count(x, z, box_size=target_size, **kwargs)

    # Compute failure rate
    fail_rate, _, _ = ptc.calc_failure_rates(x, z, x_box, z_box, pt_count, min_points=(min_detect_points,), roi_scale=0.9)

    return 1 - fail_rate[0]

# PROCESSES

if __name__ == '__main__':

    # Make sensor channel
    channel = sensor_design.make_channel(ch_num)

    # Compute channel center RI values in case they are needed
    RI_x, RI_z = get_channel_RI(channel)

    # Compute scan pattern
    t_start = time.time()
    x, z, t = get_scan_xz(channel, sim_timing, mmt_config, target_distance)
    t_stop = time.time()
    t_sim = t_stop - t_start
    print(f'Full simulation took {t_sim:.2f} sec')
    print(f'Sim time = {1000 * t_sim / N_frames:.3f} msec per frame')

    # Plot scan pattern
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(x, z, '-', c='#DDDDDD', linewidth=0.5, zorder=3)
    cax = ax.scatter(x, z, c=t * 4 * np.abs(mmt_config.fx - mmt_config.fz), s=1, marker='o', cmap='turbo', zorder=6)

    cbar = plt.colorbar(cax)
    cbar.set_label('Frame number')

    ax.set_xlabel('x [m]')
    ax.set_ylabel('z [m]')

    ax.set_title(f'CH{ch_num} Scan @ {target_distance:.1f}m (fx={mmt_config.fx:.2f}Hz; fz={mmt_config.fz:.2f}Hz)', fontsize=10)

    plt.show()

    # Consider beam size if requested
    if use_beam_convolution:
        # Compute required power fraction
        if target_distance > max_distance_sense:
            raise ValueError('Target distance exceeds max distance sense')
        power_frac = (target_distance / max_distance_sense)**2 / min((RI_x, RI_z))**2

        # Compute effective target size
        target_size_input = target_size
        new_target_size = compute_effective_target_size(target_size, target_distance, beam_size, power_frac, display=True)
        print('\nEffective target size calculation results')
        print(f'Return power required @ {target_distance} m: {power_frac * 100:.1f}%')
        print(f'Width = {target_size[0]:.3f} m (input = {target_size_input[0]:.3f} m)')
        print(f'Height = {target_size[1]:.3f} m (input = {target_size_input[1]:.3f} m)')
    else:
        new_target_size = target_size

    # Calculate points on target grid
    func_start = time.time()

    # Slide target all the way until it overextends the FoV
    overfill_scan=True

    # pt_count, x_box, z_box = ptc.count_points_in_grid(x, z, box_size=target_size, box_offset=box_offset, overfill_scan=overfill_scan)
    
    pt_count_comp, x_box_comp, z_box_comp = ptc.fraction_step_point_count(x, z, box_size=new_target_size, step_numbers=N_frac_shift, overfill_scan=overfill_scan)

    func_end = time.time()
    func_time = func_end - func_start
    print(f'\nPoint count map calculation time = {1000 * func_time:.3f} msec')

    # Plot resulting point count map
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    cax = ax.pcolor(x_box_comp, z_box_comp, pt_count_comp, vmin=0, vmax=min_detect_points, cmap='turbo', zorder=5)

    cbar = plt.colorbar(cax)
    cbar.set_label('N points on target')

    ax.set_xlabel('x [m]')
    ax.set_ylabel('z [m]')

    ax.set_title(f'CH{ch_num} Scan @ {target_distance:.1f}m (fx={mmt_config.fx:.2f}Hz; fz={mmt_config.fz:.2f}Hz)', fontsize=10)

    plt.show()

    # Find the worst case in the center of the field of view
    worst_count, x_worst, z_worst = ptc.find_min_count(x_box_comp, z_box_comp, pt_count_comp)
    
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(x, z, '-', c='#DDDDDD', linewidth=0.5, zorder=3)
    cax = ax.scatter(x, z, c='blue', s=3, marker='o', zorder=4)

    plot_rectangle(ax, (x_worst, z_worst), target_size[0], target_size[1], color='r', linewidth=1.5, zorder=3)

    ax.set_xlim(x_worst - 2 * target_size[0], x_worst + 2 * target_size[0])
    ax.set_ylim(z_worst - 2 * target_size[1], z_worst + 2 * target_size[1])
    ax.set_aspect('equal')

    ax.set_xlabel('x [m]')
    ax.set_ylabel('z [m]')

    ax.set_title(f'CH{ch_num} Scan @ {target_distance:.1f}m (fx={mmt_config.fx:.2f}Hz; fz={mmt_config.fz:.2f}Hz) — {int(worst_count)} pts', fontsize=10)

    plt.show()

    # Compute the failure rates at each min point level
    fail_rate, roi_center, roi_size = ptc.calc_failure_rates(x, z, x_box_comp, z_box_comp, pt_count_comp, min_points=(min_detect_points,), roi_scale=0.9)
    fail_rate = fail_rate[0]
    pass_rate = 1 - fail_rate

    # Plot failure map
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    cax = ax.pcolor(x_box_comp, z_box_comp, pt_count_comp, vmin=0, vmax=min_detect_points, cmap='Reds_r', zorder=4)

    plot_rectangle(ax, roi_center, roi_size[0], roi_size[1], color='k', linestyle='--', linewidth=1.5, zorder=5)

    cbar = plt.colorbar(cax)
    cbar.set_label('N points on target')

    ax.set_xlabel('x [m]')
    ax.set_ylabel('z [m]')

    ax.set_title(f'CH{ch_num} Scan @ {target_distance:.1f}m — {100*pass_rate:.1f}% Pass @ {min_detect_points} pts', fontsize=10)

    plt.show()

    # if compute_MMT_freq_sweep:
    #     print('Computing MMT frequency sweep as requested on Line 87')
    #     # Loop through all MMT frequencies
    #     pass_rates = []
    #     for mmt_freq in tqdm(mmt_freq_sweep):
    #         mmt_config_sweep = copy.deepcopy(mmt_config)
    #         mmt_config_sweep.fx = mmt_freq
    #         mmt_config_sweep.fz = mmt_freq + 5.
    #         pass_rates.append(calc_pass_rate(channel, sim_timing, mmt_config_sweep, target_distance, 
    #                                          box_size=target_size, step_numbers=N_frac_shift, overfill_scan=overfill_scan))
    #     pass_rates = np.array(pass_rates)
        
    #     # Plot results
    #     fig = plt.figure(figsize=(5,3), dpi=300)
    #     ax = fig.add_subplot(111)

    #     ax.plot(mmt_freq_sweep, pass_rates * 100, '-', c='C0', linewidth=1.0, alpha=0.4, zorder=4)
    #     ax.plot(mmt_freq_sweep, pass_rates * 100, 'o', c='C0', markersize=3, zorder=5)

    #     ax.axhline(95, linestyle='-', linewidth=1.5, color='red', alpha=0.5, zorder=3)

    #     ax.set_xlabel('MMT frequency (x) [Hz]')
    #     ax.set_ylabel('Detection success rate [%]')
    #     ax.set_title(f'CH{ch_num}; {target_name} @ {target_distance:.1f}m; {data_rate} Msamples/sec; min {min_detect_points} pts', fontsize=12)

    #     ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    #     ax.minorticks_on()
    #     ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    #     plt.show()


    # if compute_target_distance_sweep:
    #     print('Computing target distance sweep as requested on Line 91')
    #     # Loop through all MMT frequencies
    #     pass_rates = []
    #     for t_distance in tqdm(target_distance_sweep):
    #         # Compute required power fraction
    #         if use_beam_convolution:
    #             try:
    #                 if t_distance > max_distance_sense:
    #                     raise ValueError('Target distance exceeds max distance sense')
    #                 power_frac = (t_distance / max_distance_sense)**2 / min((RI_x, RI_z))**2

    #                 # Compute effective target size
    #                 target_size = compute_effective_target_size(target_size_input, t_distance, beam_size, power_frac, display=False)
    #             except Exception:
    #                 pass_rates.append(0.0)
    #                 continue

    #         pass_rates.append(calc_pass_rate(channel, sim_timing, mmt_config, t_distance, 
    #                                          box_size=target_size, step_numbers=N_frac_shift, overfill_scan=overfill_scan))
    #     pass_rates = np.array(pass_rates)
        
    #     # Plot results
    #     fig = plt.figure(figsize=(5,3), dpi=300)
    #     ax = fig.add_subplot(111)

    #     ax.plot(target_distance_sweep, pass_rates * 100, '-', c='C0', linewidth=1.0, alpha=0.4, zorder=4)
    #     ax.plot(target_distance_sweep, pass_rates * 100, 'o', c='C0', markersize=3, zorder=5)

    #     ax.axhline(95, linestyle='-', linewidth=1.5, color='red', alpha=0.5, zorder=3)

    #     ax.set_xlabel('Target distance [m]')
    #     ax.set_ylabel('Detection success rate [%]')
    #     ax.set_title(f'CH{ch_num}; MMT fx = {mmt_config.fx:.2f} Hz; {data_rate} Msamples/sec; min {min_detect_points} pts', fontsize=12)

    #     ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    #     ax.minorticks_on()
    #     ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    #     plt.show()

    if compute_2D_map:

        distance_map = []
        for beam_y in tqdm(beam_size_z_sweep):
            y_row = []

            for beam_x in beam_size_x_sweep:
                beam_size_adj = (beam_x / 2, beam_y / 2)

                # Implement a bisection solver for target distance
                low = low_dist
                high = high_dist

                got_lucky = False
                while (high - low) > tolerance:
                    mid = (low + high) / 2
                    # Run pass rate for mid case
                    try:
                        result_mid = calc_pass_rate(channel, sim_timing, mmt_config, mid, target_size, beam_size_adj, use_eff_beam=True,
                                                    step_numbers=N_frac_shift, overfill_scan=overfill_scan)
                    except:
                        result_mid = 0

                    if result_mid == desired_pass_rate:
                        max_distance = mid
                        got_lucky = True
                        break

                    # Run pass rate for low case
                    try:
                        result_low = calc_pass_rate(channel, sim_timing, mmt_config, low, target_size, beam_size_adj, use_eff_beam=True,
                                                    step_numbers=N_frac_shift, overfill_scan=overfill_scan)
                    except:
                        result_low = 0
        
                    if (result_mid - desired_pass_rate) * (result_low - desired_pass_rate) < 0:
                        high = mid  # The target is between low and mid
                    else:
                        low = mid  # The target is between mid and high

                if not got_lucky:
                    max_distance = (low + high) / 2

                y_row.append(max_distance)

            distance_map.append(y_row)


        # distance_map = []
        # for oscan in tqdm(overscan_sweep):
        #     oscan_row = []

        #     for freq in mmt_freq_sweep:
        #         mmt_config_sweep = copy.deepcopy(mmt_config)
        #         mmt_config_sweep.fx = freq
        #         mmt_config_sweep.fz = freq + 5.
        #         mmt_config_sweep.ax = sensor_design.HORIZONTAL_LASER_PITCH / 2 * (1 + oscan / 100) # [mm]
        #         mmt_config_sweep.az = sensor_design.VERTICAL_LASER_PITCH / 2 * (1 + oscan / 100) # [mm]

        #         # Implement a bisection solver for target distance
        #         low = low_dist
        #         high = high_dist

        #         got_lucky = False
        #         while (high - low) > tolerance:
        #             mid = (low + high) / 2
        #             # Run pass rate for mid case
        #             try:
        #                 result_mid = calc_pass_rate(channel, sim_timing, mmt_config_sweep, mid, target_size, use_eff_beam=True,
        #                                             step_numbers=N_frac_shift, overfill_scan=overfill_scan)
        #             except:
        #                 result_mid = 0

        #             if result_mid == desired_pass_rate:
        #                 max_distance = mid
        #                 got_lucky = True
        #                 break

        #             # Run pass rate for low case
        #             try:
        #                 result_low = calc_pass_rate(channel, sim_timing, mmt_config_sweep, low, target_size, use_eff_beam=True,
        #                                             step_numbers=N_frac_shift, overfill_scan=overfill_scan)
        #             except:
        #                 result_low = 0
        
        #             if (result_mid - desired_pass_rate) * (result_low - desired_pass_rate) < 0:
        #                 high = mid  # The target is between low and mid
        #             else:
        #                 low = mid  # The target is between mid and high

        #         if not got_lucky:
        #             max_distance = (low + high) / 2

        #         oscan_row.append(max_distance)

        #     distance_map.append(oscan_row)
                
        # distance_map = np.array(distance_map)

        results = {
            'ch_num': ch_num,
            'max_distance_sense': max_distance_sense,
            'data_rate': data_rate,
            'overscan': overscan,
            'mmt_frequency': df,
            'distance_map': distance_map,
            'beam_x': beam_size_x_sweep,
            'beam_z': beam_size_z_sweep,
        }
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        save_name = os.path.join(r'.\2Dmaps', '2Dmap_beamSize_result_' + timestamp + '.pkl')

        print('Saving data...')
        with open(save_name, 'wb') as file:
            pickle.dump(results, file)
        print('2D map complete!')


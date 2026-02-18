import numpy as np
import pandas as pd
from scipy.signal import convolve2d
import copy

import sensor_elements as sensor
import NovaB2_channel_factory as NovaB2
import NovaB3_channel_factory as NovaB3
import perturbation_tools as prt
import MMT_tools as mmt
import point_counting as ptc
from MMT_sim_elements import ray_plane_intersections, transform_to_plane_coordinates

from scipy.spatial import ConvexHull
from shapely.geometry import Polygon, Point, mapping, MultiPolygon

from dataclasses import dataclass

import time
from tqdm import tqdm

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})
from matplotlib.patches import Polygon as MplPolygon
from descartes import PolygonPatch

# INPUTS

# Choose sensor design
sensor_design = NovaB3 # This needs to be a sensor design module with a "make_channel" function

# Choose channel group for corner formation
ch_select = {
    'top_left': 38,
    'top_right': 35,
    'bottom_left': 15,
    'bottom_right': 10
}


# Distance to target
target_distance = 15 # [m]

# Define MMT config
df = 180. # Frequency offset for both directions
overscan = 5 # [%]
mmt_config = mmt.MMTconfig(
    # Frequencies
    fx = 0 + df, # [Hz]
    fz = 5 + df, # [Hz]
    # Initial phases
    phi0 = 2 * np.pi * -0.15, # [rads] Phase added to both directions
    phix = 2 * np.pi * 0.75, # [rad] Phase added to x direction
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

# Option to convolve target with Gaussian beam shape
use_beam_convolution = True
beam_size = (0.31, 0.16) # (1/e^2 x, 1/e^2 z) [deg] Gaussian 1/e^2 half-width for each direction (angular)

# Timing
N_frames = 1.024

# Option to compute MMT frequency sweep -- MIGHT BE SLOW
compute_MMT_freq_sweep = True
mmt_freq_sweep = np.arange(130, 251, 5)

# Option to compute target distance sweep sweep -- MIGHT BE SLOW
compute_overscan_sweep = True
overscan_sweep = np.arange(0, 16.5, 0.5)

# END OF INPUTS
###################################

# Parameters
GRID_COLOR = '#DDDDDD'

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

    # # Get the normalized channel center vector
    # v_channel = pt_center - channel.laser_lens_entrance_pupil
    # v_channel = v_channel / np.linalg.norm(v_channel)

    # # Find point in target plane
    # pt_target_plane = channel.laser_lens_entrance_pupil + target_distance * 1000 * v_channel
    # target_scan_pts = ray_plane_intersections(channel.laser_lens_entrance_pupil, laser_points*1000, pt_target_plane, -v_channel)

    # # Transform the coordinates into the target plane x, z coordinates
    # laser_points = transform_to_plane_coordinates(target_scan_pts, pt_target_plane, -v_channel) / 1000

    # Plot the scan pattern
    x = laser_points[:,0]
    z = laser_points[:,2]

    return x, z, t

def compute_points(channels: dict, verbose=False):
    if verbose:
        print('\n' + 5*'=' + ' Computing scan patterns ' + 5*'='+'\n')
    points = {}
    for position, channel in channels.items():
        if verbose: print(f'Computing scan pattern for CH{channel.channel_number} ({position})')
        t_start = time.time()
        x, z, t = get_scan_xz(channel, sim_timing, mmt_config, target_distance)
        t_stop = time.time()
        t_sim = t_stop - t_start
        if verbose:
            print(f'Full simulation took {t_sim:.2f} sec')
            print(f'Sim time = {1000 * t_sim / N_frames:.3f} msec per frame')
        points[position] = (x, z, t)
    return points

def calculate_centroid(points):
    # Assuming points is a tuple (x, z)
    x, z = points
    centroid_x = np.mean(x)
    centroid_z = np.mean(z)
    return np.array([centroid_x, centroid_z])

def define_roi(points_dict):
    centroids = {key: calculate_centroid(value[:2]) for key, value in points_dict.items()}
    # Create a polygon using the centroids in a specific order
    ordered_keys = ['top_left', 'top_right', 'bottom_right', 'bottom_left']
    polygon_points = [centroids[key] for key in ordered_keys]
    return Polygon(polygon_points)

def convex_hull_polygon(points):
    hull = ConvexHull(points)
    return Polygon([points[vertex] for vertex in hull.vertices])

def calculate_uncovered_area(points_dict):
    roi = define_roi(points_dict)
    hull_polygons = []

    for key, value in points_dict.items():
        points = np.vstack(value[:2]).T  # Create a 2D array from x and z
        hull_polygons.append(convex_hull_polygon(points))

    # Calculate the area not covered by any hull
    total_hull_union = hull_polygons[0]
    for hull in hull_polygons[1:]:
        total_hull_union = total_hull_union.union(hull)

    uncovered_area = roi.difference(total_hull_union).area
    return max(uncovered_area, 0), roi.difference(total_hull_union)  # Return zero if the result is negative

def plot_polygon(ax, polygon, color='red', alpha=0.5, zorder=2, edgecolor='none'):
    """Plots a single Polygon using matplotlib."""
    x, y = polygon.exterior.xy
    ax.fill(x, y, color=color, alpha=alpha, edgecolor=edgecolor, zorder=zorder)
    for interior in polygon.interiors:
        x, y = interior.xy
        ax.fill(x, y, color='white', alpha=1, edgecolor=edgecolor, zorder=zorder+1)  # Fill holes with white


# PROCESSES

if __name__ == '__main__':

    # Make sensor channels
    channels = {}
    for position, ch_num in ch_select.items():
        channels[position] = sensor_design.make_channel(ch_num)

    # Compute scan pattern
    points = compute_points(channels, verbose=True)

    print('Computing unscanned area...')
    unscanned_area, ua_obj = calculate_uncovered_area(points)
    print(f'\nUnscanned area = {unscanned_area:.2f} m^2')

    # Plot scan pattern
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    p_colors = {'top_left': 'C0', 'top_right': 'C1', 'bottom_left': 'C2', 'bottom_right': '#555555'}
    for position, (x, z, t) in points.items():
        p_color = p_colors[position]

        ax.plot(x, z, '-', c=p_color, linewidth=0.5, zorder=4)
        # ax.scatter(x, z, c=p_color, s=1, marker='o', zorder=6)

    if unscanned_area > 0.000001:
        if isinstance(ua_obj, Polygon):
            plot_polygon(ax, ua_obj)
        elif isinstance(ua_obj, MultiPolygon):
            for poly in ua_obj.geoms:
                plot_polygon(ax, poly)

    ax.set_xlabel('x [m]')
    ax.set_ylabel('z [m]')

    ax.set_title(f'Lissajous Scan @ {target_distance:.1f}m (fx={mmt_config.fx:.2f}Hz; fz={mmt_config.fz:.2f}Hz)', fontsize=10)

    plt.show()

    # Do overscan sweep if requested
    if compute_overscan_sweep:
        print('\nRunning overscan sweep study...\n')
        unscanned_area_list = []
        for oscan in tqdm(overscan_sweep):
            mmt_config.ax = sensor_design.HORIZONTAL_LASER_PITCH / 2 * (1 + oscan / 100)
            mmt_config.az = sensor_design.VERTICAL_LASER_PITCH / 2 * (1 + oscan / 100)

            # Compute unscanned area
            points = compute_points(channels)
            unscanned_area, _ = calculate_uncovered_area(points)
            unscanned_area_list.append(unscanned_area)

        unscanned_area_list = tuple(unscanned_area_list)
    
        fig = plt.figure(figsize=(5,3), dpi=300)
        ax = fig.add_subplot(111)

        ax.plot(overscan_sweep, unscanned_area_list, '-', linewidth=1.0, c='C0', zorder=4)

        ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
        ax.minorticks_on()
        ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

        ax.set_xlabel('MMT overscan [%]')
        ax.set_ylabel('Unscanned area [m²]')
        ax.set_title(f'¼ Lissajous scan gap area @ {target_distance:.0f} m')

        plt.show()



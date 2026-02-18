import numpy as np
from dataclasses import dataclass, field
import types
from typing import Union, Callable

import sensor_elements as sensor
import perturbation_tools as prt
import MMT_tools as mmt

# PARAMETERS 

# Screen distance for laser vector extraction
VECTOR_TRACK_SCREEN_DISTANCE = 1 # [m]

# PRELIM FUNCTION DEFS

# Basic firing function
def base_firing_function(*args, **kwargs):
    return 48 / 750e3

# CLASS DEFS

# Simulation timing object
@dataclass
class SimTiming:
    t0: float = 0. # [sec]
    tf: float = 0.05  # [sec]
    
# Channel object
@dataclass
class SimChannel:
    channel_number: int = 0
    nominal_channel: sensor.Channel = None
    fire_function: Callable = None

    def ray_origin(self):
        if type(self.nominal_channel) == type(None):
            return None
        
        return self.nominal_channel.laser_lens_entrance_pupil

# Sensor object
@dataclass
class SimSensor:
    sensor_name: str = 'Nameless sensor'
    optical_center: tuple = (0., 0., 0.)
    center_axis: tuple = (0., 1., 0.)
    mmt_config: mmt.MMTconfig = None
    channel_factory: types.ModuleType = None
    fire_function: Callable = base_firing_function
    channels: Union[list, tuple] = None
    has_channels: bool = False

# Mesh system object
@dataclass
class MeshSystem:
    system_name: str = 'Nameless system'
    sensors: Union[list, tuple] = None

# Classes for defining targets
    
# Plane object
@dataclass
class Plane:
    center: tuple = (0., 1., 0.)
    normal: tuple = (0., -1., 0.)

# Function for intersection of ray with plane 
def ray_plane_intersections(pt0, pt1, ptp, vn):
    """
    Finds the intersections of rays with a plane.
    
    Parameters:
    - pt0: Origin point of the rays (1x3 array).
    - pt1: Array of direction points for the rays (Nx3 array).
    - ptp: A point on the plane (1x3 array).
    - vn: Normal vector of the plane (1x3 array).
    
    Returns:
    - An Nx3 array of intersection points. Points are all nan if the ray does not intersect
      the plane in the forward direction.
    """
    # Ensure inputs are numpy arrays
    pt0, pt1, ptp, vn = map(np.asarray, (pt0, pt1, ptp, vn))
    
    # Normalize the normal vector
    vn_normalized = vn / np.linalg.norm(vn)
    
    # Direction vectors for the rays
    directions = pt1 - pt0
    
    # Dot products of direction vectors with the normal vector
    dot_products = np.dot(directions, vn_normalized)
    
    # Check for parallel rays (dot product is zero)
    parallel_mask = np.isclose(dot_products, 0)
    
    # Calculate the t parameter for the intersection point
    t = np.dot(ptp - pt0, vn_normalized) / dot_products
    
    # Calculate the intersection points
    intersections = pt0 + t[:, np.newaxis] * directions
    
    # Set intersection points to nan for parallel rays or rays that intersect behind the origin
    intersections[parallel_mask | (t < 0)] = np.nan
    
    return intersections

# Old transformation
# def transform_to_plane_coordinates(pt_int, ptp, vn):
#     # Normalize the normal vector
#     vn_normalized = vn / np.linalg.norm(vn)

#     # Compute the unit vector zp in the direction of the projection of the original z-axis onto the target plane
#     zp = np.array([0, 0, 1]) - np.dot(np.array([0, 0, 1]), vn_normalized) * vn_normalized
#     zp = zp / np.linalg.norm(zp)

#     # Compute the unit vector xp as the cross product of zp and the normalized vn
#     xp = np.cross(zp, vn_normalized)

#     # Transform the points in pt_int to the new 2D coordinate system
#     transformed_points = np.zeros((pt_int.shape[0], 2))
#     transformed_points[:, 0] = np.dot(pt_int - ptp, xp)  # xp coordinates
#     transformed_points[:, 1] = np.dot(pt_int - ptp, zp)  # zp coordinates

#     return transformed_points

def transform_to_plane_coordinates(pt_int, ptp, vn):
    # Normalize the normal vector of the target plane
    vn_normalized = vn / np.linalg.norm(vn)

    # Normal vector of the plane formed by the original x, y axes (z-axis in the original coordinate system)
    original_plane_normal = np.array([0, 0, 1])

    # Calculate the intersection line (new x-axis) between the original x, y plane and the target plane
    new_x_axis = np.cross(original_plane_normal, vn_normalized)
    new_x_axis /= np.linalg.norm(new_x_axis)

    # Ensure that the new x-axis is closer to the old x-axis
    if np.dot(new_x_axis, np.array([1, 0, 0])) < 0:
        new_x_axis = -new_x_axis

    # Calculate the new vertical axis (y-axis in the transformed coordinates)
    new_z_axis = np.cross(vn_normalized, new_x_axis)
    new_z_axis /= np.linalg.norm(new_z_axis)

    # Transform each point in pt_int to the new coordinate system
    transformed_points = np.zeros((pt_int.shape[0], 2))
    for i, point in enumerate(pt_int):
        transformed_points[i, 0] = np.dot(point - ptp, new_x_axis)  # New x coordinate
        transformed_points[i, 1] = np.dot(point - ptp, new_z_axis)  # New y coordinate

    return transformed_points

# Function for intersection of ray with cylinder
def ray_cylinder_intersection(pt0, pt1, ptc, R, va):
    # Ensure va is a unit vector
    va /= np.linalg.norm(va)

    # Direction vectors of the rays
    d = pt1 - pt0

    # Coefficients for the quadratic equation (At^2 + Bt + C = 0)
    a = np.sum(np.cross(d, va)**2, axis=1)
    b = 2 * np.sum(np.cross(d, va) * np.cross(pt0 - ptc, va), axis=1)
    c = np.sum(np.cross(pt0 - ptc, va)**2, axis=1) - R**2

    # Discriminant
    discriminant = b**2 - 4 * a * c

    # Initialize an array to store the intersection points
    intersections = np.full_like(pt1, np.nan)

    # Find the intersections for rays that hit the cylinder
    mask = discriminant >= 0
    t1 = (-b[mask] - np.sqrt(discriminant[mask])) / (2 * a[mask])
    t2 = (-b[mask] + np.sqrt(discriminant[mask])) / (2 * a[mask])

    # Choose the smallest positive t value for each ray
    t = np.where(t1 > 0, t1, t2)
    valid_t = (t > 0) & mask

    # Calculate the intersection points
    intersections[valid_t] = pt0[valid_t] + d[valid_t] * t[valid_t, None]

    return intersections

# SYSTEM DEFINITION HELPER FUNCTION DEFS
    
def make_channels_from_list(sensor: SimSensor, ch_list):
    # Catch missing sensor factory
    if type(sensor.channel_factory) == type(None):
        raise TypeError(f'No sensor factory present for {sensor.sensor_name}')
    
    # Generate channel object list
    ch_objects = []
    for ch_num in ch_list:
        channel = SimChannel(
            channel_number = ch_num,
            nominal_channel = sensor.channel_factory.make_channel(ch_num),
            fire_function = sensor.fire_function
        )
        ch_objects.append(channel)

    # Pack into sensor object
    sensor.channels = tuple(ch_objects)
    sensor.has_channels = True # Update channel presence flag
    return None

def make_all_channels(sensor: SimSensor, n_channels=48):
    # Run channel generation for all N channels
    make_channels_from_list(sensor, [i for i in range(n_channels)])
    return None

# SIMULATION FUNCTION DEFS
    
# Simulate channel
def simulate_channel_scan(channel: SimChannel, timing: SimTiming, mmt_conf: mmt.MMTconfig):
    # Instantiate the MMT state object
    mmt_state = mmt.generate_mmt_state(mmt_conf, timing.t0)

    # Determine the first firing time
    dt_fire0 = channel.fire_function(channel.channel_number, mmt_state, mmt_conf)

    # Update initial MMT state
    mmt.update_MMT_state(mmt_conf, mmt_state, dt_fire0)

    # Instantiate outputs
    laser_points = []
    t_fire = []

    # Loop through time points
    while mmt_state.t <= timing.tf:
        # Get the MMT-shifted channel
        shifted_ch = mmt.get_MMT_shifted_channels(channel.nominal_channel, mmt_conf, mmt_state)

        # Get the laser point
        spot_center = shifted_ch.project_laser_center(VECTOR_TRACK_SCREEN_DISTANCE * 1000)

        # Store the result
        laser_points.append(spot_center)
        t_fire.append(mmt_state.t)

        # Get time step from firing function
        t_step = channel.fire_function(channel.channel_number, mmt_state, mmt_conf)

        # Update the MMT state
        mmt.update_MMT_state(mmt_conf, mmt_state, t_step)

    return np.array(t_fire), np.array(laser_points)
    
# Simulate sensor
def simulate_sensor_scan(sensor: SimSensor, timing: SimTiming):
    # Check if channels are undefined
    if sensor.has_channels == False:
        return None
    # Check if channels list is still None
    if type(sensor.channels) == type(None):
        return None
    
    # Instantiate output dictionary
    output_dict = {}

    # Loop through all channels and simulate their scan patterns
    for channel in sensor.channels:
        # Run channel sim function
        _, channel_points = simulate_channel_scan(channel, timing, sensor.mmt_config)

        # Store result with channel number tag
        output_dict[channel.channel_number] = channel_points

    return output_dict
    
# Simulate mesh system


# Ray tracing to find intersections in plane

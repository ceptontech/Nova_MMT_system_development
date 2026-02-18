import numpy as np
import datetime
import os
import pickle
import copy

import sensor_elements as sensor
import NovaB2_channel_factory as NovaB2
import NovaB3_channel_factory as NovaB3
import perturbation_tools as prt

from tqdm import tqdm
from openpyxl import load_workbook
import argparse

import matplotlib.pyplot as plt
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Read in the path to the input excel file
parser = argparse.ArgumentParser(description="Run Nova optometric tolerancing analysis.")
parser.add_argument("input_file", help="Path to the input Excel file")
args = parser.parse_args()

# Input spreadsheet location
input_spreadsheet_path = args.input_file

# Load spreadsheet
input_workbook = load_workbook(input_spreadsheet_path, data_only=True)
input_data = input_workbook.active

# Sensor design
sensor_factory = NovaB3

# MMT overscan 
overscan = input_data['K2'].value

# Define OM tolerances 
laser_sigma_x = input_data['G8'].value            # [um]
laser_sigma_z = input_data['G9'].value            # [um]
laser_to_apd_sigma_x = input_data['G10'].value     # [um]
laser_to_apd_sigma_z = input_data['G11'].value     # [um]

# Define OM angular alignment tolerances
OM_pitch_sigma = input_data['G22'].value # [deg]
OM_yaw_sigma = input_data['G23'].value # [deg]

# Define lens tolerances
lens_pitch_z_sigma = input_data['G16'].value     # [um]
lens_pitch_x_sigma = input_data['G15'].value     # [um]
lens_roll_sigma = input_data['G21'].value       # [deg]

# Define lens optical performance tolerances
EFL_sigma = input_data['G17'].value # [um]

# OM shifts -- If used
h_shift_sigma = input_data['G24'].value         # [um] -- From Koito (2/7/2024)
v_shift_sigma = input_data['G25'].value         # [um] -- From Koito (2/7/2024)

# Parallax evalution
run_parallax_str = input_data['K10'].value.lower()
run_parallax_calc = (run_parallax_str == 'y') or (run_parallax_str == 'yes')
parallax_channel = input_data['K11'].value # Center channels have the worst parallax effect
n_parallax_sim = input_data['K15'].value # Number of channels
parallax_distances = np.arange(input_data['K12'].value,input_data['K13'].value,input_data['K14'].value) # [m]

# Calibration accuracy analysis
run_calibration_str = input_data['K18'].value.lower()
run_calibration_calc = (run_calibration_str == 'y') or (run_calibration_str == 'yes')
calibration_distance = input_data['K19'].value # [m]
calibration_channel = input_data['K20'].value
n_calibration_sim = input_data['K21'].value # Number of sensors

# Long distance signal strength analysis
run_long_dist_str = input_data['K24'].value.lower()
run_long_distance_calc = (run_long_dist_str == 'y') or (run_long_dist_str == 'yes')
long_distance = input_data['K25'].value # [m]
long_distance_channel = input_data['K26'].value
n_long_distance_sim = input_data['K27'].value # Number of sensors

# Field of view analysis
run_FOV_str = input_data['K30'].value.lower()
run_FOV_calc = (run_FOV_str == 'y') or (run_FOV_str == 'yes')
fov_distance = input_data['K31'].value # [m]
n_fov_sim = input_data['K32'].value # Number of sensors

# Location for saving results
results_nametag = input_data['K5'].value
results_fldr = input_data['K4'].value

# PARAMETERS

FOV_PARAMETERS = {
    'left': ( (14, (1, -1)), (39, (1, 1)) ),
    'right': ( (11, (-1, -1)), (34, (-1, 1)) ),
    'top': ( (30, (-1, -1)), (27, (1, -1)) ),
    'bottom': ( (23, (-1, 1)), (18, (1, 1)) ),
}
A_X = sensor_factory.HORIZONTAL_LASER_PITCH / 2 * (1 + overscan / 100)
A_Z = sensor_factory.VERTICAL_LASER_PITCH / 2 * (1 + overscan / 100)

# FUNCTION DEFS

def gaussian_sample(mean, sigma):
    return np.random.normal(mean, sigma)

def uniform_sample(center, half_width):
    lower_bound = center - half_width
    upper_bound = center + half_width
    return np.random.uniform(lower_bound, upper_bound)

# Define laser position distributions
def laser_x_distribution():
    distribution_sigma = laser_sigma_x
    return gaussian_sample(0, distribution_sigma) / 1000

def laser_z_distribution():
    distribution_sigma = laser_sigma_z
    return gaussian_sample(0, distribution_sigma) / 1000

# Define APD position distributions
def apd_x_distribution():
    distribution_sigma = np.sqrt(laser_sigma_x**2 + laser_to_apd_sigma_x**2)
    return gaussian_sample(0, distribution_sigma) / 1000

def apd_z_distribution():
    distribution_sigma = np.sqrt(laser_sigma_z**2 + laser_to_apd_sigma_z**2)
    return gaussian_sample(0, distribution_sigma) / 1000

# Define lens pitch distributions
def lens_pitch_x_distribution():
    distribution_sigma = lens_pitch_x_sigma
    return gaussian_sample(0, distribution_sigma) / 1000

def lens_pitch_z_distribution():
    distribution_sigma = lens_pitch_z_sigma
    return gaussian_sample(0, distribution_sigma) / 1000

# Define lens roll distribution
def lens_roll_distribution():
    distribution_sigma = lens_roll_sigma
    return gaussian_sample(0, distribution_sigma)

# Define OM pitch distribution
def OM_pitch_distribution():
    return gaussian_sample(0, OM_pitch_sigma)

# Define OM yaw distribution
def OM_yaw_distribution():
    return gaussian_sample(0, OM_yaw_sigma)

# Define lens EFL distribution
def lens_EFL_distribution():
    return gaussian_sample(0, EFL_sigma) / 1000

# Define OM translational shift relative to lens distribution
def OM_shift_distribution():
    return gaussian_sample(0, h_shift_sigma) / 1000, gaussian_sample(0, v_shift_sigma) / 1000

# Define lens perturbations
def get_lens_perturbations():
    # Sample lens pitch deviations
    lens_pitch_x_dev = lens_pitch_x_distribution()
    lens_pitch_z_dev = lens_pitch_z_distribution()
    # Sample lens roll deviation
    lens_roll_dev = lens_roll_distribution()
    # Convert roll to lens translation
    # Positive roll defined as lens rotated clockwise from OM perspective
    lens_roll_dx = (sensor_factory.LENS_PITCH + lens_pitch_z_dev) * sensor.sind(lens_roll_dev)
    lens_roll_dz = (sensor_factory.LENS_PITCH + lens_pitch_z_dev) * (1 - sensor.cosd(lens_roll_dev))
    # Compute displacements of top lens
    top_lens_dx = (lens_pitch_x_dev + lens_roll_dx) / 2 
    top_lens_dz = (lens_pitch_z_dev + lens_roll_dz) / 2 
    # Compute displacements of bottom lens
    bottom_lens_dx = - top_lens_dx
    bottom_lens_dz = - top_lens_dz

    # Get EFL variation for each lens
    top_lens_efl_delta = lens_EFL_distribution()
    bottom_lens_efl_delta = lens_EFL_distribution()

    # Generate perturbations
    top_lens_laser_perturbations = (
        prt.Perturbation( # Top lens is laser lens
            element_name='laser_lens',
            attribute_name='axis_point',
            value_index=0,
            shift_value=top_lens_dx
        ),
        prt.Perturbation( 
            element_name='laser_lens',
            attribute_name='axis_point',
            value_index=1,
            shift_value=top_lens_dz
        ),
        prt.Perturbation( 
            element_name='laser_lens',
            attribute_name='EFL',
            value_index=None,
            shift_value=top_lens_efl_delta
        ),
        prt.Perturbation( # Bottom lens is APD lens
            element_name='apd_lens',
            attribute_name='axis_point',
            value_index=0,
            shift_value=bottom_lens_dx
        ),
        prt.Perturbation( 
            element_name='apd_lens',
            attribute_name='axis_point',
            value_index=1,
            shift_value=bottom_lens_dz
        ),
        prt.Perturbation( 
            element_name='apd_lens',
            attribute_name='EFL',
            value_index=None,
            shift_value=bottom_lens_efl_delta
        )
    )
    bottom_lens_laser_perturbations = (
        prt.Perturbation( # Top lens is APD lens
            element_name='apd_lens',
            attribute_name='axis_point',
            value_index=0,
            shift_value=top_lens_dx
        ),
        prt.Perturbation( 
            element_name='apd_lens',
            attribute_name='axis_point',
            value_index=1,
            shift_value=top_lens_dz
        ),
        prt.Perturbation( 
            element_name='apd_lens',
            attribute_name='EFL',
            value_index=None,
            shift_value=top_lens_efl_delta
        ),
        prt.Perturbation( # Bottom lens is laser lens
            element_name='laser_lens',
            attribute_name='axis_point',
            value_index=0,
            shift_value=bottom_lens_dx
        ),
        prt.Perturbation( 
            element_name='laser_lens',
            attribute_name='axis_point',
            value_index=1,
            shift_value=bottom_lens_dz
        ),
        prt.Perturbation( 
            element_name='laser_lens',
            attribute_name='EFL',
            value_index=None,
            shift_value=bottom_lens_efl_delta
        )
    )

    return top_lens_laser_perturbations, bottom_lens_laser_perturbations

# Function to generate random perturbations for OM locations
def get_laser_APD_perturbations():
    OM_perturbations = (
        # Laser location
        prt.RandomPerturbation(
            element_name='laser',
            attribute_name='location',
            value_index=0,
            shift_distribution=laser_x_distribution
        ),
        prt.RandomPerturbation(
            element_name='laser',
            attribute_name='location',
            value_index=2,
            shift_distribution=laser_z_distribution
        ),
        # APD location
        prt.RandomPerturbation(
            element_name='apd',
            attribute_name='location',
            value_index=0,
            shift_distribution=apd_x_distribution
        ),
        prt.RandomPerturbation(
            element_name='apd',
            attribute_name='location',
            value_index=2,
            shift_distribution=apd_z_distribution
        ),
    )

    return OM_perturbations

# Function to check for telecentric lens design
def not_telecentric_check(channels):
    if type(channels) is sensor.Channel: # Handle single channel input case
        channels = [channels]

    for channel in channels:
        if not channel.laser_lens.telecentric:
            return True
        if not channel.apd_lens.telecentric:
            return True
        
    return False

# Function to shift the lenses to the compromise focus plane -- Needed for conventional (non-telecentric) lens case
def get_compromise_focus_perturbation(lens_perturbation):
    # Get the average EFL shift between the two lenses
    laser_lens_efl_delta = 0.
    apd_lens_efl_delta = 0.
    for perturbation in lens_perturbation:
        if (perturbation.element_name == 'laser_lens') & (perturbation.attribute_name == 'EFL'):
            laser_lens_efl_delta = perturbation.shift_value
        if (perturbation.element_name == 'apd_lens') & (perturbation.attribute_name == 'EFL'):
            apd_lens_efl_delta = perturbation.shift_value
    average_efl_delta = (laser_lens_efl_delta + apd_lens_efl_delta) / 2

    # Get channel to focus sensor based on average EFL shift
    efl_OM_y_perturbation = prt.OMshift_to_perturbations(0.0, average_efl_delta, 0.0) # Inputs = (dx, dy, dz)

    return efl_OM_y_perturbation

def get_fov(channels, fov_distance):
    fov_distance *= 1000
    fov_ch_dict = {'left': [], 'right': [], 'top': [], 'bottom': []}
    for fov_extreme, channel_list in FOV_PARAMETERS.items():
        for fov_ch, fov_shift in channel_list:
            # Generate the MMT shifts for this point
            shift_x = A_X * fov_shift[0]
            shift_z = A_Z * fov_shift[1]
            # Find the channel for this fov point
            for channel in channels:
                if channel.channel_number == fov_ch:
                    # Shift the channel
                    shifted_channel = prt.MMT_shift(channel, shift_x, shift_z)
                    # Project the beam spot center
                    beam_spot_xyz = shifted_channel.project_laser_center(fov_distance)
                    # Store beam spot location
                    fov_ch_dict[fov_extreme].append((
                        sensor.atand(beam_spot_xyz[0] / fov_distance), # H angle
                        sensor.atand(beam_spot_xyz[2] / fov_distance)  # V angle
                    ))
                    break
            else: # Throw an error if you couldn't find one of the FoV channels
                raise ValueError(f'Could not find channel {fov_ch} in input channel objects.')
            
    # Get the min and max edge coordinates
    left_coords = np.array(fov_ch_dict['left'])[:,0]
    left_edge = (left_coords.min(), left_coords.max())
    right_coords = np.array(fov_ch_dict['right'])[:,0]
    right_edge = (right_coords.min(), right_coords.max())
    top_coords = np.array(fov_ch_dict['top'])[:,1]
    top_edge = (top_coords.min(), top_coords.max())
    bottom_coords = np.array(fov_ch_dict['bottom'])[:,1]
    bottom_edge = (bottom_coords.min(), bottom_coords.max())

    # Compute horizontal and vertical FoVs
    h_fov = right_edge[0] - left_edge[1] # Min right - Max left
    v_fov = top_edge[0] - bottom_edge[1] # Min top - max bottom

    return h_fov, v_fov, (left_edge, right_edge, top_edge, bottom_edge)

# Function to perform a random parallax simulation realization
def compute_parallax_study(sensor_factory, parallax_channel, parallax_distances=np.arange(0.1,1,0.01), N_trials=100):
    # Generate parallax channel object
    p_channel = sensor_factory.make_channel(parallax_channel)

    # Check for telecentric lenses
    not_telecentric = not_telecentric_check(p_channel)

    # Instantiate output
    parallax_results = []

    # Get random perturbations for OM
    om_pert = get_laser_APD_perturbations()

    # Perform the requested number of random trials
    for _ in tqdm(range(N_trials)):
        test_channel = copy.deepcopy(p_channel)

        # Get random perturbations for lens
        top_eye_laser_pert, bottom_eye_laser_pert = get_lens_perturbations()
        if sensor_factory.is_top_eye_laser(p_channel):
            lens_pert = top_eye_laser_pert
        else:
            lens_pert = bottom_eye_laser_pert
        
        # Combine perturbations
        total_pert = lens_pert + om_pert

        # Shift the OM to compromise focus if lens is conventional (not telecentric)
        if not_telecentric:
            efl_focus_perturbation = get_compromise_focus_perturbation(lens_pert)
            test_channel = prt.perturb_channel(test_channel, efl_focus_perturbation)

        # Sample OM pitch and yaw for sensor
        OM_pitch = OM_pitch_distribution()
        OM_yaw = OM_yaw_distribution()
        test_channel = prt.OM_rotation_smallAngle(test_channel, OM_pitch, OM_yaw)

        # Apply perturbations to channel 
        perturbed_channel, perturbation_record = prt.perturb_channels_with_record(test_channel, total_pert)

        # Record collected energy at each distance
        e_collected = []
        for distance in parallax_distances:
            e_collected.append(perturbed_channel.compute_collected_laser_power(distance * 1000))

        # Record iteration results
        parallax_results.append(
            (np.array(e_collected), perturbation_record)
        )

    return parallax_distances, parallax_results


# Function to perform calibration energy simulation
def compute_refl_calibration_worstChannel_study(sensor_factory, calibration_distance, N_trials=100):
    # Generate a nominal sensor
    nom_sensor = sensor_factory.make_sensor_channels()

    # Instantiate output
    calibration_results = []

    # Create random laser/APD perturbation instances
    OM_perts = get_laser_APD_perturbations()

    # Perform the requested number of random trials
    for _ in tqdm(range(N_trials)):
        # Get random perturbations for lens
        top_eye_laser_pert, bottom_eye_laser_pert = get_lens_perturbations()

        # Get channels with perturbed lenses
        perturbed_lens_sensor = prt.perturb_top_bottom_eyes(nom_sensor, sensor_factory.is_top_eye_laser, 
                                                         top_eye_laser_pert, bottom_eye_laser_pert)
        
        # Initialize max values
        refl_error_max = -1 # [%] Real refl error will always be above 0
        worst_channel = -1 
        worst_perturbation = None

        # Loop through channels and store worst case reflectivity error
        for ch in perturbed_lens_sensor:

            # Apply laser/APD perturbations to channel
            perturbed_channel, perturbation_record = prt.perturb_channels_with_record(ch, OM_perts)

            # Compute collected energy and calibration reflectivity error
            e_collected = perturbed_channel.compute_collected_laser_power(calibration_distance * 1000)
            refl_error = (1 / e_collected - 1) * 100 # [%] Reflectivity error caused by energy loss during calibration

            # Record result if this is the worst channel
            if refl_error > refl_error_max:
                refl_error_max = refl_error
                worst_channel = perturbed_channel.channel_number
                if sensor_factory.is_top_eye_laser(perturbed_channel):
                    worst_perturbation = top_eye_laser_pert + perturbation_record
                else:
                    worst_perturbation = bottom_eye_laser_pert + perturbation_record

        if refl_error_max < 0:
            calibration_results.append((0, None, None))
        else:
            calibration_results.append((refl_error_max, worst_channel, worst_perturbation))

    return calibration_results

# Function to perform single channel calibration error simulation
def compute_refl_calibration_oneChannel_study(sensor_factory, calibration_channel, calibration_distance, N_trials=100):
    # Generate a nominal channel
    nom_channel = sensor_factory.make_channel(calibration_channel)

    # Check for telecentric lenses
    not_telecentric = not_telecentric_check(nom_channel)

    # Instantiate output
    calibration_results = []

    # Create random laser/APD perturbation instances
    OM_perts = get_laser_APD_perturbations()

    for _ in tqdm(range(N_trials)):
        # Get random perturbations for lens
        top_eye_laser_pert, bottom_eye_laser_pert = get_lens_perturbations()

        # Get channels with perturbed lenses
        perturbed_lens_channel = prt.perturb_top_bottom_eyes(nom_channel, sensor_factory.is_top_eye_laser, 
                                                         top_eye_laser_pert, bottom_eye_laser_pert)
        
        # Shift the OM to compromise focus if lens is conventional (not telecentric)
        if not_telecentric:
            efl_focus_perturbation = get_compromise_focus_perturbation(top_eye_laser_pert)
            perturbed_lens_channel = prt.perturb_channel(perturbed_lens_channel, efl_focus_perturbation)

        # Sample OM pitch and yaw for sensor
        OM_pitch = OM_pitch_distribution()
        OM_yaw = OM_yaw_distribution()
        perturbed_lens_channel = prt.OM_rotation_smallAngle(perturbed_lens_channel, OM_pitch, OM_yaw)
        
        # Apply laser/APD perturbations to channel
        perturbed_channel, perturbation_record = prt.perturb_channels_with_record(perturbed_lens_channel, OM_perts)

        # Compute the power collected, reflectivity calibration error, and laser beam spot center
        e_collected = perturbed_channel.compute_collected_laser_power(calibration_distance * 1000)
        if e_collected == 0:
            refl_error = 10000.
        else:
            refl_error = (1 / e_collected - 1) * 100 # [%] Reflectivity error caused by energy loss during calibration
        laser_spot_center = perturbed_channel.project_laser_center(calibration_distance * 1000)
        apd_spots = np.row_stack(perturbed_channel.project_apd_boundary_points(calibration_distance * 1000, n_points=16))

        # Find the difference between the laser spot location and the centroid of the APD boundary
        laser_apd_diff_x = laser_spot_center[0] - apd_spots[:,0].mean()
        laser_apd_diff_z = laser_spot_center[2] - apd_spots[:,2].mean()

        # Append result
        if sensor_factory.is_top_eye_laser(perturbed_channel):
            perturbation_record = top_eye_laser_pert + perturbation_record
        else:
            perturbation_record = bottom_eye_laser_pert + perturbation_record
        calibration_results.append((
            refl_error,
            (laser_apd_diff_x, laser_apd_diff_z),
            perturbation_record,
            (OM_pitch, OM_yaw)
        ))

    return tuple(calibration_results)

# Function to perform single channel long distance sense simulation
def compute_long_distance_oneChannel_study(sensor_factory, long_distance_channel, long_distance, N_trials=100):
    # Generate a nominal channel
    nom_channel = sensor_factory.make_channel(long_distance_channel)

    # Check for telecentric lenses
    not_telecentric = not_telecentric_check(nom_channel)

    # Instantiate output
    long_distance_results = []

    # Create random laser/APD perturbation instances
    OM_perts = get_laser_APD_perturbations()

    for _ in tqdm(range(N_trials)):
        # Get random perturbations for lens
        top_eye_laser_pert, bottom_eye_laser_pert = get_lens_perturbations()

        # Get channels with perturbed lenses
        perturbed_lens_channel = prt.perturb_top_bottom_eyes(nom_channel, sensor_factory.is_top_eye_laser, 
                                                         top_eye_laser_pert, bottom_eye_laser_pert)
        
        # Shift the OM to compromise focus if lens is conventional (not telecentric)
        if not_telecentric:
            efl_focus_perturbation = get_compromise_focus_perturbation(top_eye_laser_pert)
            perturbed_lens_channel = prt.perturb_channel(perturbed_lens_channel, efl_focus_perturbation)

        # Sample OM pitch and yaw for sensor
        OM_pitch = OM_pitch_distribution()
        OM_yaw = OM_yaw_distribution()
        perturbed_lens_channel = prt.OM_rotation_smallAngle(perturbed_lens_channel, OM_pitch, OM_yaw)
        
        # Apply laser/APD perturbations to channel
        perturbed_channel, perturbation_record = prt.perturb_channels_with_record(perturbed_lens_channel, OM_perts)

        # Compute the power collected, reflectivity calibration error, and laser beam spot center
        e_collected = perturbed_channel.compute_collected_laser_power(long_distance * 1000)
        
        laser_spot_center = perturbed_channel.project_laser_center(long_distance * 1000)
        apd_spots = np.row_stack(perturbed_channel.project_apd_boundary_points(long_distance * 1000, n_points=16))

        # Find the difference between the laser spot location and the centroid of the APD boundary
        laser_apd_diff_x = laser_spot_center[0] - apd_spots[:,0].mean()
        laser_apd_diff_z = laser_spot_center[2] - apd_spots[:,2].mean()

        # Append result
        if sensor_factory.is_top_eye_laser(perturbed_channel):
            perturbation_record = top_eye_laser_pert + perturbation_record
        else:
            perturbation_record = bottom_eye_laser_pert + perturbation_record
        long_distance_results.append((
            e_collected,
            (laser_apd_diff_x, laser_apd_diff_z),
            perturbation_record,
            (OM_pitch, OM_yaw)
        ))

    return tuple(long_distance_results)

# New FoV study function
def compute_fov_study(sensor_factory, fov_distance, N_trials=100):
    # Generate nominal channels
    nom_channels = []
    for _, ch_list in FOV_PARAMETERS.items():
        for ch, _ in ch_list:
            nom_channels.append(sensor_factory.make_channel(ch))
    nom_channels = tuple(nom_channels)

    # Check for telecentric lenses
    not_telecentric = not_telecentric_check(nom_channels)

    # Instantiate output
    fov_results = []

    # Create random laser/APD perturbation instances
    OM_perts = get_laser_APD_perturbations() # Defines random (dx, dz) that will be applied to each laser/apd

    # Perform requested number of sims
    for _ in tqdm(range(N_trials)):
        # Get lens perturbations
        top_eye_laser_pert, bottom_eye_laser_pert = get_lens_perturbations()

        # Get channels with lens perturbations applied
        perturbed_lens_channels = prt.perturb_top_bottom_eyes(nom_channels, sensor_factory.is_top_eye_laser, 
                                                         top_eye_laser_pert, bottom_eye_laser_pert) # Moves lens according to lens pitch and roll

        # Apply random OM perturbations of laser/APD locations
        random_OM_channels = prt.perturb_channels_with_record(perturbed_lens_channels, OM_perts) # Output is ((perturbed_channel, perturbation_tuple))

        if not_telecentric:
            efl_focus_perturbation = get_compromise_focus_perturbation(top_eye_laser_pert)

        # Sample OM pitch and yaw for sensor
        OM_pitch = OM_pitch_distribution()
        OM_yaw = OM_yaw_distribution()

        # Loop through all channels to apply the final perturbations
        perturbation_dict = {} # Make a dictionary to hold a record of all the perturbations experienced by channel
        fov_channels = []
        for ch, pert_record in random_OM_channels:
            # Add pitch and yaw perturbations
            ch = prt.OM_rotation_smallAngle(ch, OM_pitch, OM_yaw)
            # Add OM shift based on EFL variation if required
            if not_telecentric:
                ch = prt.perturb_channel(ch, efl_focus_perturbation)
            # Store channels
            fov_channels.append(ch)
            # Record the random perturbations
            perturbation_dict[ch.channel_number] = pert_record

        # Apply full OM shift
        h_OM_shift, v_OM_shift = OM_shift_distribution()
        fov_channels = prt.MMT_shift(fov_channels, h_OM_shift, v_OM_shift)

        # Calculate the FoV and FoV shifts
        h_fov, v_fov, fov_edges = get_fov(fov_channels, fov_distance)

        # Save result
        fov_results.append(((h_fov, v_fov), fov_edges, (h_OM_shift, v_OM_shift, OM_pitch, OM_yaw), perturbation_dict))

    return fov_results

def create_subdirectory(parent_dir, sub_dir):
    # Construct the full path to the subdirectory
    sub_dir_path = os.path.join(parent_dir, sub_dir)

    # Check if the subdirectory already exists
    if not os.path.exists(sub_dir_path):
        # Create the subdirectory
        os.makedirs(sub_dir_path)

# Processes

if __name__ == '__main__':

    # Record tolerance parameters
    tolerances = {
        'laser_sigma_x': laser_sigma_x,
        'laser_sigma_z': laser_sigma_z,
        'laser_to_apd_sigma_x': laser_to_apd_sigma_x,
        'laser_to_apd_sigma_z': laser_to_apd_sigma_z,
        'lens_pitch_z_sigma': lens_pitch_z_sigma,
        'lens_pitch_x_sigma': lens_pitch_x_sigma,
        'lens_roll_sigma': lens_roll_sigma,
        'lens_EFL_sigma': EFL_sigma,
        'OM_pitch_sigma': OM_pitch_sigma,
        'OM_yaw_sigma': OM_yaw_sigma,
        'OM_shift_sigma_x': h_shift_sigma,
        'OM_shift_sigma_z': v_shift_sigma,
    }

    #############################################################################
    # Parallax analysis
    if run_parallax_calc:
        print('Running parallax analysis')
        distances, parallax_results = compute_parallax_study(sensor_factory, parallax_channel, parallax_distances, N_trials=n_parallax_sim)

        # Save results
        sim_parameters = {
            'distances': distances,
            'channel': parallax_channel,
            'N_trials': n_parallax_sim,
        }
        data_to_save = {
            'tolerances': tolerances,
            'sim_parameters': sim_parameters,
            'results': parallax_results,
        }

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        if results_nametag: 
            if results_nametag[-1] != '_': results_nametag += '_'
        create_subdirectory(results_fldr, 'Parallax_distance')
        parallax_save_path = os.path.join(results_fldr, 'Parallax_distance', results_nametag + timestamp + '.pkl')

        with open(parallax_save_path, 'wb') as file:
            pickle.dump(data_to_save, file)

        print('Parallax analysis complete!')

    #############################################################################
    # Reflectivity calibration analysis
    if run_calibration_calc:
        print('Running reflectivity calibration analysis')
        calibration_results = compute_refl_calibration_oneChannel_study(sensor_factory, calibration_channel, calibration_distance, N_trials=n_calibration_sim)

        # Save results
        sim_parameters = {
            'distance': calibration_distance,
            'channel': calibration_channel,
            'N_trials': n_calibration_sim,
        }
        data_to_save = {
            'tolerances': tolerances,
            'sim_parameters': sim_parameters,
            'results': calibration_results,
        }

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        if results_nametag: 
            if results_nametag[-1] != '_': results_nametag += '_'
        create_subdirectory(results_fldr, 'Reflectivity_calibration')
        calibration_save_path = os.path.join(results_fldr, 'Reflectivity_calibration', results_nametag + timestamp + '.pkl')

        with open(calibration_save_path, 'wb') as file:
            pickle.dump(data_to_save, file)

        print('Reflectivity calibration analysis completed!')

    #############################################################################
    # Long distance analysis
    if run_long_distance_calc:
        print('Running long distance analysis')
        long_distance_results = compute_long_distance_oneChannel_study(sensor_factory, long_distance_channel, long_distance, N_trials=n_long_distance_sim)

        # Save results
        sim_parameters = {
            'distance': long_distance,
            'channel': long_distance_channel,
            'N_trials': n_long_distance_sim,
        }
        data_to_save = {
            'tolerances': tolerances,
            'sim_parameters': sim_parameters,
            'results': long_distance_results,
        }

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        if results_nametag: 
            if results_nametag[-1] != '_': results_nametag += '_'
        create_subdirectory(results_fldr, 'Long_distance')
        long_distance_save_path = os.path.join(results_fldr, 'Long_distance', results_nametag + timestamp + '.pkl')

        with open(long_distance_save_path, 'wb') as file:
            pickle.dump(data_to_save, file)

        print('Long distance analysis complete!')

    #############################################################################
    # FoV variation analysis
    if run_FOV_calc:
        print('Running FoV analysis')
        fov_results = compute_fov_study(sensor_factory, fov_distance, N_trials=n_fov_sim)

        # Save results
        sim_parameters = {
            'distance': fov_distance,
            'fov_parameters': FOV_PARAMETERS,
            'scan_amplitudes': (A_X, A_Z),
            'overscan': overscan,
            'N_trials': n_fov_sim,
        }
        data_to_save = {
            'tolerances': tolerances,
            'sim_parameters': sim_parameters,
            'results': fov_results,
        }

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        if results_nametag: 
            if results_nametag[-1] != '_': results_nametag += '_'
        create_subdirectory(results_fldr, 'FOV_variation')
        fov_save_path = os.path.join(results_fldr, 'FOV_variation', results_nametag + timestamp + '.pkl')

        print('Saving data...')
        with open(fov_save_path, 'wb') as file:
            pickle.dump(data_to_save, file)
        print('FoV complete!')




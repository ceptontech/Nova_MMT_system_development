import numpy as np
import copy

import sensor_elements as sensor

from typing import Union, Callable
from dataclasses import dataclass, field

# CLASS DEFS

@dataclass
class Perturbation:
    element_name: str                       # Part of channel to perturb [laser, apd, laser_lens, apd_lens]
    attribute_name: str                     # Attribute to perturb [location, exit_y, etc...]
    value_index: Union[int, None] = None    # Index of attribute: None = single value, int = index to perturb
    shift_value: float = 0.0                # Amount to perturb attribute by


@dataclass
class RandomPerturbation:
    element_name: str
    attribute_name: str
    shift_distribution: Callable                                    # Function defining random distribution of perturbation
    value_index: Union[int, None] = None
    shift_args: Union[tuple, list] = field(default_factory=list)    # Any arguments required by the perturbation
    shift_kwargs: dict = field(default_factory=dict)                # Any keyword arguments required by the perturbation
    last_value: float = None                                        # Value of last random sampling (=None if before first sampling)

# FUNCTION DEFS
    
def sind(angles):
    return np.sin(np.deg2rad(angles))

def cosd(angles):
    return np.cos(np.deg2rad(angles))
    
def sample_random_perturbation(perturbation: RandomPerturbation) -> float:
    perturbation.last_value = perturbation.shift_distribution(*perturbation.shift_args, **perturbation.shift_kwargs)
    return perturbation.last_value


def record_random_perturbation(random_perturbation: RandomPerturbation) -> Perturbation:
    perturbation_record = Perturbation(
        element_name = random_perturbation.element_name,
        attribute_name = random_perturbation.attribute_name,
        value_index = random_perturbation.value_index,
        shift_value = random_perturbation.last_value
    )
    return perturbation_record


def record_perturbation(perturbation: Union[RandomPerturbation, Perturbation]) -> Perturbation:

    if type(perturbation) is RandomPerturbation: # Handle random perturbation case
        return record_random_perturbation(perturbation)
    else: # Handle set perturbation case
        return copy.deepcopy(perturbation)


def record_perturbations(perturbations: Union[RandomPerturbation, Perturbation, tuple, list]):

    if type(perturbations) is Union[RandomPerturbation, Perturbation]: # Handle single perturbation case
        return record_perturbation(perturbations)
    else: # Handle multiple perturbation case
        perturbation_record_list = []
        for perturbation in perturbations:
            perturbation_record_list.append(record_perturbation(perturbation))
        return tuple(perturbation_record_list)


def apply_perturbation(channel: sensor.Channel, perturbation: Union[Perturbation, RandomPerturbation]) -> None:
    # Evaluate the shifted value to apply
    if type(perturbation) is RandomPerturbation:
        shift_value = sample_random_perturbation(perturbation)
    else:
        shift_value = perturbation.shift_value

    # Select the element of the channel to be perturbed
    element_to_perturb = getattr(channel, perturbation.element_name)

    if perturbation.value_index is None: # Handle single value attributes
        setattr(
            element_to_perturb, 
            perturbation.attribute_name, 
            getattr(element_to_perturb, perturbation.attribute_name) + shift_value
            )
    else: # Handle attributes with multiple values
        attribute_to_perturb = getattr(element_to_perturb, perturbation.attribute_name)
        attribute_to_perturb[perturbation.value_index] += shift_value
        setattr(element_to_perturb, perturbation.attribute_name, attribute_to_perturb)

    pass


def perturb_channel(channel: sensor.Channel, perturbations: Union[Perturbation, tuple, list]) -> sensor.Channel:
    # Make a copy of the input channel to perturb
    perturbed_channel = copy.deepcopy(channel)

    if type(perturbations) is Perturbation: # Handle single perturbations
        apply_perturbation(perturbed_channel, perturbations)
    else: # Handle multiple perturbations
        for perturbation in perturbations:
            apply_perturbation(perturbed_channel, perturbation)

    return perturbed_channel


def perturb_channels_with_record(channels: Union[sensor.Channel, tuple, list], 
                                 perturbations: Union[Perturbation, RandomPerturbation, tuple, list]
                                 ):
    
    if type(channels) is sensor.Channel: # Handle single channel case
        perturbed_channel = perturb_channel(channels, perturbations)
        perturbation_record = record_perturbations(perturbations)
        return perturbed_channel, perturbation_record
    
    else: # Handle multiple channel case
        perturbation_result_list = []
        for channel in channels:
            perturbed_channel = perturb_channel(channel, perturbations)
            perturbation_record = record_perturbations(perturbations)
            perturbation_result_list.append((perturbed_channel, perturbation_record))
        return tuple(perturbation_result_list)


def perturb_top_bottom_eyes(channels: Union[sensor.Channel, tuple, list], 
                                top_eye_check: Callable,
                                top_eye_perturbations: Union[Perturbation, RandomPerturbation, tuple, list],
                                bottom_eye_perturbations: Union[Perturbation, RandomPerturbation, tuple, list]
                                ):
    
    if type(channels) is sensor.Channel: # Handle single channel case
        if top_eye_check(channels): # Top eye case
            return perturb_channel(channels, top_eye_perturbations)
        else: # Bottom eye case
            return perturb_channel(channels, bottom_eye_perturbations)

    else: # Handle multiple channel case
        perturbation_result_list = []
        for channel in channels:
            if top_eye_check(channel): # Top eye case
                perturbation_result_list.append(perturb_channel(channel, top_eye_perturbations))
            else: # Bottom eye case
                perturbation_result_list.append(perturb_channel(channel, bottom_eye_perturbations))
        return tuple(perturbation_result_list)


def OMshift_to_perturbations(dx, dy, dz):
    # Instantiate list of perturbations to shift entire OM
    OMshift_perturbations = []
    # Move laser
    if dx != 0.0:
        OMshift_perturbations.append(
            Perturbation(
                element_name = 'laser',
                attribute_name = 'location',
                value_index = 0,
                shift_value = dx
            )
        )
    if dy != 0.0:
        OMshift_perturbations.append(
            Perturbation(
                element_name = 'laser',
                attribute_name = 'location',
                value_index = 1,
                shift_value = dy
            )
        )
    if dz != 0.0:
        OMshift_perturbations.append(
            Perturbation(
                element_name = 'laser',
                attribute_name = 'location',
                value_index = 2,
                shift_value = dz
            )
        )
    # Move APDs
    for perturbation in OMshift_perturbations.copy():
        apd_perturbation = copy.deepcopy(perturbation)
        apd_perturbation.element_name = 'apd'
        OMshift_perturbations.append(apd_perturbation)

    return tuple(OMshift_perturbations)


def MMT_shift(channels: Union[sensor.Channel, tuple, list], dx, dz):
    # Get perturbations for OM movement
    perturbations = OMshift_to_perturbations(dx, 0.0, dz)

    if type(channels) is sensor.Channel: # Handle MMT of a single channel
        perturbed_channel = perturb_channel(channels, perturbations)
        return perturbed_channel
    else: # Handle multiple channels
        perturbed_channel_list = []
        for channel in channels:
            perturbed_channel = perturb_channel(channel, perturbations)
            perturbed_channel_list.append(perturbed_channel)
        return tuple(perturbed_channel_list)
    
# Function to shift laser/APD positions based on 
def OM_rotation_smallAngle(channels: Union[sensor.Channel, tuple, list], pitch, yaw):

    # Helper function to compute linear shifts based on rotation and in-plane distance from origin
    def calc_linear_shift(angle, in_plane_dist):
        d_perp = in_plane_dist * sind(angle)
        d_para = in_plane_dist * (cosd(angle) - 1)
        return d_perp, d_para

    # Turn the channels input into an iterable if it is just a single channel
    if type(channels) is sensor.Channel:
        channels = [channels]

    # Loop through channels 
    perturbed_channels = []

    for channel in channels:
        # Extract apd and laser
        apd = channel.apd
        laser = channel.laser

        # Get laser shifts
        laser_pitch_dy, laser_pitch_dz = calc_linear_shift(pitch, laser.location[2])
        laser_yaw_dy, laser_yaw_dx = calc_linear_shift(yaw, laser.location[0])

        # Get APD shifts
        apd_pitch_dy, apd_pitch_dz = calc_linear_shift(pitch, apd.location[2])
        apd_yaw_dy, apd_yaw_dx = calc_linear_shift(yaw, apd.location[0])

        # Make perturbations
        laser_perturbations = (
            Perturbation(
                element_name = 'laser',
                attribute_name = 'location',
                value_index = 0,
                shift_value = laser_yaw_dx,
            ),
            Perturbation(
                element_name = 'laser',
                attribute_name = 'location',
                value_index = 1,
                shift_value = laser_pitch_dy + laser_yaw_dy,
            ),
            Perturbation(
                element_name = 'laser',
                attribute_name = 'location',
                value_index = 2,
                shift_value = laser_pitch_dz,
            ),
        )
        apd_perturbations = (
            Perturbation(
                element_name = 'apd',
                attribute_name = 'location',
                value_index = 0,
                shift_value = apd_yaw_dx,
            ),
            Perturbation(
                element_name = 'apd',
                attribute_name = 'location',
                value_index = 1,
                shift_value = apd_pitch_dy + apd_yaw_dy,
            ),
            Perturbation(
                element_name = 'apd',
                attribute_name = 'location',
                value_index = 2,
                shift_value = apd_pitch_dz,
            ),
        )

        # Apply perturbations to channel
        perturbed_channels.append(perturb_channel(channel, laser_perturbations + apd_perturbations))

    if len(perturbed_channels) == 1: # Handle single channel case
        return perturbed_channels[0]
    
    return perturbed_channels



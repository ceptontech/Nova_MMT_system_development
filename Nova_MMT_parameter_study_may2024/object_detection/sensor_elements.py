import numpy as np

import matplotlib.path as mpath

from dataclasses import dataclass
from typing import ClassVar, Callable

import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.colors import LinearSegmentedColormap
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# UNIVERSAL FUNCS

def sind(angles):
    return np.sin(np.deg2rad(angles))

def cosd(angles):
    return np.cos(np.deg2rad(angles))

def tand(angles):
    return np.tan(np.deg2rad(angles))

def atand(tan_vals):
    return np.rad2deg(np.arctan(tan_vals))

def atand2(z, x):
    return np.rad2deg(np.arctan2(z, x))

# Function to compute image space angles relative to lens optical axis
def calc_image_angles(image_pt, lens_pt):
    # Compute vector to lens pupil
    dx = image_pt[0] - lens_pt[0]
    dy = image_pt[1] - lens_pt[1]
    dz = image_pt[2] - lens_pt[2]

    # Get the polar radius in image plane 
    dr = np.sqrt(dx**2 + dz**2)

    # Get the inclination angle relative to optical axis
    phi_oa = np.abs(atand(dr / dy))

    # Get polar angle of image vector
    theta_image = atand2(dz, dx)

    return phi_oa, theta_image

# Function to convert image angles into field angles
def image_to_field_angles(phi_oa, theta_image, distortion_coefs=np.array((1,0))):
    # Find inclination angle after lens distortion
    phi_field = np.polyval(distortion_coefs, phi_oa)

    # Rotate the polar angle by 180 degrees
    theta_field = (theta_image + 180) % 360

    return phi_field, theta_field

# Function to compute field angles from image space coordinates
def calc_field_angles(image_pt, lens_pt, distortion_coefs=np.array((1,0)), telecentric=False, EFL=None):
    # Use EFL for telecentric lenses
    if telecentric:
        new_y = lens_pt[1] - EFL
        image_pt = (image_pt[0], new_y, image_pt[2])
    # Calculate the image angles
    phi_oa, theta_image = calc_image_angles(image_pt, lens_pt)
    # Return the conversion to field angles
    return image_to_field_angles(phi_oa, theta_image, distortion_coefs)

# Function to convert field angles to position vector on a distant screen
def screen_intersection_vector(phi_field, theta_field, distance):
    # Convert the inclination angle relative to the optical axis to a polar radius
    dr = distance * tand(phi_field)

    # Compute the x-z plane coordinates of the vector
    dx = dr * cosd(theta_field)
    dz = dr * sind(theta_field)

    return np.array((dx, distance, dz))

# Function to find the intersection of the beam with an arbitrary 3D plane
def plane_intersection_vector(phi_field, theta_field, launch_pt, plane_point, plane_normal):
    # Find the vector defining the direction of the ray
    dy = 1
    dx = dy * cosd(theta_field)
    dz = dy * sind(theta_field)
    v_laser = np.array((dx, dy, dz))

    pass

# Define a null beam model
x_ang_null = np.arange(-0.2,0.2001,0.004)
z_ang_null = x_ang_null.copy()


# CLASS DEFS

@dataclass
class Lens:
    axis_point: np.ndarray = np.array((0, 0)) # Point (x, z) defining intersection of optical axis with origin x,z plane
    entrance_y: float = 0.0 # Axial location of entrance pupil along optical axis
    exit_y: float = 0.0 # Axial location of exit pupil along optical axis
    EFL: float = 10.0 # Effective focal length of lens
    distortion_coefs: np.ndarray = np.array((1, 0)) # Polynomial coefficients for distortion model
    telecentric: bool = False # Flag to set if the lens is image-space telecentric or not (conventional)

    def __repr__(self):
        attrs = [f"{name}={value}" for name, value in self.__dict__.items()]
        return f"{self.__class__.__name__}(\n  " + ",\n  ".join(attrs) + "\n)"

@dataclass
class Laser:
    location: np.ndarray = np.array((0, 0, 0)) # 3D location of laser

    def __repr__(self):
        attrs = [f"{name}={value}" for name, value in self.__dict__.items()]
        return f"{self.__class__.__name__}(\n  " + ",\n  ".join(attrs) + "\n)"

@dataclass
class APD:
    location: np.ndarray = np.array((0, 0, 0)) # 3D location of APD
    radius: float = 0.250 # Radius of APD

    def __repr__(self):
        attrs = [f"{name}={value}" for name, value in self.__dict__.items()]
        return f"{self.__class__.__name__}(\n  " + ",\n  ".join(attrs) + "\n)"

class Channel:

    def __init__(self,
                 laser: Laser,
                 apd: APD,
                 laser_lens: Lens,
                 apd_lens: Lens,
                 beam_spot_model: Callable, 
                 channel_number: int=0,
                 ) -> None:
        
        # Unpack inputs
        self.channel_number = channel_number
        self.laser = laser
        self.laser_lens = laser_lens
        self.apd = apd
        self.apd_lens = apd_lens
        self.beam_spot_model = beam_spot_model
        pass

    def __repr__(self):
        attrs = [f"{name}={value}" for name, value in self.__dict__.items()]
        return f"{self.__class__.__name__}(\n  " + ",\n  ".join(attrs) + "\n)"

    # Method to return APD boundary points
    def apd_boundary_points(self, n_points=8):
        angle_step = 360 / n_points

        # Generate a list of boundary points equally spaced around APD edge
        boundary_points = []
        angle = 0
        for _ in range(n_points):
            boundary_points.append((
                self.apd.location[0] + self.apd.radius * cosd(angle),
                self.apd.location[1],
                self.apd.location[2] + self.apd.radius * sind(angle),
            ))

            angle += angle_step

        return boundary_points
    
    # Laser lens points
    @property
    def laser_lens_exit_pupil(self):
        lens_pt = (
            self.laser_lens.axis_point[0],
            self.laser_lens.exit_y,
            self.laser_lens.axis_point[1],
        )
        return np.array(lens_pt)
    
    @property
    def laser_lens_entrance_pupil(self):
        lens_pt = (
            self.laser_lens.axis_point[0],
            self.laser_lens.entrance_y,
            self.laser_lens.axis_point[1],
        )
        return np.array(lens_pt)
    
    # APD lens points
    @property
    def apd_lens_exit_pupil(self):
        lens_pt = (
            self.apd_lens.axis_point[0],
            self.apd_lens.exit_y,
            self.apd_lens.axis_point[1],
        )
        return np.array(lens_pt)
    
    @property
    def apd_lens_entrance_pupil(self):
        lens_pt = (
            self.apd_lens.axis_point[0],
            self.apd_lens.entrance_y,
            self.apd_lens.axis_point[1],
        )
        return np.array(lens_pt)
    
    # Method to project laser center
    def project_laser_center(self, screen_y_coordinate):
        # Calculate field angle of laser
        phi_field, theta_field = calc_field_angles(
            self.laser.location,
            self.laser_lens_exit_pupil,
            self.laser_lens.distortion_coefs,
            telecentric = self.laser_lens.telecentric,
            EFL = self.laser_lens.EFL
        )

        # Find the projection distance and projected vector
        projection_distance = screen_y_coordinate - self.laser_lens.entrance_y
        vector_to_screen = screen_intersection_vector(phi_field, theta_field, projection_distance)

        # Add vector to laser lens entrance pupil
        return self.laser_lens_entrance_pupil + vector_to_screen


    # Method to project laser beam
    def project_laser_beam(self, screen_y_coordinate):
        # Project laser beam
        laser_center = self.project_laser_center(screen_y_coordinate)

        # Get beam data
        beam_data = self.beam_spot_model(self, screen_y_coordinate)
        beam_x_ang = beam_data[0]
        beam_z_ang = beam_data[1]
        beam = beam_data[2]

        # Map beam angular coordinates to screen spatial coordinates
        beam_x = screen_y_coordinate * tand(beam_x_ang) + laser_center[0]
        beam_z = screen_y_coordinate * tand(beam_z_ang) + laser_center[2]

        return beam_x, beam_z, beam


    # Method to project APD boundary points
    def project_apd_boundary_points(self, screen_y_coordinate, n_points=8):
        # Get list of boundary points
        apd_boundary_points = self.apd_boundary_points(n_points)

        # Loop through boundary points and project them onto the screen
        apd_boundary_points_on_screen = []
        projection_distance = screen_y_coordinate - self.apd_lens.entrance_y
        for apd_pt in apd_boundary_points:
            phi_field, theta_field = calc_field_angles(
                apd_pt,
                self.apd_lens_exit_pupil,
                self.apd_lens.distortion_coefs,
                telecentric = self.apd_lens.telecentric,
                EFL = self.apd_lens.EFL
            )

            # Project to screen
            vector_to_screen = screen_intersection_vector(phi_field, theta_field, projection_distance)
            apd_boundary_points_on_screen.append(self.apd_lens_entrance_pupil + vector_to_screen)

        return apd_boundary_points_on_screen
    
    def compute_collected_laser_power(self, screen_y_coordinate, n_boundary_points=32, show=False):
        # Project APD boundary points
        boundary_array = np.array([(pt[0], pt[2]) for pt in self.project_apd_boundary_points(screen_y_coordinate, n_points=n_boundary_points)])
        
        # Project laser spot 
        beam_x, beam_z, beam = self.project_laser_beam(screen_y_coordinate)
        beam /= beam.sum() # Normalize beam intensity for unity integral value

        # Create a path object representing the boundary defined by the boundary points
        boundary_path = mpath.Path(boundary_array)

        # Create a mask from the boundary
        XX, ZZ = np.meshgrid(beam_x, beam_z)
        beam_points = np.vstack((XX.flatten(), ZZ.flatten())).T
        mask_collected = boundary_path.contains_points(beam_points).reshape(XX.shape)

        # Apply the mask to the laser beam spot
        collected_energy = np.where(mask_collected, beam, 0).sum()

        # Plot beam collection if requested
        if show:
            laser_spot_center = self.project_laser_center(screen_y_coordinate)

            fig = plt.figure(figsize=(4,4), dpi=300)
            ax = fig.add_subplot(111)

            ax.plot(laser_spot_center[0] / 1e3, laser_spot_center[2] / 1e3, 'sc', markersize=2, zorder=6)

            for boundary_spot in self.project_apd_boundary_points(screen_y_coordinate, n_points=n_boundary_points):
                ax.plot(boundary_spot[0] / 1e3, boundary_spot[2] / 1e3, 'ob', markersize=3, zorder=5)

            # Define the white-to-red colormap
            colors = [(1, 1, 1), (1, 0, 0)]  # White to red
            n_bins = 100  # Number of bins in the colormap
            wtr = LinearSegmentedColormap.from_list("white_to_red", colors, N=n_bins)

            ax.pcolor(beam_x / 1e3, beam_z / 1e3, np.where(mask_collected, beam, np.nan), cmap='binary', vmin=np.min(beam), vmax=np.max(beam), zorder=4)
            ax.pcolor(beam_x / 1e3, beam_z / 1e3, beam, cmap=wtr, vmin=np.min(beam), vmax=np.max(beam), zorder=3)

            apd_dx = np.max(boundary_array[:,0]) - np.min(boundary_array[:,0])
            apd_dz = np.max(boundary_array[:,1]) - np.min(boundary_array[:,1])

            ax.set_aspect(1)
            margin_scale = 0.2
            ax.set_xlim(
                (np.min(boundary_array[:,0]) - margin_scale*apd_dx) / 1e3,
                (np.max(boundary_array[:,0]) + margin_scale*apd_dx) / 1e3
            )
            ax.set_ylim(
                (np.min(boundary_array[:,1]) - margin_scale*apd_dz) / 1e3,
                (np.max(boundary_array[:,1]) + margin_scale*apd_dz) / 1e3
            )

            ax.set_xlabel('x [m]')
            ax.set_ylabel('z [m]')

            ax.set_title(f'CH{self.channel_number}; Distance = {screen_y_coordinate / 1e3:.2f} m; {collected_energy * 100:.1f}% collected')

            plt.show()

        return collected_energy


# FUNCTION DEFS
    






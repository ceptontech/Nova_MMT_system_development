import numpy as np
import os
import pickle
import scipy.stats as st
import argparse

import sensor_elements as sensor
import NovaB2_channel_factory as NovaB2
import NovaB3_channel_factory as NovaB3
import perturbation_tools as prt

import matplotlib.pyplot as plt
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Assume sensor design type is NovaB3
sensor_factory = NovaB3

# Reflectivity error reporting levels
distance_loss_levels = (1, 5, 10, 20) # [%]

# Limit maximum number of points for KDE calculation
n_kde_max = 10000

# FUNCTION DEFS

def load_results(data_path):
    with open(data_path, 'rb') as file:
        loaded_data = pickle.load(file)

    return loaded_data['tolerances'], loaded_data['sim_parameters'], loaded_data['results']


def extract_refl_errors_and_relative_points(results):
    distance_loss = []
    relative_laser_points = []

    for res in results:
        e_collected = res[0]
        distance_loss.append(1 - np.sqrt(e_collected))
        relative_laser_points.append(res[1])

    return np.array(distance_loss), np.array(relative_laser_points)

def get_apd_boundaries(sensor_factory, sim_params, n_points=72):
    # Get nominal channel
    nom_channel = sensor_factory.make_channel(sim_params['channel'])

    # Project APD boundaries to calibration distance
    apd_bnd_pts = nom_channel.project_apd_boundary_points(sim_params['distance'] * 1000, n_points=n_points)
    apd_bnd_pts = np.array(apd_bnd_pts)

    # Find centroid of APD boundary
    apd_bnd_cent_x = apd_bnd_pts[:,0].mean()
    apd_bnd_cent_z = apd_bnd_pts[:,2].mean()

    # Append first point as additional last point to close the boundary
    apd_bnd_x = np.append(apd_bnd_pts[:,0], apd_bnd_pts[0,0]) - apd_bnd_cent_x
    apd_bnd_z = np.append(apd_bnd_pts[:,2], apd_bnd_pts[0,2]) - apd_bnd_cent_z

    return np.column_stack((apd_bnd_x, apd_bnd_z))

def get_grid_points(apd_bnd_pts):
    grid_margin = 0.1
    n_points = 250

    dx = (apd_bnd_pts[:,0].max() - apd_bnd_pts[:,0].min())
    x_min = apd_bnd_pts[:,0].min() - grid_margin * dx
    x_max = apd_bnd_pts[:,0].max() + grid_margin * dx

    dz = (apd_bnd_pts[:,1].max() - apd_bnd_pts[:,1].min())
    z_min = apd_bnd_pts[:,1].min() - grid_margin * dz
    z_max = apd_bnd_pts[:,1].max() + grid_margin * dz

    return np.mgrid[x_min:x_max:n_points*1j, z_min:z_max:n_points*1j]


# PROCESSES

if __name__ == '__main__':

    # Read in the path to the input excel file
    parser = argparse.ArgumentParser(description="Process a LONG DISTANCE SENSE results file.")
    parser.add_argument("results_file", help="Path to the results file")
    parser.add_argument("-n", "--name", help="Sensor name", default=None)
    parser.add_argument("-w", "--n_worst_points", help="Number of worst laser beam centers to show", default=25)
    parser.add_argument("-l", "--n_levels", help="Number of contour levels for distribution plot", default=10)

    args = parser.parse_args()

    # Extract data path
    data_path = args.results_file
    sensor_name = args.name
    if not sensor_name:
        sensor_name = os.path.basename(data_path)[:6]

    # Extract other parameters
    # Define the number of farthest points to plot
    N_farthest = int(args.n_worst_points)
    # Number of levels for contour plot
    n_contour_levels = int(args.n_levels)

    # Load in the parallax results data
    tolerances, sim_parameters, results = load_results(data_path)
    # Un-pack simulation distances
    calibration_distance = sim_parameters['distance']

    # Get the reflectivity errors and laser spot centers
    distance_loss, laser_spots = extract_refl_errors_and_relative_points(results)

    # Get APD boundary points
    apd_boundary_pts = get_apd_boundaries(sensor_factory, sim_parameters)

    # Get grid points for Gaussian kernel evaluation
    xx, zz = get_grid_points(apd_boundary_pts)

    # Generate Gaussian kernel
    print('Computing PDF estimate...')
    n_kde = min(n_kde_max, len(results))
    kernel = st.gaussian_kde(laser_spots.T[:,:n_kde])

    # Compute distribution on grid
    grid_unraveled = np.row_stack((xx.ravel(), zz.ravel()))
    pt_distribution = np.reshape(kernel(grid_unraveled).T, xx.shape)

    # # Zero out very weak values
    # pt_distribution[pt_distribution < (np.max(pt_distribution) / min_scale)] = 0

    # # Find points that lost energy
    # idx_lost_energy = np.where(refl_errors > 0)[0]

    # Find the top N distance points
    if N_farthest < 1:
        idx_largest = []
    else:
        laser_r = np.sqrt(laser_spots[:,0]**2 + laser_spots[:,1]**2)
        idx_largest = np.argsort(laser_r)[-N_farthest:]

    # Make the plot
    fig = plt.figure(figsize=(3.5,3), dpi=300)
    ax = fig.add_subplot(111)

    cf_plot = ax.contourf(xx / 10, zz / 10, pt_distribution * 1000, cmap='Reds', levels=n_contour_levels, zorder=1)

    c_plot = ax.contour(xx / 10, zz / 10, pt_distribution * 1000, colors='k', linewidths=0.5, levels=n_contour_levels, zorder=4)

    ax.plot(apd_boundary_pts[:,0] / 10, apd_boundary_pts[:,1] / 10, '-', c='blue', zorder=5)
    ax.plot((0), (0), '+', c='blue', markersize=5, zorder=6)

    for idx in idx_largest:
        ax.plot(laser_spots[idx, 0] / 10, laser_spots[idx, 1] / 10, 'o', c='red', markersize=1, zorder=7)

    ax.set_title(f'Laser center distribution CH{sim_parameters["channel"]} ({int(calibration_distance)}m)', fontsize=12)

    ax.set_xlabel('Wall x [cm]')
    ax.set_ylabel('Wall z [cm]')

    ax.axis('scaled')

    plt.tight_layout()

    # Analysis to count and report reflectivity errors
    n_sensors = len(distance_loss)
    print('\nLong distance sense loss rates:')
    for loss_level in distance_loss_levels:
        n_bad = np.sum((distance_loss * 100) > loss_level)
        print(f'Distance loss >{loss_level}%: {n_bad / n_sensors * 100:.3f}% ({n_bad} of {n_sensors} CH{sim_parameters["channel"]}s)')

    plt.show()


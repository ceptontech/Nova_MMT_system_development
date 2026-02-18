import numpy as np
import os
import pickle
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

# Data location
# data_fldr = r'H:\Nova\tolerance_study_results\new_FoV_function\Parallax_distance'
# data_file = 'NovaB3_OMshifts_telecentric_prelimResults_20240405-123646.pkl'
# sensor_name = data_file[:6]

# Define signal levels for distribution plot
signal_levels_to_plot = { # percentile: plot_color
    5: 'C3', 
    95: 'C0'
}

# FUNCTION DEFS

def load_results(data_path):
    with open(data_path, 'rb') as file:
        loaded_data = pickle.load(file)

    return loaded_data['tolerances'], loaded_data['sim_parameters'], loaded_data['results']

def extract_parallax_distance(distances, p_results, signal_level):
    parallax_distances = []

    for res in p_results:
        exceeding_thresh = np.where(res[0] > (signal_level / 100))
        if len(exceeding_thresh[0]) == 0:
            parallax_distances.append(distances.max())
        else:
            parallax_distances.append(distances[exceeding_thresh[0][0]])

    return np.array(parallax_distances)

def get_distribution(distances, parallax_distances):

    # Map data to indices based on possible values
    indices = np.array([np.where(distances == x)[0][0] if x in distances else -1 for x in parallax_distances])

    # Count occurrences, excluding values not in possible_values
    counts = np.bincount(indices[indices >= 0], minlength=len(distances))

    return counts


# PROCESSES

if __name__ == '__main__':

    # Read in the path to the input excel file
    parser = argparse.ArgumentParser(description="Process a PARALLAX results file.")
    parser.add_argument("results_file", help="Path to the results file")
    parser.add_argument("-n", "--name", help="Name of the user", default=None)

    args = parser.parse_args()

    # Extract data path
    data_path = args.results_file
    sensor_name = args.name
    if not sensor_name:
        sensor_name = os.path.basename(data_path)[:6]

    # Load in the parallax results data
    tolerances, sim_parameters, results = load_results(data_path)
    # Un-pack simulation distances
    distances = sim_parameters['distances']

    # Number of sensors for frequencies
    n_sensors = len(results)

    # Plot histograms
    for percentile, p_color in signal_levels_to_plot.items():
        # Compute the distances for signal level
        non_parallax_distances = extract_parallax_distance(distances, results, percentile)
        # Compute counts of each distance
        non_parallax_distribution = get_distribution(distances, non_parallax_distances)

        # Plot results
        fig = plt.figure(figsize=(5,3), dpi=300)
        ax = fig.add_subplot(111)

        y = non_parallax_distribution

        # ax.plot(distances, y, '-', c=p_color, alpha=0.35, zorder=3)
        ax.plot(distances, y, 'o', markersize=1.5, c=p_color, zorder=4)

        # Shade the area under the curve
        ax.fill_between(distances, y, color=p_color, alpha=0.35, edgecolor=None, zorder=2)

        # ax.set_yscale('log')

        ax.set_title(f'{sensor_name} — {int(percentile)}% return distribution')

        ax.set_xlabel(f'Distance for {int(percentile)}% return [m]')
        ax.set_ylabel(f'Number in {int(n_sensors/1000)}k sensors')

        ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
        ax.minorticks_on()
        ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

        plt.tight_layout()

    plt.show()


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

# FUNCTION DEFS

def load_results(data_path):
    with open(data_path, 'rb') as file:
        loaded_data = pickle.load(file)

    return loaded_data['tolerances'], loaded_data['sim_parameters'], loaded_data['results']

def extract_FoV_metrics(fov_results):
    # Instantiate vectors
    h_fov = []
    v_fov = []
    left_edge = []
    right_edge = []
    bottom_edge = []
    top_edge = []

    # Loop through all results
    for result in fov_results:
        h_fov.append(result[0][0])
        v_fov.append(result[0][1])
        left_edge.append(result[1][0])
        right_edge.append(result[1][1])
        top_edge.append(result[1][2])
        bottom_edge.append(result[1][3])

    return np.array(h_fov), np.array(v_fov), np.array(left_edge), np.array(right_edge), np.array(bottom_edge), np.array(top_edge)

def plot_histogram(data, figsize=(5,3), color='C0'):
    fig = plt.figure(figsize=figsize, dpi=300)
    ax = fig.add_subplot(111)

    ax.hist(data, bins=n_bins, zorder=4, color=color)

    ax.set_ylabel('Occurences')

    return fig, ax

# PROCESSES

if __name__ == '__main__':

    # Read in the path to the input excel file
    parser = argparse.ArgumentParser(description="Process a LONG DISTANCE SENSE results file.")
    parser.add_argument("results_file", help="Path to the results file")
    parser.add_argument("-n", "--name", help="Sensor name", default=None)
    parser.add_argument("-b", "--n_bins", help="Number of bins to use in ", default=50)
    parser.add_argument("-g", "--greatest_extent_plots", help="Flag to choose if FoV edge plots are the greatest extent ('y' or 'yes') or the smaller extent", default='yes')

    args = parser.parse_args()

    # Number of histogram bins
    n_bins = int(args.n_bins)

    # Plot greatest extent
    if (args.greatest_extent_plots.lower() == 'yes') or (args.greatest_extent_plots.lower() == 'y'):
        use_greatest = True
    else:
        use_greatest = False

    # Extract data path
    data_path = args.results_file
    sensor_name = args.name
    if not sensor_name:
        sensor_name = os.path.basename(data_path)[:6]

    # Load in the parallax results data
    print('Loading data...')
    tolerances, sim_parameters, results = load_results(data_path)
    print('Loading complete!')
    
    # Extract data
    print('Parsing data...')
    h_fov, v_fov, left_e, right_e, bottom_e, top_e = extract_FoV_metrics(results)
    print('Parsing complete!')

    print('Making figures...')
    # Make FoV width histograms
    width_figsize = (4,3)
    width_hist_info = {
        'H FOV distribution': (h_fov, 'H FOV [deg]', 'C0', 120),
        'V FOV distribution': (v_fov, 'V FOV [deg]', 'C1', 90),
    }
    for p_title, (p_data, p_x_label, p_color, v_line) in width_hist_info.items():
        fig, ax = plot_histogram(p_data, width_figsize, p_color)

        ax.axvline(v_line, linestyle='-', color='red', alpha=0.5, linewidth=1.0, zorder=5)

        ax.set_title(p_title)
        ax.set_xlabel(p_x_label)

        plt.tight_layout()

        print(f'\n{p_title}: μ = {p_data.mean():.3f}° 3σ = {3 * p_data.std():.3f}°)')
        print(f'Defect rate = {np.sum(p_data < v_line) / len(p_data) * 100: .3f}% ({np.sum(p_data < v_line)} / {len(p_data)})')

    if use_greatest:
        print('FoV edges are GREATEST EXTENT')
        left_vals = left_e[:, 0]
        right_vals = right_e[:, 1]
        top_vals = top_e[:, 1]
        bottom_vals = bottom_e[:, 0]
    else:
        left_vals = left_e[:, 1]
        right_vals = right_e[:, 0]
        top_vals = top_e[:, 0]
        bottom_vals = bottom_e[:, 1]

    # Make FoV edge histograms
    edge_figsize = (3.75,3)
    h_lims = np.array((59, 60, 61, 62, 63))
    v_lims = np.array((43, 45, 47, 49))
    edge_hist_info = {
        'Left edge distribution': (left_vals, 'Left FOV [deg]', -60, -h_lims, 'C0'),
        'Right edge distribution': (right_vals, 'Right FOV [deg]', 60, h_lims, 'C0'),
        'Bottom edge distribution': (bottom_vals, 'Bottom FOV [deg]', -45, -v_lims, 'C1'),
        'Top edge distribution': (top_vals, 'Top FOV [deg]', 45, v_lims, 'C1'),
    }
    for p_title, (p_data, p_x_label, v_line, p_x_ticks, p_color) in edge_hist_info.items():
        fig, ax = plot_histogram(p_data, edge_figsize, p_color)

        ax.axvline(v_line, linestyle='-', color='red', alpha=0.5, linewidth=1.0, zorder=5)

        ax.set_title(p_title)
        ax.set_xlabel(p_x_label)

        if type(p_x_ticks) != type(None):
            ax.set_xticks(p_x_ticks)

        plt.tight_layout()

        print(f'\n{p_title}: μ = {p_data.mean():.3f}° 3σ = {3 * p_data.std():.3f}°)')

    plt.show()
    


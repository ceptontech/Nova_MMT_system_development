from sklearn.cluster import KMeans
from sklearn.neighbors import KernelDensity
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS FOR TESTING

# Load the dataset
data_fldr = r'C:\Users\Logan\OneDrive - Cepton Tech\Documents\misc\junk'
data_file = 'test_data.csv'

# FUNCTION DEFS

def estimate_target_center(x_in, z_in, x_thresh=4, show=False):
    # Analyze x coordinates

    # Filter points to be within a certain 
    x_avg = x_in.mean()
    ind_select = np.abs(x_in - x_avg) <= x_thresh
    x = x_in[ind_select]
    z = z_in[ind_select]

    # Apply K-Means clustering with 2 clusters
    x = x.reshape(-1,1)
    kmeans = KMeans(n_clusters=2, random_state=0).fit(x)
    cluster_labels = kmeans.labels_

    # Apply Kernel Density Estimation (KDE) along the x-axis
    kde = KernelDensity(kernel='gaussian', bandwidth=0.5).fit(x)
    x_0 = x[cluster_labels == 0].mean()
    x_1 = x[cluster_labels == 1].mean()
    x_d = np.linspace(min((x_0, x_1)), max((x_0, x_1)), 1000).reshape(-1,1)  # Points to evaluate KDE
    log_dens = kde.score_samples(x_d)  # Log density

    # Find the minimum density point between the two peaks (the valley)
    # Convert log density back to density for easier interpretation
    dens = np.exp(log_dens)
    min_density_idx = np.argmin(dens)  # Index of minimum density
    x_gap_center = x_d[min_density_idx]  # X value at minimum density

    # Find the average z coordinate
    z_avg = z.mean()

    # Plot results if requested
    if show:
        x_d_show = np.linspace(x.min(), x.max(), 1000).reshape(-1,1)  # Points to evaluate KDE
        log_dens_show = kde.score_samples(x_d_show)  # Log density
        dens_show = np.exp(log_dens_show)

        # Plot x center calculation
        fig = plt.figure(figsize=(8,5), dpi=300)
        ax = fig.add_subplot(111)

        # Plot KDE
        ax.plot(x_d_show, dens_show, label='KDE', color='gray', zorder=5)

        # Highlight the center of the gap
        ax.axvline(x=x_gap_center, color='red', linestyle='--', label=f'Gap Center at x={x_gap_center[0]:.2f}', zorder=4)

        # Scatter plot of the data points colored by cluster
        cluster_colors = ['C0' if lab == 1 else 'C3' for lab in cluster_labels]
        ax.scatter(x, np.random.normal(1, 0.01, size=len(x)), c=cluster_colors, marker='x', cmap='viridis', alpha=0.5, label='Data Points', zorder=3)

        ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
        ax.minorticks_on()
        ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

        ax.set_title('KDE and Identified Center of the Gap')
        ax.legend(fontsize=8)
        ax.set_xlabel('x_ang')
        ax.set_ylabel('Density / Data Points')
        plt.show()

        # Show estimated target center compared to points
        fig = plt.figure(figsize=(8,5), dpi=300)
        ax = fig.add_subplot(111)

        ax.scatter(x, z, c=cluster_colors, s=2, zorder=4)

        ax.plot(x_gap_center, z_avg, 'r+', markersize=10, linewidth=2, zorder=5)

        ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
        ax.minorticks_on()
        ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

        ax.set_title('Estimated target center')
        ax.set_xlabel('x angle [deg]')
        ax.set_ylabel('z angle [deg]')
        plt.show()

    return x_gap_center, z_avg


# PROCESSES FOR TESTING

if __name__ == '__main__':
    import os

    file_path = os.path.join(data_fldr, data_file)
    data = pd.read_csv(file_path)

    # Display the first few rows of the dataset to understand its structure
    print(data.head())

    x_ang, z_ang = data['x_ang'].values, data['z_ang'].values

    x_center = estimate_target_center(x_ang, z_ang, show=True)





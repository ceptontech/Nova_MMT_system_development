import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from data_definitions import AnalysisConfig, convert_ADC_distance

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 12})

# CLASSES

# PARAMETERS

DISTANCE_SCALE = 2

# FUNCTION DEFS

def filter_by_distance(df: pd.DataFrame, config: AnalysisConfig):
    distances = convert_ADC_distance(df.distance.values)
    df_filtered = df.loc[(distances > (config.target_distance - config.target_distance_tolerance)) & (distances < (config.target_distance + config.target_distance_tolerance))]
    return df_filtered

def estimate_target_center(df: pd.DataFrame, config: AnalysisConfig):
    # Filter points by distance
    df_filtered = filter_by_distance(df, config)

    # Arrange point data for clustering
    x = df_filtered.x_enc.values
    z = df_filtered.z_enc.values
    y = df_filtered.distance.values / DISTANCE_SCALE
    data = np.column_stack((x, y, z))

    # Perform DBSCAN clustering
    dbscan = DBSCAN(eps=config.cluster_eps, min_samples=config.cluster_min_pts)  # Adjust the eps and min_samples as needed
    clusters = dbscan.fit_predict(data)

    # Find the cluster with the center closest to the origin
    unique_clusters = np.unique(clusters[clusters >= 0])  # Filter out noise points (-1 labels)
    if len(unique_clusters) == 0:
        return None, None
    cluster_scores = {cluster: data[clusters == cluster, 0].mean()**2 + data[clusters == cluster, 2].mean()**2 for cluster in unique_clusters}
    sorted_cluster_scores = sorted(cluster_scores.items(), key=lambda item: item[1], reverse=False)

    # Find center of the best cluster
    mask = clusters == sorted_cluster_scores[0][0]
    x_cluster = data[mask, 0]
    z_cluster = data[mask, 2]

    # Show clusters if requested
    if config.show_clusters:
        fig = plt.figure(figsize=(4,3), dpi=300)
        ax = fig.add_subplot(111)

        # Plot points not in the selected cluster
        ax.scatter(df_filtered.x_enc, df_filtered.z_enc, s=3, color='C0', label='Other points', zorder=3)

        # Plot points in the selected cluster
        ax.scatter(x_cluster, z_cluster, s=4, color='red', label='Other points', zorder=4)

        ax.plot(x_cluster.mean(), z_cluster.mean(), 's', c='C1', markersize=4, zorder=6)

        ax.axis('scaled')

        ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
        ax.minorticks_on()
        ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

        ax.set_xlabel('X encoder [counts]')
        ax.set_ylabel('Z encoder [counts]')
        ax.set_title('Clustering result – points at target distance', fontsize=8)

        plt.tight_layout()

    return x_cluster.mean(), z_cluster.mean()

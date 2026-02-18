import numpy as np 
import pandas as pd
import os
from scipy.optimize import curve_fit

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data location
data_fldr = r'\\10.11.0.11\share\Logan\Nova\Apd_Focus_Test\Nova_lens_imaging'
data_file = 'apparent_Rx_beam_spot_sizes.csv'

# PARAMETERS

GRID_COLOR = '#DDDDDD'
M_SIZE = 8
L_ALPHA = 0.45

# FUNCTIONS

def load_data(data_path):
    data = pd.read_csv(data_path)
    return data.y_pos.values, data.gauss_wid_x.values, data.gauss_wid_z.values

# Define the hyperbolic function
def inverse_hyperbola(x, a, c, h, k):
    return k + np.sqrt(a + c * (x - h)**2)

# Function to fit hyperbolic data
def fit_hyperbolic(x, y):
    try:
        popt, _ = curve_fit(inverse_hyperbola, x, y, p0=[400, 0.1, 20, 48], sigma=y**2, maxfev=100000)
    except Exception as e:
        print("Fit error:", e)
        popt = [np.nan, np.nan, np.nan, np.nan]
    return popt

# PROCESSES

if __name__ == '__main__':
    # Load data
    defocus, dx, dz = load_data(os.path.join(data_fldr, data_file))

    # Find best fit hyperbolas to the defocusing
    p_opt_x = fit_hyperbolic(defocus, dx)
    p_opt_z = fit_hyperbolic(defocus, dz)

    # Calculate best fit plot values
    df_plot = np.linspace(-205, 205, 200)
    x_fit_plot = inverse_hyperbola(df_plot, *p_opt_x)
    z_fit_plot = inverse_hyperbola(df_plot, *p_opt_z)

    # Make plot of data
    fig = plt.figure(figsize=(6,2.5), dpi=300)
    ax = fig.add_subplot(111)

    ax.scatter(defocus, dx, s=M_SIZE, c='C0', marker='o', zorder=5)
    ax.scatter(defocus, dz, s=M_SIZE, c='C3', marker='^', zorder=5)

    ax.plot(df_plot, x_fit_plot, '--', c='C0', alpha=L_ALPHA, zorder=3)
    ax.plot(df_plot, z_fit_plot, '--', c='C3', alpha=L_ALPHA, zorder=3)

    ax.set_xlabel('Defocus from lens [um]')
    ax.set_ylabel('Beam 1/e² width [um]')
    ax.set_title('Apparent Rx beam spot size')

    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)

    ax.set_ylim(bottom=-3)

    plt.show()
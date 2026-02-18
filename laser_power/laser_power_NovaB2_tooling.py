import numpy as np
import pandas as pd
import os

import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# INPUTS

# Data folder for power measurement pulse shape
func_gen_drive_pulse_fldr = r'.\pulse_shape_csvs\NovaB2_tooling_TxCH35'

# Optical power output
pm_data_fldr = r'.\pulse_power_csvs'
pm_data_file = 'NovaB2_tooling_TxCH35.csv'
optical_output_freq = 1 / 88.8e-6 # [Hz]

# DATA ENTRY

# Determine what part of pulse to temporally integrate
t_min = -1 # [ns]
t_max = 4.6 # [ns]

# Laser properties
n_emitters = 1

# FUNC DEFS

def plotPoints(ax_, x_, y_, c_='C0', x_err=None, y_err=None, symb='o', eBarAlpha=0.5, elw=0.75, mSize=20):

    # Make errorbar
    pe = ax_.errorbar(x_, y_, yerr=y_err, xerr=x_err, marker='', color=c_, 
                                linestyle='', capsize=0, capthick=0.0, zorder=5,
                                linewidth=1.5, mew=2, elinewidth=1.0, alpha=eBarAlpha)
    ps = ax_.scatter(x_, y_, marker=symb, c=c_, s=mSize, 
                            linewidth=elw, edgecolors='black', zorder=6)
    
    return ps, pe

def find_files(directory, file_extension):

    # Get all the filenames in the directory.
    filenames = os.listdir(directory)

    # Create a list to store the results.
    results = []

    # Iterate over the filenames.
    for filename in filenames:
    # Check if the filename contains the requested string.
        if filename.endswith(file_extension):
            # Add the filename to the results list.
            results.append(filename)

    # Return the results list.
    return results

def load_tek_csv(data_path):
    # raw_data = pd.read_csv(data_path, header=19)
    raw_data = pd.read_csv(data_path, header=9)
    # return raw_data['TIME'].values, raw_data['CH1'].values
    return raw_data['TIME'].values, raw_data['S1_CH1'].values

def load_and_average_pulse_shapes(data_fldr, target_ext='.csv'):
    file_list = find_files(data_fldr, target_ext)

    single_pulses = []
    for file in file_list:
        data_path = os.path.join(data_fldr, file)
        try:
            t, s = load_tek_csv(data_path)
            single_pulses.append(s)
        except:
            continue

    # Compute average pulse shape
    avg_pulse = np.row_stack(single_pulses).mean(axis=0)

    return t, avg_pulse, single_pulses

# PROCESSES

if __name__ == '__main__':

    # Compute optical output energy per pulse per emitter
    oo_data = np.genfromtxt(os.path.join(pm_data_fldr, pm_data_file), delimiter=',', skip_header=1)
    V_oo = oo_data[:,0]
    P_avg_oo = oo_data[:,1]
    E_pulse_oo = (P_avg_oo * 1e-3) / optical_output_freq / n_emitters # [J]

    # Plot pulse energy results
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    color1 = 'C0'

    # Plot optical output power
    plotPoints(ax, V_oo, E_pulse_oo * 1e9, c_=color1)
    ax.plot(V_oo, E_pulse_oo * 1e9, ':', c=color1, zorder=4)

    ax.set_xlabel('Charging time [counts]')
    ax.set_ylabel('Optical output [nJ]')

    ax.set_title('Energy per pulse per VCSEL')

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    # plt.show()

    ####
    # Pulse shape analysis

    # Load in pulse data for power measurements
    t_m, avg_shape_m, single_shapes_m = load_and_average_pulse_shapes(func_gen_drive_pulse_fldr)

    # Compare two pulses
    t_shift_fg = 0 # [ns]

    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(t_m * 1e9 + t_shift_fg, avg_shape_m * 1e3, '-', c='C3', label='Thorlabs DET10A2')

    ax.set_xlabel('t [ns]')
    ax.set_ylabel('PD signal [mV]')

    # ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

    ax.set_title('Average laser pulse shape')

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    # plt.show()

    

    roi_cut = (t_m > (t_min * 1e-9)) & (t_m < (t_max * 1e-9))

    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    ax.plot(t_m * 1e9, avg_shape_m * 1e3, '-', c='C0', lw=1, label='Sony')
    ax.plot(t_m[roi_cut] * 1e9, avg_shape_m[roi_cut] * 1e3, '-', c='C3', lw=1.5, label='Sony2')
    ax.fill_between(t_m[roi_cut] * 1e9, avg_shape_m[roi_cut] * 1e3, color='C3', alpha=0.1)

    ax.set_xlabel('t [ns]')
    ax.set_ylabel('PD signal [mV]')

    ax.set_title('Pulse shape for peak power calculation')

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    # plt.show()

    # Integrate under roi curve
    integrated_value = np.trapz(y=avg_shape_m[roi_cut] * 1e3, x=t_m[roi_cut] * 1e9)
    effective_pulse_time = integrated_value / (avg_shape_m[roi_cut].max() * 1e3)

    # Compute and plot peak power
    P_peak = E_pulse_oo / effective_pulse_time * 1e9 # [W]

    # Plot peak power vs drive voltage
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    plotPoints(ax, V_oo, P_peak, c_='C0')
    ax.plot(V_oo, P_peak, ':', c='C0', zorder=4)

    ax.set_xlabel('Charging time [counts]')
    ax.set_ylabel('Peak laser power [W]')

    ax.set_title('Laser peak power during pulse')

    ax.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
    ax.minorticks_on()
    ax.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)

    plt.show()

    print(f'effective pulse time = {effective_pulse_time:.3f} ns')
    

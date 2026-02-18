import numpy as np 
import pandas as pd
import os
import argparse
from nova_pcap_tools.srax_pcap_reader import read_all_cep_packets

from scipy.interpolate import interp1d
from scipy.signal import hilbert

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import rc
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})

# Test inputs

data_fldr = r'\\ct\share\Logan\Nova\Kitagawa_MMTamp'
data_file = '50055 RT 220Hz.pcap'

# PARAMETERS

GRID_COLOR = '#DDDDDD'

MAX_TIME = 5 # [sec]

MAX_FREQ = 70 # [Hz]

# INFZ packet byte locations
MMT_VFREQ_BYTES = (98, 2) # (starting byte, number of bytes long)
MMT_HFREQ_BYTES = (110, 2)
TIMESTAMP_BYTES = (64, 8)
FIRST_BLADE_TEMP_BYTES = (132, 2)
SN_BYTES = (12, 4)

# Define parser

parser = argparse.ArgumentParser(description="Script to analyze MMT amplitude variation.")
parser.add_argument("pcap_path", help='Path to .pcap file.')


# FUNCTION DEFS

def get_amplitudes(df: pd.DataFrame):
    # Find rolling window size
    dt = df.timestamp.diff().mean()
    N_pts = int(10000 // dt)
    # Get rolling max and min
    z_max = df.z_enc.rolling(window=N_pts).max()
    z_min = df.z_enc.rolling(window=N_pts).min()
    x_max = df.x_enc.rolling(window=N_pts).max()
    x_min = df.x_enc.rolling(window=N_pts).min()

    # Resample results
    t = df.timestamp.values[::N_pts//2]
    x_amp = (x_max[::N_pts//2] - x_min[::N_pts//2]) / 2 
    z_amp = (z_max[::N_pts//2] - z_min[::N_pts//2]) / 2

    return t, x_amp, z_amp

def save_amplitudes(save_path: str, t, x_amp, z_amp) -> None:
    data_dict = {
        'time_sec': (t - t[0]) / 1e6 ,
        'x_amplitude': x_amp ,
        'z_amplitude': z_amp ,
    }
    df_save = pd.DataFrame(data_dict)
    df_save = df_save.dropna()
    df_save.to_csv(save_path, header=True, index=False)


def add_gridlines(ax: plt.Axes) -> None:
    ax.grid(which='major', linestyle='-', linewidth=0.75, color=GRID_COLOR)
    ax.minorticks_on()
    ax.grid(which='minor', linestyle='-', linewidth=0.5, color=GRID_COLOR)
    return None


def plot_amplitude_variations(t, x_amp, z_amp):
    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    t = (t - t[0]) / 1e6
    # idx_max = np.argmin(np.abs(t - MAX_TIME))

    ax.plot(t, x_amp, '-', c='C0', linewidth=1.0, zorder=5, label='X amp')
    ax.plot(t, z_amp, '-', c='C3', linewidth=1.0, zorder=5, label='Z amp')

    ax.set_xlim(left=0, right=MAX_TIME)

    ax.set_xlabel('Time [sec]')
    ax.set_ylabel('MMT amplitude [enc. cts.]')

    add_gridlines(ax)

    return fig, ax


def calc_ASD(t, y):
    t = t[~np.isnan(y)]
    y = y[~np.isnan(y)]
    n = len(y)
    fs = 1 / np.mean(np.diff(t))

    y_fft = np.fft.fft(y)  # FFT of the signal
    frequencies = np.fft.fftfreq(n, d=1/fs)  # Frequency bins

    amplitude = np.abs(y_fft) / np.sqrt(n)  # Amplitude Spectral Density

    half_n = n // 2
    frequencies = frequencies[:half_n]
    amplitude = amplitude[:half_n]

    return frequencies, amplitude


def plot_ASD(t, x_amp, z_amp): 
    n = len(t)

    fig = plt.figure(figsize=(5,3), dpi=300)
    ax = fig.add_subplot(111)

    f_x, a_x = calc_ASD(t / 1e6, x_amp)
    f_z, a_z = calc_ASD(t / 1e6, z_amp)

    ax.plot(f_x, 10 * np.log10(a_x), '-', c='C0', linewidth=1.0, zorder=5, label='X amp')
    ax.plot(f_z, 10 * np.log10(a_z), '-', c='C3', linewidth=1.0, alpha=0.7, zorder=5, label='Z amp')

    ax.set_xlim(left=0, right=MAX_FREQ)
    
    ax.set_xlabel('Frequency [Hz]')
    ax.set_ylabel('Amplitude spectral density [dB]', fontsize=12)

    add_gridlines(ax)

    return fig, ax


def save_figure(fig: plt.Figure, save_name, save_folder):
    if not save_folder is None:
        save_path = os.path.join(save_folder, save_name)
        plt.tight_layout()
        fig.savefig(save_path, bbox_inches='tight', dpi=300)


def process_pcap(pcap_path: str, save_results: bool = False) -> None:
    print('Beginning data loading...')
    # Read in data
    df, infz = read_all_cep_packets(os.path.join(pcap_path), ch_filter=(0,), verbose=True)

    print('Filtering data...')
    # Remove outliers 
    df = df.loc[df.x_enc.between(-1800,1800) & df.z_enc.between(-1800,1800)]

    # Remove duplicates
    df = df.drop_duplicates(subset='timestamp', keep='first').reset_index(drop=True)
    condition = (df['z_enc'] != df['z_enc'].shift(1)) | (df['x_enc'] != df['x_enc'].shift(1))
    df = df[condition]

    print('Analyzing amplitudes...')
    # Compute amplitudes 
    t_amp, x_amp, z_amp = get_amplitudes(df)

    # Plot amplitude variations
    fig_amp, ax_amp = plot_amplitude_variations(t_amp, x_amp, z_amp)
    ax_amp.legend(fontsize=8, loc='lower right')
    ax_amp.set_title('Amplitude variations in PCAP')

    # Plot amplitude spectrum
    fig_spec, ax_spec = plot_ASD(t_amp, x_amp, z_amp)
    ax_spec.legend(fontsize=8)
    ax_spec.set_title('Amplitude variation spectrum')

    if save_results:
        print('Saving results...')
        # Get save path
        save_dir = os.path.dirname(pcap_path)
        save_name = os.path.splitext(os.path.basename(pcap_path))[0]
        save_path = os.path.join(save_dir, save_name + '.csv')

        save_amplitudes(save_path, t_amp, x_amp, z_amp)

        # Save amplitude variations
        save_filename = save_name + '_ampVar'
        save_figure(fig_amp, save_filename, save_dir)

        # Save amplitude spectra
        save_filename = save_name + '_ampSpec'
        save_figure(fig_spec, save_filename, save_dir)

        # print(f'Images saved to: \n{os.getcwd()}')
        print(f'Results saved to: \n{save_dir}')

    plt.close('all')

    print('Analysis complete!!!')

    return df, t_amp, x_amp, z_amp



# PROCESSES

if __name__ == '__main__':

    args = parser.parse_args()

    _ = process_pcap(args.pcap_path, save_results=True)

    # df, infz = read_all_cep_packets(os.path.join(data_fldr, data_file), ch_filter=(0,), verbose=True)

    # # Remove outliers 
    # df = df.loc[df.x_enc.between(-1800,1800) & df.z_enc.between(-1800,1800)]

    # # Remove duplicates
    # df = df.drop_duplicates(subset='timestamp', keep='first').reset_index(drop=True)
    # condition = (df['z_enc'] != df['z_enc'].shift(1)) | (df['x_enc'] != df['x_enc'].shift(1))
    # df = df[condition]


    # df, t_amp, x_amp, z_amp = process_pcap(os.path.join(data_fldr, data_file), save_results=True)

    # t = df.timestamp.values
    # z = df.z_enc.values
    # x = df.x_enc.values

    # fig, ax = plot_amplitude_variations(t_amp, x_amp, z_amp)
    # ax.legend(fontsize=8, loc='lower right')
    # ax.set_title('Amplitude variations in PCAP')
    # plt.show()

    # fig, ax = plot_ASD(t_amp, x_amp, z_amp)
    # ax.legend(fontsize=8)
    # ax.set_title('Amplitude variation spectrum')
    # plt.show()


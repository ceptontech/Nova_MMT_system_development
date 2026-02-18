import numpy as np
import argparse
import os

from adc_packets import new_packet_iter

# ARGUMENT PARSER

def parse_args():
    parser = argparse.ArgumentParser(
        description="Process a file with left and right parameters."
    )
    parser.add_argument(
        "filepath",
        help="Path to the input file."
    )
    parser.add_argument(
        "-l", "--left",
        default=90,
        type=int,
        help="Left parameter (e.g., a numeric bound)."
    )
    parser.add_argument(
        "-r", "--right",
        default=250,
        type=int,
        help="Right parameter (e.g., a numeric bound)."
    )
    parser.add_argument(
        "-a", "--amb",
        default=48,
        type=int,
        help="Last ADC bin used for background estimation (start = bin 10; stop = this input)."
    )
    parser.add_argument(
        "-o", "--output",
        default='',
        type=str,
        help="Output filename (default = use input filename + current dir)."
    )
    return parser.parse_args()


# FUNCTION DEFS


def read_nova_adc_data(data_path):

    # Load in data from pcap packets
    pkts = list(new_packet_iter(data_path))

    # Instantiate output list
    waveform_data_list = []

    # Loop through packets and extract waveform data
    for pkt in pkts:
        waveform_data = np.frombuffer(pkt.data, dtype=np.uint8) # ADC should be unsigned 8-bit array

        waveform_data_list.append(waveform_data)

    return np.row_stack(waveform_data_list)


# PROCESSES

if __name__ == '__main__':

    args = parse_args()
    filepath = args.filepath
    left = args.left
    right = args.right
    amb_stop = args.amb
    amb_start = 10
    output = args.output

    # Check requested output filename
    if output == '':
        filename = os.path.basename(filepath)
        csv_name = os.path.splitext(filename)[0]
        output = os.path.join(os.getcwd(), csv_name + '.csv')

    print(output)

    # Read ADC packets
    print('Reading PCAP data...')
    data = read_nova_adc_data(filepath)
    print('PCAP reading complete!')

    # Record the peak maxima
    peak_values = []
    print('Finding peak values...')
    for adc_waveform in data:
        # Get the background level
        bg = np.mean(adc_waveform[amb_start:amb_stop+1])
        # Get peak level
        p_level = np.max(adc_waveform[left:right+1])
        # Store result
        peak_values.append(p_level - bg)

    peak_values = np.array(peak_values)
    print('Peak value found!')

    # Save results
    np.savetxt(output, peak_values, delimiter='\n', fmt='%d')
    print(f'Peak values saved to:\n{output}')



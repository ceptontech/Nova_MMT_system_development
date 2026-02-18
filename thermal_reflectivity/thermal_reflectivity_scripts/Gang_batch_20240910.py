from thermal_tool import main
import pandas as pd
import shlex
import argparse

# Input location
input_file = r'.\Gangs_batch_inputs.csv'

parser = argparse.ArgumentParser(description="Script to analyze SRAX data for PD performance.")
parser.add_argument("data_path", help="Path to folder or pcap file for analysis")
parser.add_argument("-c", "--channel", help="Rx Channel number (default=14)", default=None)
parser.add_argument("-o", "--output", help="Folder to save output data to", default=None)
parser.add_argument("-n", "--name", help="Name to append onto saved filenames", default=None)

parser.add_argument("-x", "--roi-x", help="Horizontal roi center (x0) [encoder counts] (default=0)", default=None)
parser.add_argument("-z", "--roi-z", help="Vertical roi center (z0) [encoder counts] (default=0)", default=None)
parser.add_argument("-w", "--roi-width", help="Horizontal roi full width [encoder counts] (default=350)", default=None)
parser.add_argument("-g", "--roi-height", help="Vertical roi full height [encoder counts] (default=350)", default=None)
parser.add_argument("-d", "--distance", help="Target distance [m]", default=None)
parser.add_argument("-t", "--target-distance-tolerance", help="Target +/- distance tolerance [m]", default=None)
parser.add_argument("-q", "--max-invalid-rate", help="Maximum allowable invalid point rate (default=0.05)", default=None)
parser.add_argument("-r", "--max-saturated-rate", help="Maximum allowable saturated point rate (default=0.10)", default=None)
parser.add_argument("-p", "--pivot-temp", help="Normalization temperature [degC] (default = 45)", default=None)
parser.add_argument("-s", "--use-linear-trend", action='store_true', help="Flag to interpolate normalization from linear trend", default=None)
parser.add_argument("--plots", action='store_true', help="Flag to generate plots of fits", default=None)

# Load inputs
df = pd.read_csv(input_file, header=0)

# Run analysis
for command in df['inputs'].values:
    split_cmds = shlex.split(command)[2:]
    if split_cmds[-1][0] == '\\': split_cmds[-1] = split_cmds[-1].replace('\\', '\\\\', 1)
    args = parser.parse_args(split_cmds)
    main(args)
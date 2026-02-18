import argparse
import pandas as pd
import json
import os

SAVE_LOCATION = r'.\charging_tables'
MODEL = 30
LASER_COUNT = 48
POWER_LEVEL_COUNT = 32

def get_filename(data_path):
    return os.path.splitext(os.path.basename(data_path))[0]

def read_charging_table_csv(data_path):
    return list(pd.read_csv(data_path, header=None).iloc[:POWER_LEVEL_COUNT,0].values.astype(int))

def make_charging_table(pl_charging_times: list):
    sub_list = [int(x) for x in pl_charging_times]
    return [sub_list for i in range(LASER_COUNT)]

def save_to_json(file_path, data):
    with open(file_path, 'w') as json_file:
        json.dump(data, json_file, indent=4)


def main():
    parser = argparse.ArgumentParser(description='Read a single charging table list from csv and save it to a json.')
    
    # Required positional argument
    parser.add_argument('csv_path', type=str, help='Path to the CSV file')
    
    args = parser.parse_args()

    filename = get_filename(args.csv_path)
    save_name = filename + '.json'
    
    # Check if the CSV file exists
    if not os.path.isfile(args.csv_path):
        print(f"The file {args.csv_path} does not exist.")
        return
    
    # Read the CSV file to get the charging table
    try:
        pl_schedule = read_charging_table_csv(args.csv_path)
            
    except Exception as e:
        print(f"An error occurred while reading the CSV file: {e}")
        return None

    # Generate dictionary to save
    output = {
        "model": MODEL, 
        "laser_count": LASER_COUNT,
        "charging_times": make_charging_table(pl_schedule),
    }

    # Save converted file
    save_path = os.path.join(SAVE_LOCATION, save_name)
    save_to_json(save_path, output)
    print(f'Converted csv to charging table json:\n{save_path}\n')

if __name__ == "__main__":
    main()
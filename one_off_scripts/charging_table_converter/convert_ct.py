import argparse
import pandas as pd
import json
import os

SAVE_LOCATION = r'.\converted_csvs'

def get_filename(data_path):
    return os.path.splitext(os.path.basename(data_path))[0]

def jmp_conversion(ctable: dict):
    dict_list = []
    for ch_num, ct_list in enumerate(ctable):
        for pl, ct in enumerate(ct_list):
            dict_list.append({
                'Channel': ch_num,
                'PL': pl,
                'charging_time_counts': ct,
            })
    return pd.DataFrame(dict_list)

def table_conversion(ctable: dict):
    dict_list = []
    for ch_num, ct_list in enumerate(ctable):
        ch_dict = {'Channel': ch_num}
        for pl, ct in enumerate(ct_list):
            ch_dict[f'PL{pl}'] = ct
        dict_list.append(ch_dict)
    return pd.DataFrame(dict_list)

def main():
    parser = argparse.ArgumentParser(description='Read a charging table JSON file and convert it into a csv.')
    
    # Required positional argument
    parser.add_argument('json_path', type=str, help='Path to the JSON file')
    
    # Boolean flag optional argument for future functionality
    parser.add_argument('-j', '--jmp', action='store_true', help='Boolean flag for jmp compatible csv')
    
    args = parser.parse_args()

    filename = get_filename(args.json_path)
    
    # Check if the JSON file exists
    if not os.path.isfile(args.json_path):
        print(f"The file {args.json_path} does not exist.")
        return
    
    # Read the JSON file into a pandas DataFrame
    try:
        with open(args.json_path, 'r') as file:
            data = json.load(file)

        if args.jmp:
            print('Using jmp-compatible conversion formatting')
            df = jmp_conversion(data['charging_times'])
            save_name = filename + '_jmp.csv'

        else: # Make 2D table
            print('Converting to 2D table format')
            df = table_conversion(data['charging_times'])
            save_name = filename + '.csv'
            
    except Exception as e:
        print(f"An error occurred while reading the JSON file: {e}")
        return None

    # Save converted file
    save_path = os.path.join(SAVE_LOCATION, save_name)
    df.to_csv(save_path, header=True, index=False)
    print(f'Converted json to csv:\n{save_path}\n')

if __name__ == "__main__":
    main()
import os
import re

data_folder = r'.\stuff'

def rename_pcap_files(folder_path):
    # Define the regex pattern to match 'Tx_XX' where XX is one or two digit integer
    pattern = r'Tx(\d{1,2})'

    # Iterate over all files in the specified folder
    for filename in os.listdir(folder_path):
        # Check if the file has a .pcap extension
        if filename.endswith('.pcap'):
            # Search for the pattern 'Tx_XX' in the filename
            match = re.search(pattern, filename, re.IGNORECASE)
            if match:
                # Extract the number from the pattern
                tx_number = int(match.group(1))
                # Calculate the Rx channel number number using the formula (Tx_number + 24) % 24
                new_number = (tx_number + 24) % 48
                # Create the new filename with leading zero if necessary
                new_filename = f'Rx_{new_number:02}.pcap'
                # Get full paths for renaming
                old_file_path = os.path.join(folder_path, filename)
                new_file_path = os.path.join(folder_path, new_filename)
                # Rename the file
                os.rename(old_file_path, new_file_path)
                print(f'Renamed {filename} to {new_filename}')

if __name__ == '__main__':
    rename_pcap_files(data_folder)
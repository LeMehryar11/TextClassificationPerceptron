"""
A Text Classification Dataset Normaliser.

This module performs several crucial and important preprocessing steps.
The process involves three stages:
1. It cleans the text by converting it to lowercase.
2. It sorts all entries alphabetically by their given label.
3. It also removes any empty rows found.

Author: Mehryar
Date: 2025
"""

import argparse
import csv
import os
import re
import sys
from typing import List, Tuple

# We define the project's custom type alias.
Dataset = List[Tuple[str, str]]


def parse_arguments() -> argparse.Namespace:
    """We parse all necessary command-line arguments here."""
    parser = argparse.ArgumentParser(
        description="Normalise a text classification dataset CSV file."
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to the input CSV file please."
    )
    parser.add_argument(
        "--display",
        type=int,
        default=0,
        help="Number of rows to display as sample."
    )
    return parser.parse_args()


def load_data(file_path: str) -> Dataset:
    """
    This function loads and parses the specified CSV file.

    It assumes that the data format is always 'label,text'.
    It splits only on the first comma.
    This protects any commas present within the actual text.
    """
    data: Dataset = []
    # An empty file path will return an empty list.
    if not file_path:
        return data

    # We should now attempt to open the given file.
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                # Each line is stripped of its whitespace.
                line = line.strip()
                # We check for a comma before splitting.
                if ',' not in line:
                    continue

                # The line splits only at the very first comma.
                parts = line.split(',', 1)
                label = parts[0].strip()
                text = parts[1].strip() if len(parts) > 1 else ""

                # We only add rows with actual content.
                if label and text:
                    data.append((label, text))
    except FileNotFoundError:
        # A missing file is a critical failure.
        print(f"[ERROR] The file at {file_path} was not found.")
        sys.exit(1)

    return data


def normalise_dataset(data: Dataset) -> Dataset:
    """
    This function normalises the text content within the dataset.

    - It converts every single character to lowercase.
    - It removes all non-letter characters except spaces.
    - It then sorts the data alphabetically by the labels.
    """
    print("[INFO] Normalising the text data now...")

    processed = [
        (label, re.sub(r'[^a-z ]', '', text.lower()))
        for label, text in data
    ]
    processed.sort(key=lambda x: x[0])
    return processed


def save_data(data: Dataset, output_path: str):
    """This function will save the processed dataset to a new file."""
    try:
        # The 'w' mode creates a new file.
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            csv_writer = csv.writer(file)
            # It writes all processed rows to the new file.
            csv_writer.writerows(data)
        print(f"[INFO] Processed data has been saved to {output_path}")
    except IOError as e:
        # We must report any failure during saving.
        print(f"[ERROR] Failed to save the file: {e}")


def main():
    """This is the script's main entry point."""
    args = parse_arguments()
    is_interactive = not args.input

    file_path = args.input
    # The script can be run in an interactive mode.
    if is_interactive:
        print("--- A Text Classification Dataset Normaliser ---")
        file_path = input("Path to the CSV file: ").strip()

    data = load_data(file_path)
    # We must exit if there is no data found.
    if not data:
        print("[INFO] No data was loaded from the file.")
        return

    print(f"[INFO] Finished reading {len(data)} valid rows.")

    processed_data = normalise_dataset(data)

    rows_to_display = args.display
    # We can ask for display rows in interactive mode.
    if is_interactive:
        try:
            val = input("How many rows to display? (0 to skip): ")
            rows_to_display = int(val)
        except ValueError:
            rows_to_display = 0

    if rows_to_display > 0:
        # We print a sample of the results.
        print("\n--- Sample of The Normalised Data ---")
        for i in range(min(rows_to_display, len(processed_data))):
            print(f"{processed_data[i][0]},{processed_data[i][1]}")

    # We will now determine the output filename.
    base = os.path.splitext(os.path.basename(file_path))[0]
    output_filename = f"{base}-n.csv"
    save_data(processed_data, output_filename)


if __name__ == "__main__":
    main()
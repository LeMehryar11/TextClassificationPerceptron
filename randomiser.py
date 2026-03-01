"""
A Text Classification Dataset Randomiser.

This script creates a simple randomised 'prediction'.
It purposefully shuffles the labels of a given dataset.
A proper model should clearly outperform this random baseline.
The process disassociates all labels from their original texts.
However, it importantly maintains the exact original label distribution.
This helps us test our model's actual learning power.
I find this technique to be very insightful indeed.

Author: Mehryar
Date: 2025
"""

import argparse
import csv
import os
import random
import sys
from typing import List, Tuple

# We define the project's custom type alias.
Dataset = List[Tuple[str, str]]


def parse_arguments() -> argparse.Namespace:
    """We need to parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Randomise the dataset labels for baseline testing."
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to the input CSV."
    )
    return parser.parse_args()


def load_data(file_path: str) -> Dataset:
    """This function loads the dataset from a CSV file."""
    data: Dataset = []
    # An empty file path naturally returns an empty list.
    if not file_path:
        return []

    # We now attempt to open the specified input file.
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            # The CSV reader helps us parse all the data.
            csv_reader = csv.reader(file)
            for row in csv_reader:
                # We confirm each row has at least two columns.
                # It also must have non-empty content inside.
                if len(row) >= 2 and row[0] and row[1]:
                    data.append((row[0].strip(), row[1].strip()))
    except FileNotFoundError:
        # A missing file is a critical failure.
        print(f"[ERROR] The file at {file_path} was not found.")
        sys.exit(1)

    return data


def randomise_labels(data: Dataset) -> Tuple[Dataset, float]:
    """
    This important function shuffles the labels in a dataset and returns:
    1. The newly randomised dataset.
    2. The similarity percentage.
    """
    # First, we extract all the labels from the dataset.
    original_labels = [row[0] for row in data]
    texts = [row[1] for row in data]
    shuffled_labels = original_labels[:]  # Create a copy.

    # The random module now shuffles the labels list completely.
    # This happens in-place, which is quite efficient.
    random.shuffle(shuffled_labels)

    randomised_data: Dataset = []
    unchanged_count = 0
    total = len(data)

    # We now reconstruct the dataset with the shuffled labels.
    for i in range(total):
        # Let's check against the original for similarity.
        if shuffled_labels[i] == original_labels[i]:
            unchanged_count += 1
        # A new row is appended with the new label.
        randomised_data.append((shuffled_labels[i], texts[i]))

    # We now calculate the percentage of labels that stayed.
    similarity = (unchanged_count / total * 100) if total else 0.0
    return randomised_data, similarity


def save_data(data: Dataset, output_path: str):
    """This simply saves the randomised dataset to a new CSV file."""
    try:
        # We will now open a new CSV file in write mode.
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            csv_writer = csv.writer(file)
            # The new rows are now written to the file.
            csv_writer.writerows(data)
        print(f"[INFO] Your randomised dataset is saved to {output_path}")
    except IOError as e:
        # We report any failure during the file saving.
        print(f"[ERROR] Failed to save the new randomised file: {e}")


def main():
    """This function executes the main entry point."""
    args = parse_arguments()
    is_interactive = not args.input

    file_path = args.input
    # The script can also be run in interactive mode.
    if is_interactive:
        print("--- Simple Text Classification Dataset Randomiser ---")
        file_path = input("Enter the path to the CSV file: ").strip()

    data = load_data(file_path)
    # We must exit if we have no data loaded.
    if not data:
        print("[INFO] No data loaded; exiting now.")
        return

    print(f"[INFO] Successfully read {len(data)} valid rows.")

    # Now we get the new randomised data and the similarity score.
    randomised_data, similarity = randomise_labels(data)

    print("\n[INFO] Report:")
    print(f"  Total randomised rows: {len(data)}")
    # The similarity score shows how many labels stayed unchanged.
    print(f"  Similarity (unchanged labels): {similarity:.2f}%")

    # Finally, we determine the new output filename.
    base = os.path.splitext(os.path.basename(file_path))[0]
    output_filename = f"{base}-r.csv"
    save_data(randomised_data, output_filename)


if __name__ == "__main__":
    main()
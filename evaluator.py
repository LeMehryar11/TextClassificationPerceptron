"""
A Text Classifier Performance Evaluator.

This module evaluates our classifier's overall performance.
It compares all predicted labels against the true labels.
It then calculates and reports some detailed performance metrics.
These include the Precision, Recall, and F1-score per class.
It also provides macro and micro averages.

Key Features are listed below:
- It provides comprehensive metric calculations.
- It gives a detailed breakdown of all performance statistics.
- It robustly handles mismatches by aligning common texts correctly.

Author: Mehryar
Date: 2025
"""

import argparse
import csv
import sys
from collections import defaultdict
from typing import Dict, List, Set, Tuple

# We define the project's custom type aliases.
Label = str
Text = str
Dataset = List[Tuple[Label, Text]]
Counts = Dict[Label, int]


def parse_arguments() -> argparse.Namespace:
    """This function will parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate the predictions."
    )
    parser.add_argument(
        "--true",
        type=str,
        help="Path to the true labels CSV file."
    )
    parser.add_argument(
        "--pred",
        type=str,
        help="Path to the predicted labels CSV file."
    )
    return parser.parse_args()


def load_data(file_path: str) -> Dataset:
    """
    This function loads label and text pairs from a CSV file.

    It assumes that the file contains only two columns.
    The expected format is label,text.
    It returns a simple list of tuples.
    """
    data: Dataset = []
    # An empty file path will return an empty list.
    if not file_path:
        return data

    try:
        # We should now attempt to open the given file.
        with open(file_path, 'r', encoding='utf-8') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                # We confirm that each row has only two columns.
                # It also must have non-empty content within.
                if len(row) >= 2 and row[0] and row[1]:
                    data.append((row[0].strip(), row[1].strip()))
    except FileNotFoundError:
        # A missing file is a critical failure.
        print(f"[ERROR] The file at {file_path} was not found.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to read the file at {file_path}: {e}")
        sys.exit(1)

    return data


def _align_data(true_data: Dataset, pred_data: Dataset) -> Set[Text]:
    """Aligns the datasets and returns common texts."""
    # We should warn the user about mismatches.
    if len(true_data) != len(pred_data):
        print(f"[WARNING] Row count mismatch!\nTrue: {len(true_data)}, "
              f"Pred: {len(pred_data)}")

    true_texts = {text for _, text in true_data}
    pred_texts = {text for _, text in pred_data}
    common_texts = true_texts & pred_texts

    print(f"[INFO] Evaluating on {len(common_texts)} common examples.")
    return common_texts


def _compute_confusion_counts(
    true_data: Dataset,
    pred_data: Dataset,
    common_texts: Set[Text]
) -> Tuple[Counts, Counts, Counts]:
    """Computes the TP, FP, and FN for every class."""
    true_dict = {text: label for label, text in true_data}
    pred_dict = {text: label for label, text in pred_data}

    tp: Counts = defaultdict(int)
    fp: Counts = defaultdict(int)
    fn: Counts = defaultdict(int)

    # We now compute the confusion matrix components.
    for text in common_texts:
        true_label = true_dict[text]
        pred_label = pred_dict[text]

        if true_label == pred_label:
            # A correct prediction for this specific class.
            tp[true_label] += 1
        else:
            # We missed predicting the actual true label.
            fn[true_label] += 1
            # We wrongly predicted this incorrect label instead.
            fp[pred_label] += 1
    return tp, fp, fn


def _calculate_and_print_metrics(
    tp: Counts,
    fp: Counts,
    fn: Counts,
    all_labels: Set[Label]
) -> Tuple[List[float], List[float], List[float]]:
    """Calculates and prints per-class and overall metrics."""
    precisions, recalls, f1s = [], [], []

    print("\n--- Per-Class Performance Metrics ---")
    print("-" * 75)
    header = f"{'Class':<20} {'TP':<5} {'FP':<5} {'FN':<5} " \
             f"{'Precision':<12} {'Recall':<12} {'F1-score':<12}"
    print(header)
    print("-" * 75)

    for label in sorted(list(all_labels)):
        tp_count, fp_count, fn_count = tp[label], fp[label], fn[label]

        # Precision: Of all the 'X' predictions, how many were right?
        precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) else 0.0
        # Recall: Of all the actual 'X' labels, how many did we find?
        recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) else 0.0
        # F1-score: The harmonic mean of precision and recall.
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        stats = f"{label:<20} {tp_count:<5} {fp_count:<5} {fn_count:<5} " \
                f"{precision:<12.4f} {recall:<12.4f} {f1:<12.4f}"
        print(stats)

    print("-" * 75)
    return precisions, recalls, f1s


def calculate_and_display_final_scores(
    true_data: Dataset,
    pred_data: Dataset
) -> float:
    """
    Calculates and prints precision, recall, and F1-scores.
    """
    common_texts = _align_data(true_data, pred_data)
    if not common_texts:
        print("[ERROR] No common texts; cannot evaluate.")
        return 0.0

    tp, fp, fn = _compute_confusion_counts(true_data, pred_data, common_texts)
    all_labels = set(label for label, _ in true_data) | set(label for label, _ in pred_data)

    precisions, recalls, f1s = _calculate_and_print_metrics(tp, fp, fn, all_labels)

    # Now we calculate the overall performance metrics.
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())

    # Macro averaging treats every single class equally.
    macro_p = sum(precisions) / len(precisions) if precisions else 0.0
    macro_r = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    # Micro averaging aggregates performance across all classes.
    # This method tends to favour the more common classes.
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = 2 * (micro_p * micro_r) / (micro_p + micro_r) if (micro_p + micro_r) else 0.0

    print("\n--- Overall Performance Metrics ---")
    print("-" * 75)
    print(f"Total TP: {total_tp}, Total FP: {total_fp}, Total FN: {total_fn}")
    print(f"Micro-averaged -> P: {micro_p:.4f}, R: {micro_r:.4f}, F1: {micro_f1:.4f}")
    print(f"Macro-averaged -> P: {macro_p:.4f}, R: {macro_r:.4f}, F1: {macro_f1:.4f}")
    print("-" * 75)

    return micro_f1


def main():
    """This is the script's main entry point."""
    args = parse_arguments()
    is_interactive = not (args.true and args.pred)

    true_path, pred_path = args.true, args.pred

    # The script can also run in an interactive mode.
    if is_interactive:
        print("--- Classifier Performance Evaluator ---")
        true_path = true_path or input("Path to the true labels CSV file: ").strip()
        pred_path = pred_path or input("Path to the predicted labels CSV file: ").strip()

    true_data = load_data(true_path)
    pred_data = load_data(pred_path)

    # We can only proceed if both files were loaded.
    if true_data and pred_data:
        f1 = calculate_and_display_final_scores(true_data, pred_data)
        print(f"\nFinal Micro F1-score: {f1:.4f}")


if __name__ == "__main__":
    main()
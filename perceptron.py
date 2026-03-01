"""
A Bespoke Text Classification Perceptron.

This module implements a complete and lightweight Perceptron system.
It was designed specifically for diverse text classification tasks.
It features a TF-IDF-inspired feature selection mechanism.
This selector is designed to find the high-value n-grams.
These chosen n-grams distinguish best between all the classes.
No Scikit-learn or PyTorch is used in this project.
The modular architecture ensures the clean separation of the pipeline stages.

Author: Mehryar
Date: 2025
"""

import argparse
import csv
import math
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

# We define the project's custom type aliases.
DataSample = Tuple[str, str]
Dataset = List[DataSample]
Vocabulary = List[str]
Weights = Dict[str, np.ndarray]

# These are some of the default hyperparameters.
DEFAULT_EPOCHS = 25
DEFAULT_LR = 0.01
MIN_WORD_LEN = 1
TOP_FEATURES = 250
TOP_DISPLAY = 7


def parse_arguments() -> argparse.Namespace:
    """This function parses all the command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Perceptron text classifier."
    )
    parser.add_argument(
        "--train",
        type=str,
        help="Path to the training CSV."
    )
    parser.add_argument(
        "--val",
        type=str,
        help="Path to the validation CSV."
    )
    parser.add_argument(
        "--test",
        type=str,
        help="Path to the test CSV."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of total training epochs."
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help="The learning rate for training."
    )
    return parser.parse_args()


def load_data(file_path: str) -> Dataset:
    """
    This function loads data from the specified CSV file.

    It expects a file having two columns.
    The format should be label,text.
    It returns a simple list of tuples.
    """
    data: Dataset = []
    # An empty path returns an empty list.
    if not file_path:
        return data

    try:
        # We now attempt to open the file.
        with open(file_path, 'r', encoding='utf-8') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                # We confirm each row has two columns.
                # It also must be non-empty.
                if len(row) >= 2 and row[0] and row[1]:
                    data.append((row[0].strip(), row[1].strip()))
        print(f"[INFO] Loaded {len(data)} examples from {file_path}")
    except FileNotFoundError:
        # A missing file is a critical failure.
        print(f"[ERROR] The file at {file_path} was not found.")
        sys.exit(1)

    return data


def _gather_statistics(
    data: Dataset
) -> Tuple[Set[str], Set[str], Dict[str, Counter], Dict[str, int], Dict[str, int]]:
    """A helper that computes corpus-level word statistics."""
    all_words: Set[str] = set()
    labels: Set[str] = set()
    label_word_counts: Dict[str, Counter] = defaultdict(Counter)
    label_doc_counts: Dict[str, int] = defaultdict(int)
    word_doc_counts: Dict[str, int] = defaultdict(int)

    # The first pass collects statistics.
    for label, text in data:
        labels.add(label)
        # The tokenisation is a simple split and length filter.
        words = set(word for word in text.split() if len(word) >= MIN_WORD_LEN)
        all_words.update(words)

        # We count occurrences for the IDF-like score.
        for word in words:
            word_doc_counts[word] += 1

        label_doc_counts[label] += 1
        label_word_counts[label].update(words)

    return all_words, labels, label_word_counts, label_doc_counts, word_doc_counts


def extract_features_vocabulary(data: Dataset) -> Vocabulary:
    """
    Extracts a discriminative vocabulary from the data.
    This uses a bespoke TF-IDF-inspired scoring method.
    It compares a word's frequency within its own class
    to its frequency across all of the other classes.
    This is exactly what makes this feature selection "discriminative".
    """
    print("\n[INFO] Extracting discriminative features...")

    all_words, labels, label_word_counts, label_doc_counts, word_doc_counts = \
        _gather_statistics(data)

    sorted_labels = sorted(list(labels))
    print(f"[INFO] Found {len(sorted_labels)} classes: {', '.join(sorted_labels)}")
    print(f"[INFO] The initial vocabulary size is: {len(all_words)}")

    discriminative_words: Set[str] = set()

    # This second pass calculates the discriminative scores.
    for label in sorted_labels:
        word_scores = {}
        total_other_docs = sum(label_doc_counts[e] for e in sorted_labels if e != label)

        for word in all_words:
            # This is the Term Frequency (TF) in this class.
            label_count = label_word_counts[label][word]
            # The words not in this class are just skipped.
            if label_count == 0:
                continue

            # The term frequency is normalised by the document count.
            tf = label_count / label_doc_counts[label]

            # Now we count its appearances in all other classes.
            other_count = word_doc_counts[word] - label_count

            # Here is the custom IDF.
            # It measures how rare a word is outside of this class.
            if other_count == 0:
                # We apply a large boost for truly exclusive words.
                idf = 10.0
            else:
                # The log smooths the score for the frequent words.
                idf = math.log(total_other_docs / (other_count + 1))

            # The final score combines the TF and IDF calculations.
            word_scores[word] = tf * idf

        # We select the top words with the highest scores.
        top_words = sorted(
            word_scores.items(), key=lambda x: x[1], reverse=True
        )[:TOP_FEATURES]

        # We should log these top words for manual inspection.
        display_str = ", ".join([f"{w} ({s:.2f})" for w, s in top_words[:TOP_DISPLAY]])
        print(f"  -> The top features for '{label}': {display_str}")

        # Let's add these wonderful words to our final set.
        discriminative_words.update([word for word, _ in top_words])

    final_vocab = sorted(list(discriminative_words))
    print(f"[INFO] The final discriminative vocabulary size: {len(final_vocab)}")
    return final_vocab


def text_to_vector(text: str, word_to_idx: Dict[str, int]) -> np.ndarray:
    """
    This function converts a string into a binary vector.
    This is basically a binary bag-of-words model.
    A bias term is always appended at the end.
    """
    feature_size = len(word_to_idx) + 1
    # We first create a simple set of words from the text.
    words = set(word for word in text.split() if len(word) >= MIN_WORD_LEN)
    features = np.zeros(feature_size)

    # We iterate over the words in the current text.
    for word in words:
        # If a word is in our vocabulary, we will mark it.
        if word in word_to_idx:
            features[word_to_idx[word]] = 1

    # We add a bias term to the feature vector.
    # This helps the model learn all the class priors.
    features[-1] = 1.0
    return features


def train_model(
    train_data: Dataset,
    val_data: Dataset,
    vocabulary: Vocabulary,
    epochs: int,
    learning_rate: float
) -> Weights:
    """
    This function trains the Perceptron model using training data.
    """
    print("\n[INFO] Starting the training process now...")

    # First, we set up our training environment.
    word_to_idx = {word: idx for idx, word in enumerate(vocabulary)}
    labels = sorted(list(set(label for label, _ in train_data)))

    # We initialise the weights for each class with zeroes.
    feature_size = len(vocabulary) + 1  # Plus one for the bias.
    weights: Weights = {label: np.zeros(feature_size) for label in labels}

    best_val_accuracy = 0.0
    best_weights: Optional[Weights] = None

    # The training loop iterates over a number of epochs.
    for epoch in range(epochs):
        # Shuffling data with each epoch.
        random.shuffle(train_data)
        correct = 0
        total = 0

        # We now process each sample in our training data.
        for label, text in train_data:
            features = text_to_vector(text, word_to_idx)

            # The model will now predict the class.
            scores = {e: np.dot(weights[e], features) for e in labels}
            predicted_label = max(scores, key=scores.get)

            # This is the Perceptron learning in action.
            # It updates weights only when a mistake is made.
            if predicted_label != label:
                # It rewards the correct class by increasing its weights.
                weights[label] += learning_rate * features
                # It penalises the incorrect class by decreasing its weights.
                weights[predicted_label] -= learning_rate * features
            else:
                correct += 1
            total += 1

        train_accuracy = correct / total if total > 0 else 0.0
        print(f"  Epoch {epoch + 1:02d}/{epochs} | "
              f"Training Accuracy: {train_accuracy:.4f}", end="")

        # We should now evaluate performance using the validation data.
        if val_data:
            val_correct = 0
            for true_label, text in val_data:
                features = text_to_vector(text, word_to_idx)
                scores = {e: np.dot(weights[e], features) for e in labels}
                if max(scores, key=scores.get) == true_label:
                    val_correct += 1

            val_accuracy = val_correct / len(val_data)
            print(f" | Validation Accuracy: {val_accuracy:.4f}")

            # We save the best weights based on validation accuracy.
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_weights = {e: w.copy() for e, w in weights.items()}
            else:
                pass
        else:
            print("")  # Aesthetics.

    if best_weights:
        print(f"\n[INFO] Training complete. Best validation accuracy: {best_val_accuracy:.4f}")
        return best_weights

    # Fallback to the final weights if there's no validation.
    return weights


def predict_and_save(
    data: Dataset,
    weights: Weights,
    vocabulary: Vocabulary,
    source_name: str,
    output_path: Optional[str] = None
):
    """
    This makes predictions on a dataset and saves them.
    """
    if not data:
        # We cannot predict on an empty dataset.
        return

    print(f"\n[INFO] Making predictions on {len(data)} "
          f"examples from '{source_name}'...")

    word_to_idx = {word: idx for idx, word in enumerate(vocabulary)}
    labels = weights.keys()

    predictions = []
    # We iterate through the dataset to make the predictions.
    for _, text in data:
        features = text_to_vector(text, word_to_idx)
        scores = {e: np.dot(weights[e], features) for e in labels}
        predicted_label = max(scores, key=scores.get)
        predictions.append([predicted_label, text])

    # We generate an output path if none is given.
    if not output_path:
        output_path = f"{source_name}-p.csv"

    try:
        # Creating a new output file.
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            csv_writer = csv.writer(file)
            csv_writer.writerows(predictions)
        print(f"[INFO] Predictions have been saved to: {output_path}")
    except IOError as e:
        print(f"[ERROR] Failed to write the predictions: {e}")


def _get_interactive_paths() -> Tuple[str, str, str]:
    """Gets all the required file paths from the user."""
    print("--- A Bespoke Text Classification Perceptron ---")
    train_path = input("Path to the training CSV: ").strip()
    val_path = input("Path to the validation CSV file (optional): ").strip()
    test_path = input("Path to the test CSV file (optional): ").strip()
    return train_path, val_path, test_path


def _run_interactive_prediction(
    train_data: Dataset,
    val_data: Dataset,
    weights: Weights,
    vocabulary: Vocabulary
):
    """A small interactive menu for making predictions."""
    if val_data:
        choice = input("\nNo test file given; make predictions on validation set? (y/n): ").lower()
        if choice == 'y':
            predict_and_save(val_data, weights, vocabulary, "validation_set")

    print("\n--- The Prediction Menu ---")
    print("1. Predict on the training data (for a sanity check)")
    print("2. Predict on a new file")
    print("3. Exit the program")
    choice = input("Enter your choice: ").strip()

    if choice == '1':
        predict_and_save(train_data, weights, vocabulary, "train_set_sanity")
    elif choice == '2':
        new_path = input("Path to the CSV file: ").strip()
        new_data = load_data(new_path)
        if new_data:
            base = os.path.splitext(os.path.basename(new_path))[0]
            predict_and_save(new_data, weights, vocabulary, base)


def main():
    """This function is the main entry point."""
    args = parse_arguments()
    is_interactive = not args.train

    if is_interactive:
        train_path, val_path, test_path = _get_interactive_paths()
    else:
        train_path, val_path, test_path = args.train, args.val, args.test

    # Now we begin loading all the data.
    train_data = load_data(train_path)
    val_data = load_data(val_path) if val_path else []

    if not train_data:
        print("[ERROR] No training data was provided. Exiting now.")
        return

    # This is the main pipeline execution order.
    vocabulary = extract_features_vocabulary(train_data)
    model_weights = train_model(
        train_data,
        val_data,
        vocabulary,
        epochs=args.epochs,
        learning_rate=args.lr
    )

    # This is the final prediction phase of our script.
    if test_path:
        test_data = load_data(test_path)
        base = os.path.splitext(os.path.basename(test_path))[0]
        predict_and_save(test_data, model_weights, vocabulary, base)
    elif is_interactive:
        _run_interactive_prediction(train_data, val_data, model_weights, vocabulary)
    elif val_data:  # Non-interactive and no test, but val exists.
        predict_and_save(val_data, model_weights, vocabulary, "validation_set")


if __name__ == "__main__":
    main()
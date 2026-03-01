# A Bespoke Text Classification Perceptron

This project is a simple yet highly modular text classification system.
It was built for multi-class text classification.
I built it entirely from scratch without heavy frameworks.
This was done to deepen my own understanding of the process.
It focuses on elegant feature engineering and algorithmic optimisation.

## Overview

This is my implementation of a multi-class Perceptron classifier.
It uses only Python and the wonderful NumPy library.
Its most notable feature is a bespoke feature selector.
This method finds words that are most characteristic of each class.
It gives the simple Perceptron a surprisingly powerful edge.
The entire pipeline was built to be quite transparent.
It is modular, and as simple as I could make it.

**The Tech Stack:** Python, NumPy, and a little bit of Regex.

## Features

- **Built from Scratch:** A pure Python and NumPy implementation offers great clarity.
- **Custom Feature Engineering:** A bespoke TF-IDF-inspired algorithm finds discriminative words.
- **A Modular Architecture:** There is a clean separation of concerns for every single stage.

## The Project's Structure

This project contains four simple, elegant, and modular scripts.

- `perceptron.py`: The project's heart, with the single Perceptron.
- `normaliser.py`: A utility for preprocessing and cleaning raw text data.
- `randomiser.py`: A tool for creating a random baseline dataset justfor comparison.
- `evaluator.py`: The tool for calculating detailed performance metrics.
- `data/sample.csv`: A small dataset is provided to demonstrate the system.

## How to Use This System

You will need **Python 3.x** and **NumPy** installed.
All the scripts can be run with command-line arguments.
They also work interactively if no arguments are given.

Here is a typical workflow:

### 1. Normalise Your Data

First, you should clean and normalise your raw dataset.
The `normaliser.py` will handle this.
It creates a new file with a `-n` suffix.

```bash
python3 normaliser.py --input data/sample.csv --display 5
```

This command creates a new file: `sample-n.csv`.

### 2. Train the Perceptron

Next, you can train the Perceptron on normalised data.
Providing a validation set is also possible and recommended to help avoid overfitting.
The model then saves the version with the best validation score.

```bash
# We use the normalised sample for training and validation
python3 perceptron.py --train sample-n.csv --val sample-n.csv --epochs 25
```

This runs the training process and saves the predictions.
The predictions will be in a file named `sample-n-p.csv`.

### 3. Evaluate the Performance

Finally, you can evaluate the model's performance.
The `evaluator.py` script provides a detailed report.
It compares predictions against the true labels.

```bash
python3 evaluator.py --true sample-n.csv --pred validation_set-p.csv
```

### 4. A Random Baseline

A good model should always beat a random baseline.
The `randomiser.py` script just shuffles all the dataset labels.
This quickly creates a control dataset to test, preserving the original label distribution.

```bash
python3 randomiser.py --input sample-n.csv
```

This command creates a new file: `sample-n-r.csv`.

## A Note on the Algorithm

The feature selection uses a custom formula.
The formula is: $Score(w, c) = TF(w, c) \times IDF(w, \neg c)$

Where:
- $TF(w, c)$ is the term frequency of a word $w$ within class $c$.
- $IDF(w, \neg c)$ is an IDF of the word $w$ calculated against documents *not* in class $c$.

This approach purposefully highlights words that are very frequent.
Especially if they are frequent in one particular class.
But quite rare everywhere else, thus making them discriminative.
I think this is a very beautifully simple idea.
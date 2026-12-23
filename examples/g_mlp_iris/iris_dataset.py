#!/usr/bin/env python3

"""
@file iris_dataset.py

@brief Generate the embedded Iris dataset as train/test CSVs.

@date December, 2026
@author Gino Francesco Bogo
@copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
@version 1.0.0
"""

import argparse
import random
import time
from pathlib import Path

# -----------------------------------------------------------------------------
# Canonical Iris data (UCI Machine Learning Repository)
#
# One record per line: sepal length, sepal width, petal length, petal width
# (all in cm) and the species name. The values are hard-coded here, so the
# dataset can be regenerated without any download.
# -----------------------------------------------------------------------------

IRIS_DATA = """
5.1,3.5,1.4,0.2,Iris-setosa
4.9,3.0,1.4,0.2,Iris-setosa
4.7,3.2,1.3,0.2,Iris-setosa
4.6,3.1,1.5,0.2,Iris-setosa
5.0,3.6,1.4,0.2,Iris-setosa
5.4,3.9,1.7,0.4,Iris-setosa
4.6,3.4,1.4,0.3,Iris-setosa
5.0,3.4,1.5,0.2,Iris-setosa
4.4,2.9,1.4,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
5.4,3.7,1.5,0.2,Iris-setosa
4.8,3.4,1.6,0.2,Iris-setosa
4.8,3.0,1.4,0.1,Iris-setosa
4.3,3.0,1.1,0.1,Iris-setosa
5.8,4.0,1.2,0.2,Iris-setosa
5.7,4.4,1.5,0.4,Iris-setosa
5.4,3.9,1.3,0.4,Iris-setosa
5.1,3.5,1.4,0.3,Iris-setosa
5.7,3.8,1.7,0.3,Iris-setosa
5.1,3.8,1.5,0.3,Iris-setosa
5.4,3.4,1.7,0.2,Iris-setosa
5.1,3.7,1.5,0.4,Iris-setosa
4.6,3.6,1.0,0.2,Iris-setosa
5.1,3.3,1.7,0.5,Iris-setosa
4.8,3.4,1.9,0.2,Iris-setosa
5.0,3.0,1.6,0.2,Iris-setosa
5.0,3.4,1.6,0.4,Iris-setosa
5.2,3.5,1.5,0.2,Iris-setosa
5.2,3.4,1.4,0.2,Iris-setosa
4.7,3.2,1.6,0.2,Iris-setosa
4.8,3.1,1.6,0.2,Iris-setosa
5.4,3.4,1.5,0.4,Iris-setosa
5.2,4.1,1.5,0.1,Iris-setosa
5.5,4.2,1.4,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
5.0,3.2,1.2,0.2,Iris-setosa
5.5,3.5,1.3,0.2,Iris-setosa
4.9,3.1,1.5,0.1,Iris-setosa
4.4,3.0,1.3,0.2,Iris-setosa
5.1,3.4,1.5,0.2,Iris-setosa
5.0,3.5,1.3,0.3,Iris-setosa
4.5,2.3,1.3,0.3,Iris-setosa
4.4,3.2,1.3,0.2,Iris-setosa
5.0,3.5,1.6,0.6,Iris-setosa
5.1,3.8,1.9,0.4,Iris-setosa
4.8,3.0,1.4,0.3,Iris-setosa
5.1,3.8,1.6,0.2,Iris-setosa
4.6,3.2,1.4,0.2,Iris-setosa
5.3,3.7,1.5,0.2,Iris-setosa
5.0,3.3,1.4,0.2,Iris-setosa
7.0,3.2,4.7,1.4,Iris-versicolor
6.4,3.2,4.5,1.5,Iris-versicolor
6.9,3.1,4.9,1.5,Iris-versicolor
5.5,2.3,4.0,1.3,Iris-versicolor
6.5,2.8,4.6,1.5,Iris-versicolor
5.7,2.8,4.5,1.3,Iris-versicolor
6.3,3.3,4.7,1.6,Iris-versicolor
4.9,2.4,3.3,1.0,Iris-versicolor
6.6,2.9,4.6,1.3,Iris-versicolor
5.2,2.7,3.9,1.4,Iris-versicolor
5.0,2.0,3.5,1.0,Iris-versicolor
5.9,3.0,4.2,1.5,Iris-versicolor
6.0,2.2,4.0,1.0,Iris-versicolor
6.1,2.9,4.7,1.4,Iris-versicolor
5.6,2.9,3.6,1.3,Iris-versicolor
6.7,3.1,4.4,1.4,Iris-versicolor
5.6,3.0,4.5,1.5,Iris-versicolor
5.8,2.7,4.1,1.0,Iris-versicolor
6.2,2.2,4.5,1.5,Iris-versicolor
5.6,2.5,3.9,1.1,Iris-versicolor
5.9,3.2,4.8,1.8,Iris-versicolor
6.1,2.8,4.0,1.3,Iris-versicolor
6.3,2.5,4.9,1.5,Iris-versicolor
6.1,2.8,4.7,1.2,Iris-versicolor
6.4,2.9,4.3,1.3,Iris-versicolor
6.6,3.0,4.4,1.4,Iris-versicolor
6.8,2.8,4.8,1.4,Iris-versicolor
6.7,3.0,5.0,1.7,Iris-versicolor
6.0,2.9,4.5,1.5,Iris-versicolor
5.7,2.6,3.5,1.0,Iris-versicolor
5.5,2.4,3.8,1.1,Iris-versicolor
5.5,2.4,3.7,1.0,Iris-versicolor
5.8,2.7,3.9,1.2,Iris-versicolor
6.0,2.7,5.1,1.6,Iris-versicolor
5.4,3.0,4.5,1.5,Iris-versicolor
6.0,3.4,4.5,1.6,Iris-versicolor
6.7,3.1,4.7,1.5,Iris-versicolor
6.3,2.3,4.4,1.3,Iris-versicolor
5.6,3.0,4.1,1.3,Iris-versicolor
5.5,2.5,4.0,1.3,Iris-versicolor
5.5,2.6,4.4,1.2,Iris-versicolor
6.1,3.0,4.6,1.4,Iris-versicolor
5.8,2.6,4.0,1.2,Iris-versicolor
5.0,2.3,3.3,1.0,Iris-versicolor
5.6,2.7,4.2,1.3,Iris-versicolor
5.7,3.0,4.2,1.2,Iris-versicolor
5.7,2.9,4.2,1.3,Iris-versicolor
6.2,2.9,4.3,1.3,Iris-versicolor
5.1,2.5,3.0,1.1,Iris-versicolor
5.7,2.8,4.1,1.3,Iris-versicolor
6.3,3.3,6.0,2.5,Iris-virginica
5.8,2.7,5.1,1.9,Iris-virginica
7.1,3.0,5.9,2.1,Iris-virginica
6.3,2.9,5.6,1.8,Iris-virginica
6.5,3.0,5.8,2.2,Iris-virginica
7.6,3.0,6.6,2.1,Iris-virginica
4.9,2.5,4.5,1.7,Iris-virginica
7.3,2.9,6.3,1.8,Iris-virginica
6.7,2.5,5.8,1.8,Iris-virginica
7.2,3.6,6.1,2.5,Iris-virginica
6.5,3.2,5.1,2.0,Iris-virginica
6.4,2.7,5.3,1.9,Iris-virginica
6.8,3.0,5.5,2.1,Iris-virginica
5.7,2.5,5.0,2.0,Iris-virginica
5.8,2.8,5.1,2.4,Iris-virginica
6.4,3.2,5.3,2.3,Iris-virginica
6.5,3.0,5.5,1.8,Iris-virginica
7.7,3.8,6.7,2.2,Iris-virginica
7.7,2.6,6.9,2.3,Iris-virginica
6.0,2.2,5.0,1.5,Iris-virginica
6.9,3.2,5.7,2.3,Iris-virginica
5.6,2.8,4.9,2.0,Iris-virginica
7.7,2.8,6.7,2.0,Iris-virginica
6.3,2.7,4.9,1.8,Iris-virginica
6.7,3.3,5.7,2.1,Iris-virginica
7.2,3.2,6.0,1.8,Iris-virginica
6.2,2.8,4.8,1.8,Iris-virginica
6.1,3.0,4.9,1.8,Iris-virginica
6.4,2.8,5.6,2.1,Iris-virginica
7.2,3.0,5.8,1.6,Iris-virginica
7.4,2.8,6.1,1.9,Iris-virginica
7.9,3.8,6.4,2.0,Iris-virginica
6.4,2.8,5.6,2.2,Iris-virginica
6.3,2.8,5.1,1.5,Iris-virginica
6.1,2.6,5.6,1.4,Iris-virginica
7.7,3.0,6.1,2.3,Iris-virginica
6.3,3.4,5.6,2.4,Iris-virginica
6.4,3.1,5.5,1.8,Iris-virginica
6.0,3.0,4.8,1.8,Iris-virginica
6.9,3.1,5.4,2.1,Iris-virginica
6.7,3.1,5.6,2.4,Iris-virginica
6.9,3.1,5.1,2.3,Iris-virginica
5.8,2.7,5.1,1.9,Iris-virginica
6.8,3.2,5.9,2.3,Iris-virginica
6.7,3.3,5.7,2.5,Iris-virginica
6.7,3.0,5.2,2.3,Iris-virginica
6.3,2.5,5.0,1.9,Iris-virginica
6.5,3.0,5.2,2.0,Iris-virginica
6.2,3.4,5.4,2.3,Iris-virginica
5.9,3.0,5.1,1.8,Iris-virginica
"""

# Measurement ranges of the canonical dataset, used for min-max normalization.
FEATURE_MIN = [4.3, 2.0, 1.0, 0.1]
FEATURE_MAX = [7.9, 4.4, 6.9, 2.5]

# Species in one-hot order (output index).
SPECIES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]


def get_input(prompt, default=None, validate=None):
    """Get user input with validation and default value."""
    while True:
        try:
            value = input(prompt)
            if not value and default is not None:
                return default
            value = validate(value) if validate else value
            return value
        except (ValueError, TypeError) as e:
            print(f"Error: {e}")


def validate_positive_int(value):
    """Validate that a value is a positive integer."""
    value = int(value)
    if value <= 0:
        raise ValueError("Value must be a positive integer")
    return value


def validate_float_range(value, min_val=0.0, max_val=0.5):
    """Validate that a float is within a specified range."""
    value = float(value)
    if not (min_val <= value < max_val):
        raise ValueError(f"Value must be in the range [{min_val}, {max_val})")
    return value


def load_records():
    """Parse the embedded data into (features, label) records."""
    records = []

    for line in IRIS_DATA.strip().splitlines():
        values = line.strip().split(",")
        features = [float(x) for x in values[:4]]
        label = SPECIES.index(values[4])
        records.append((features, label))

    return records


def normalize(features):
    """Scale each measurement from its canonical range to [0.0, 1.0]."""
    normalized = []

    for i, value in enumerate(features):
        scale = FEATURE_MAX[i] - FEATURE_MIN[i]
        normalized.append((value - FEATURE_MIN[i]) / scale)

    return normalized


def encode_label(label):
    """One-hot encode a species index for the 3-neuron output layer."""
    output = [0] * len(SPECIES)
    output[label] = 1
    return output


def generate_train_dataset(records, size, noise_max):
    """Draw class-balanced samples and jitter their normalized inputs."""
    by_label = []

    for label in range(len(SPECIES)):
        by_label.append([record for record in records if record[1] == label])

    inputs = []
    outputs = []

    for i in range(size):
        features, label = random.choice(by_label[i % len(by_label)])

        noisy = [
            max(0.0, min(1.0, x + random.uniform(-noise_max, noise_max)))
            for x in normalize(features)
        ]

        inputs.append(noisy)
        outputs.append(encode_label(label))

    return inputs, outputs


def generate_test_dataset(records):
    """Return the canonical records normalized, without any noise."""
    inputs = [normalize(features) for features, _ in records]
    outputs = [encode_label(label) for _, label in records]
    return inputs, outputs


def save_dataset(inputs, outputs, dataset_file, outputs_file):
    """Save the generated samples to files."""
    Path(dataset_file).parent.mkdir(parents=True, exist_ok=True)
    Path(outputs_file).parent.mkdir(parents=True, exist_ok=True)

    with open(dataset_file, "w") as f:
        f.writelines(", ".join(f"{x:.4f}" for x in sample) + "\n" for sample in inputs)

    with open(outputs_file, "w") as f:
        f.writelines(", ".join(map(str, sample)) + "\n" for sample in outputs)


def main():
    parser = argparse.ArgumentParser(
        description="Generate an Iris dataset. A missing size or jitter value is prompted for interactively."
    )
    parser.add_argument("--size", type=int, help="Training dataset size")
    parser.add_argument(
        "--noise-max", type=float, help="Maximum input jitter, 0.0 <= value < 0.5"
    )
    parser.add_argument(
        "--dataset-file",
        default="mlp_dataset.set1",
        help="Training dataset filename (default: mlp_dataset.set1)",
    )
    parser.add_argument(
        "--outputs-file",
        default="mlp_outputs.set1",
        help="Training outputs filename (default: mlp_outputs.set1)",
    )
    parser.add_argument(
        "--test-dataset-file",
        default="mlp_dataset.set2",
        help="Test dataset filename (default: mlp_dataset.set2)",
    )
    parser.add_argument(
        "--test-outputs-file",
        default="mlp_outputs.set2",
        help="Test outputs filename (default: mlp_outputs.set2)",
    )
    parser.add_argument("--seed", type=int, help="Random seed (default: current time)")
    args = parser.parse_args()

    if args.size is not None and args.size <= 0:
        parser.error("--size must be a positive integer")
    if args.noise_max is not None and not (0.0 <= args.noise_max < 0.5):
        parser.error("--noise-max must be in [0.0, 0.5)")

    # Seed random number generator
    random.seed(args.seed if args.seed is not None else time.time())

    # Display presentation
    print("\n")
    print(" ===================================")
    print("  Iris Flower Dataset Generator")
    print(" ===================================")
    print("\n")
    print(" This script generates a dataset for training a neural network to")
    print(" classify Iris flowers from four measurements: sepal length, sepal")
    print(" width, petal length and petal width. Inputs are min-max normalized")
    print(" to [0.0, 1.0]; outputs are one-hot encoded species.")
    print("\n")
    print(" Species: Iris-setosa, Iris-versicolor, Iris-virginica")
    print("\n")

    # Get user inputs (command-line values take precedence over prompts)
    print(" Parameters:")
    print(" ----------")
    size = (
        args.size
        if args.size is not None
        else get_input(
            " Enter training dataset size (positive integer): ",
            validate=validate_positive_int,
        )
    )

    noise_max = (
        args.noise_max
        if args.noise_max is not None
        else get_input(
            " Enter maximum input jitter (0.0 <= value < 0.5) (default: 0.02): ",
            default="0.02",
            validate=lambda x: validate_float_range(x, 0.0, 0.5),
        )
    )

    dataset_file = args.dataset_file
    outputs_file = args.outputs_file
    test_dataset_file = args.test_dataset_file
    test_outputs_file = args.test_outputs_file

    print("\n")
    print(" Generating files...")

    # Generate and save the files
    records = load_records()

    train_inputs, train_outputs = generate_train_dataset(records, size, noise_max)
    test_inputs, test_outputs = generate_test_dataset(records)

    save_dataset(train_inputs, train_outputs, dataset_file, outputs_file)
    save_dataset(test_inputs, test_outputs, test_dataset_file, test_outputs_file)

    print("\n")
    print(" Files generated successfully!")
    print(f" Training set: {size} samples")
    print(f" - dataset file: {dataset_file}")
    print(f" - outputs file: {outputs_file}")
    print(f" Test set: {len(test_inputs)} samples")
    print(f" - dataset file: {test_dataset_file}")
    print(f" - outputs file: {test_outputs_file}")


if __name__ == "__main__":
    main()

# -----------------------------------------------------------------------------
# End of File

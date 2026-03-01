#!/bin/bash
# This script sets up a Python virtual environment for the project.
# It creates a 'venv' directory and installs all dependencies.

set -e

VENV_DIR="/venvs/TextClassificationPerceptron"

echo "--- Text Classification Perceptron Environment Setup ---"

# Check for Python 3.8+
if ! command -v python3 &> /dev/null
then
    echo "[ERROR] python3 could not be found; please install Python 3.8+."
    exit 1
fi

echo ""
echo "=== Step 1: Creating a new virtual environment ==="
if [ -d "$VENV_DIR" ]; then
    echo "[INFO] An old environment was found; removing it."
    rm -rf "$VENV_DIR"
fi
python3 -m venv "$VENV_DIR"
echo "Virtual environment has been created at: $VENV_DIR"

echo ""
echo "=== Step 2: Activating the new virtual environment ==="
source "$VENV_DIR/bin/activate"
echo "Virtual environment activated."

echo ""
echo "=== Step 3: Installing the required Python packages ==="
echo "[INFO] Installing the required dependencies now..."
pip install -r requirements.txt

echo ""
echo "=== Step 4: Verifying the installation ==="
python -c "
import numpy
import sys
print(f'Python version: {sys.version.split()[0]}')
print(f'NumPy version: {numpy.__version__}')
"
echo "[INFO] Verification completed successfully."

echo ""
echo "=== SETUP IS COMPLETE ==="
echo "To (re-)activate the environment manually, please run:"
echo "source $VENV_DIR/bin/activate"
echo "---"

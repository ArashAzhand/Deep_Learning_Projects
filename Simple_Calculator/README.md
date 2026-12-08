# Simple Calculator (Neural Network Addition)

This project implements a small neural network in PyTorch that learns to add two numbers (`y = x1 + x2`). The goal is to practice building a complete PyTorch workflow from scratch: synthetic data generation, `TensorDataset` and `DataLoader` setup, model definition, training and validation loops, evaluation, and interactive inference.

## Overview

Instead of hardcoding addition, a lightweight feedforward network is trained on pairs of integers and their sums. After 100 epochs, the model converges close to zero error on the held-out test set and generalizes reasonably well even to numbers well outside its training range.

## Dataset

- **Size**: 400 randomly generated integer pairs `(x1, x2)` sampled uniformly from `[-10, 10)`.
- **Target**: Exact sum `y = x1 + x2`.
- **Split**:
  - Training set: 280 samples (70%)
  - Validation set: 60 samples (15%)
  - Test set: 60 samples (15%)

All splits are converted to `float32` tensors and loaded in mini-batches of size 8.

## Model and Training

The model (`SimpleAddModel`) is a two-layer fully connected network:

- Input layer: `Linear(2, 4)` followed by `ReLU`
- Output layer: `Linear(4, 1)`

Training configuration:

- **Loss function**: Mean Squared Error (`MSELoss`)
- **Optimizer**: Stochastic Gradient Descent (`SGD`) with learning rate `0.01`
- **Epochs**: 100
- **Device**: Uses CUDA automatically if a GPU is available, otherwise falls back to CPU

## Results

After 100 epochs of training:

- **Final Training MSE**: `0.000064`
- **Final Validation MSE**: `0.000027`
- **Test MSE**: `0.000049`

Sample test set predictions match the true sums within about `0.01` to `0.03`. When tested on out-of-range inputs far beyond `[-10, 10)`, the model continues to track the linear relationship closely (for example, predicting `200.20` for `100 + 100`, `-999.09` for `-400 + -600`, and `11509.84` for `1500 + 10000`), with only slight drift at very large magnitudes.

## Files

- `main.ipynb` — Full implementation, training/validation loss curve, test evaluation, out-of-range check, and an interactive calculator loop.
- `README.md` — Project overview and usage instructions.

## Getting Started

1. Clone the repository and navigate to this project folder:

   ```bash
   git clone https://github.com/ArashAzhand/Deep_Learning_Projects.git
   cd Deep_Learning_Projects/Simple_Calculator
   ```

2. Install the required packages:

   ```bash
   pip install torch numpy scikit-learn matplotlib jupyter
   ```

3. Open and run the notebook:

   ```bash
   jupyter notebook main.ipynb
   ```

4. Run the final cell to test the model interactively by entering any two numbers (type `q` or press Enter to stop).

## Ideas for Extending This Project

- Add support for subtraction, multiplication, and division by passing an operation flag alongside the two input numbers.
- Train on continuous floating-point numbers instead of only integers.
- Compare how different activations (or removing ReLU altogether) affect extrapolation error on large inputs.

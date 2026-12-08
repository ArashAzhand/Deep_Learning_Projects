# Simple Calculator (Neural Network Addition and Subtraction)

This project implements a small neural network in PyTorch that learns to both add and subtract two numbers based on a user-selected operation (`+` or `-`). It is designed as a hands-on deep learning exercise covering synthetic data generation, operation conditioning with embeddings, `TensorDataset` and `DataLoader` setup, training and validation loops, evaluation, and interactive inference.

## Overview

Instead of hardcoding arithmetic, an operation-conditioned feedforward network is trained on synthetic examples where each sample contains an operator (`+` or `-`) and two integers. After 150 epochs, the model learns opposite sign weights for the second operand during subtraction versus addition, reaches near-zero error on the test set, and generalizes well beyond its training range.

## Dataset

- **Size**: 800 randomly generated examples (414 addition, 386 subtraction).
- **Inputs**:
  - Operation ID: `0` for `-`, `1` for `+`
  - Two integers `(x1, x2)` sampled uniformly from `[-10, 10)`
- **Target**: `x1 + x2` when the operation is `+`, or `x1 - x2` when the operation is `-`.
- **Split**:
  - Training set: 560 samples (70%)
  - Validation set: 120 samples (15%)
  - Test set: 120 samples (15%)

Operation IDs are stored as `int64` (`torch.long`) tensors and numeric pairs/targets as `float32` tensors, loaded in mini-batches of size 16.

## Model and Training

The model (`SimpleCalculatorModel`) adds a learned operation embedding ahead of a small two-layer network:

- Operation embedding: `nn.Embedding(2, 2)` learns two weights per operator and multiplies them element-wise with `(x1, x2)`
- Hidden layer: `nn.Linear(2, 8)` followed by `ReLU`
- Output layer: `nn.Linear(8, 1)`

Training configuration:

- **Loss function**: Mean Squared Error (`MSELoss`)
- **Optimizer**: `Adam` with learning rate `0.01`
- **Scheduler**: `StepLR` (`step_size=50`, `gamma=0.3`)
- **Epochs**: 150
- **Device**: Uses CUDA automatically if a GPU is available, otherwise falls back to CPU

## Results

After 150 epochs of training:

- **Final Training MSE**: `0.000204`
- **Final Validation MSE**: `0.000288`
- **Test MSE**: `0.000186`

Inspecting the learned embedding weights shows how the network internally distinguishes the two operations:

- `'-'` (id `0`): `[-0.8487, +0.7309]` (opposite signs on `x1` and `x2`)
- `'+'` (id `1`): `[-0.8487, -0.7307]` (matching signs on `x1` and `x2`)

Sample test predictions match the true answers within `0.01`. When tested on out-of-range inputs far beyond `[-10, 10)`, the model continues to track both operations closely (for example, predicting `200.14` for `100 + 100`, `60.16` for `100 - 40`, `-174.85` for `-250 + 75`, `201.66` for `-400 - -600`, `11523.28` for `1500 + 10000`, and `8487.47` for `10000 - 1500`).

## Files

- `main.ipynb` — Full implementation, training/validation loss curve, learned embedding inspection, test evaluation, out-of-range check, and an interactive calculator loop.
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

4. Run the final cell to use the interactive calculator: choose `+` or `-` first, then enter two numbers (type `q` or press Enter to stop).

## Ideas for Extending This Project

- Extend the operation set to support multiplication (`*`) and division (`/`), which require deeper nonlinear interactions than linear weighting alone.
- Train on floating-point inputs in addition to integers.
- Experiment with different embedding or hidden layer sizes and compare extrapolation accuracy on large values.

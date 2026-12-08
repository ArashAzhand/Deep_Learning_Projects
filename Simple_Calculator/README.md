# Simple Neural Network Calculator

A small PyTorch project that trains a feedforward neural network to add two numbers ($y = x_1 + x_2$). Even though addition is trivial to write in regular code, treating it as a regression problem is a clean way to practice building a full PyTorch workflow from scratch: synthetic data generation, train/validation/test splitting, `DataLoader` batching, model definition, training loops, evaluation, and interactive inference.

## Overview

The notebook (`main.ipynb`) walks through the complete pipeline step by step:

1. Generate 400 synthetic integer pairs $(x_1, x_2)$ sampled uniformly from $[-10, 10)$ with targets $y = x_1 + x_2$.
2. Split the dataset into training, validation, and test sets (70% / 15% / 15%).
3. Convert the splits to `float32` PyTorch tensors and wrap them in `TensorDataset` and `DataLoader` objects (batch size 8).
4. Train a compact two-layer neural network using Mean Squared Error (MSE) loss and Stochastic Gradient Descent (SGD).
5. Plot training and validation loss curves, evaluate on the held-out test set, check extrapolation on much larger numbers, and test custom inputs interactively.

## Model Architecture

`SimpleAddModel` is a lightweight multilayer perceptron with 17 trainable parameters:

- Input layer: `Linear(2 -> 4)` followed by `ReLU`
- Output layer: `Linear(4 -> 1)`

## Training Setup

- **Dataset size**: 400 samples (280 train, 60 validation, 60 test)
- **Input range**: integers in $[-10, 10)$
- **Loss function**: `MSELoss`
- **Optimizer**: `SGD` with learning rate `0.01`
- **Batch size**: `8`
- **Epochs**: `100`
- **Device**: Uses CUDA automatically when available, falling back to CPU otherwise

## Results

After 100 epochs, both training and validation losses converge close to zero:

- **Final Training MSE**: `0.000064`
- **Final Validation MSE**: `0.000027`
- **Test MSE**: `0.000049`

Because the network approximates a linear relationship over the positive and negative halves of the input space, it also extrapolates reasonably well outside its $[-10, 10)$ training range. For example, on unseen larger inputs it predicts `300.28` for `100 + 200`, `-174.89` for `-250 + 75`, and `11514.25` for `10000 + 1500` (where a small residual slope error becomes noticeable at larger scales).

## Requirements

- Python 3.9+
- `torch`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `jupyter` (or VS Code with the Jupyter extension)

Install the dependencies with:

```bash
pip install torch numpy scikit-learn matplotlib jupyter
```

## How to Run

1. Open `main.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Run the cells in order from top to bottom to generate the dataset, train the model, view the loss curve, and check test predictions.
3. Run the final interactive cell to type your own pairs of numbers and see the model's predicted sum. Enter `q` at either prompt to exit.

## Ideas for Extending This Project

- Expand the dataset range or mix floating-point values into training to reduce scaling drift during extrapolation.
- Add other operations (subtraction, multiplication, division) by encoding the operator as an extra input feature.
- Compare `SGD` with `Adam` or experiment with removing the `ReLU` activation to see how a purely linear model behaves on the same task.

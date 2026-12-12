# Digit AI

A handwritten digit recognizer built from scratch with NumPy. It trains a small neural network on the MNIST dataset and then predicts the digit in your own image.

## How it works

- **Network:** 784 inputs (28×28 pixels) → 128 hidden neurons (ReLU) → 10 outputs (softmax)
- **Training:** mini-batch gradient descent (batch size 64, learning rate 0.1) with backpropagation written by hand
- **Accuracy:** about 92% on the MNIST test set after 1 epoch, and higher with more epochs

## Project structure

| File | Purpose |
|------|---------|
| `load.py` | Loads the MNIST `.gz` files into NumPy arrays |
| `network.py` | Network creation, ReLU, softmax and the forward pass |
| `train.py` | Trains the network and saves the weights to `brain.npz` |
| `predict.py` | Predicts the digit in an image you provide |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**1. Train** (the number is the epoch count, default 10):

```bash
python train.py 10
```

This prints the progress and test accuracy each round, then saves `brain.npz`.

**2. Predict** a digit from an image:

```bash
python predict.py path/to/image.png
```

Example output:

```
I think it is: 7
```

For best results, use a clear photo or drawing of a single digit with good contrast (dark ink on a light background or the reverse).

## Dataset

[MNIST](http://yann.lecun.com/exdb/mnist/): 60,000 training and 10,000 test images of handwritten digits, included as `.gz` files.

## Requirements

- Python 3
- NumPy
- Pillow

## Important note
run train.py atleast once before running predict.py
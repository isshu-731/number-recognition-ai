import numpy as np

def create_network():
  return {
    "w1": np.random.randn(784, 128) * np.sqrt(2/784),
    "b1": np.zeros(128),
    "w2": np.random.randn(128, 10) * np.sqrt(2/128),
    "b2": np.zeros(10)
  }

def relu(x):
  return np.maximum(0, x)

def softmax(x):
  e = np.exp(x - x.max(axis=1, keepdims=True))
  return e/e.sum(axis=1,keepdims = True)

def forward(network, images):
  hidden = relu(images @ network["w1"] + network["b1"])
  output = softmax(hidden @ network["w2"] + network["b2"])
  return hidden, output


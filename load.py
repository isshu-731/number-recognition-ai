import gzip
import numpy as np

def load_images(filename):
  with gzip.open(filename, "rb") as file:
    data = file.read()
  numbers = np.frombuffer(data, dtype=np.uint8, offset=16)
  images = numbers.reshape(-1, 784)
  return images.astype(np.float32) / 255


def load_labels(filename):
  with gzip.open(filename, "rb") as file:
    data = file.read()
  return np.frombuffer(data, dtype = np.uint8, offset = 8)

train_images = load_images("train-images-idx3-ubyte.gz")
train_labels = load_labels("train-labels-idx1-ubyte.gz")
test_images = load_images("t10k-images-idx3-ubyte.gz")
test_labels = load_labels("t10k-labels-idx1-ubyte.gz")
import numpy as np
from load import train_images, train_labels, test_images, test_labels
from network import create_network, forward
import sys

times = int(sys.argv[1]) if len(sys.argv) > 1 else 10
net = create_network()
speed = 0.1

for epoch in range(times):
  order = np.random.permutation(len(train_images))

  for start in range(0, len(order), 64):
    pick = order[start:start+64]
    images = train_images[pick]
    labels = train_labels[pick]

    hidden, output = forward(net, images)
    
    batch_score = (output.argmax(axis=1) == labels).mean() * 100
    print("round", epoch + 1, " iteration", start // 64 + 1, " score:", batch_score)

    error = output.copy()
    error[np.arange(len(labels)), labels] -= 1
    error /= len(labels)
    hidden_error = (error @ net["w2"].T) * (hidden > 0)

    net["w2"] -= speed * (hidden.T @ error)
    net["b2"] -= speed * error.sum(axis=0)
    net["w1"] -= speed * (images.T @ hidden_error)
    net["b1"] -= speed * hidden_error.sum(axis=0)

  guesses = forward(net, test_images)[1].argmax(axis=1)
  score = (guesses == test_labels).mean() * 100
  print("ROUND ",epoch + 1, "SCORE: ", score)

np.savez("brain.npz", **net)
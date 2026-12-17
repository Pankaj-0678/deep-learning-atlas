import numpy as np

X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])
W1 = np.array([[1, -1], [-1, 1]])
W2 = np.array([[1, 1]])
hidden = np.maximum(0, W1 @ X)
print(hidden)
print(W2 @ hidden)

import numpy as np

x = np.array([[1., 2.], [3., 0.], [4., 1.]])
prices = np.array([2., 1.])
minutes = (x * prices).sum(axis=1, keepdims=True)
targets = np.array([4., 7., 8.])
print("All pairs", minutes - targets)
errors = minutes - targets.reshape(3, 1)
print("Matched trips", errors)
print(x.reshape(2, 3), x.T)
print(np.isclose(0.1 + 0.2, 0.3))

import numpy as np

E = np.array([[1., 0.], [0.8, 0.6], [0., 1.]])
ids = np.array([1, 0, 1])
G = np.array([[2., -1.], [1., 3.], [-0.5, 4.]])
S = np.eye(len(E))[ids]
print("Gather", E[ids])
dE = np.zeros_like(E)
np.add.at(dE, ids, G)
print("Gradient", dE)
assert np.allclose(E[ids], S @ E)
assert np.allclose(dE, S.T @ G)
print("Updated table", E - 0.1 * dE)

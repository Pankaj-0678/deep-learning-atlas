import numpy as np

W = np.array([[2., 1.], [3., 2.]])
X = np.array([[3., 1., 4.], [2., 0., 1.]])
Y = W @ X
print(Y)
print(X.T @ W.T)
print(np.linalg.solve(W, Y))
W[1] = 2 * W[0]
print("Remaining independent rows", np.linalg.matrix_rank(W))

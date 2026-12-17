import numpy as np


def loss_grad(X, y, theta):
    error = X @ theta - y
    return np.mean(error ** 2), 2 * X.T @ error / len(y)


X = np.array([[1., 1.], [2., 1.]])
y = np.array([[3.], [5.]])
theta = np.array([[1.], [0.]])
for step in range(500):
    loss, grad = loss_grad(X, y, theta)
    if step == 0:
        print(loss, grad)
    theta -= 0.1 * grad
print("Slope and intercept", theta)
print("At 3 km", np.array([[3., 1.]]) @ theta)

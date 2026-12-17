import numpy as np

# One example per column, one scalar code per example.
x = np.array([[2., 4., 6.], [4., 6., 8.]])
a = np.array([[.5, .5]])
b = np.array([[1.], [.5]])
for step in range(101):
    z = a @ x
    e = b @ z - x
    da = b.T @ e @ x.T / x.shape[1]
    db = e @ z.T / x.shape[1]
    if step in (0, 100):
        print(step, "mean half squared distance", (e*e).sum()/6)
    a, b = a - .005*da, b - .005*db
print("new pair reconstruction", b @ a @ np.array([[3.], [5.]]))

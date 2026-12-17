"""One channel, unit stride, no padding. Check all overlapping paths."""
import numpy as np

def evaluate(x, k, b):
    patches = np.lib.stride_tricks.sliding_window_view(x, k.shape)
    y = (patches * k).sum(axis=(-1, -2)) + b
    dx = np.zeros_like(x)
    dk = np.zeros_like(k)
    for i, j in np.ndindex(y.shape):
        g = y[i, j]  # d(half squared norm)/dy
        dk += g * patches[i, j]
        dx[i:i+k.shape[0], j:j+k.shape[1]] += g * k
    return (y*y).sum()/2, (dx, dk, y.sum())

if __name__ == '__main__':
    print(evaluate(np.array([[1.,3.,2.],[0.,2.,4.]]),
                   np.array([[-1.,1.],[-1.,1.]]), 0.))

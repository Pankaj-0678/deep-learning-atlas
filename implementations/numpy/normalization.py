import numpy as np


def normalize(x, gain, shift, upstream, eps=1e-5, center=True, axis=1):
    def avg(t):
        return t.mean(axis=axis, keepdims=True)

    c = x - avg(x) if center else x
    r = 1 / np.sqrt(avg(c * c) + eps)
    u = r * c
    y = gain * u + shift
    a = upstream * gain
    dx = r * (a - u * avg(a * u))
    if center:
        dx -= avg(dx)
    dgain = (upstream * u).sum(axis=0)
    dshift = upstream.sum(axis=0)
    return y, dx, dgain, dshift


x = np.array([[1., 2., 3.]])
g = np.array([[1., 2., 0.]])
print(normalize(x, np.ones(3), np.zeros(3), g, eps=1/3))

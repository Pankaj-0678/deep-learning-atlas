import numpy as np


def signal(scale, width=64, depth=8):
    rng = np.random.default_rng(16)
    h = rng.normal(size=(width, 32))
    trace = [np.sqrt(np.mean(h ** 2))]
    for _ in range(depth):
        w = rng.normal(0, scale, size=(width, width))
        h = np.maximum(w @ h, 0)
        trace.append(np.sqrt(np.mean(h ** 2)))
    return np.array(trace)


def clip(g, threshold):
    norm = np.linalg.norm(g)
    if not np.isfinite(norm) or threshold <= 0:
        raise ValueError("Expected a finite norm and positive threshold")
    if norm > threshold:
        return g * (threshold / norm)
    return g.copy()


for scale in [0.03, np.sqrt(2 / 64), 0.4]:
    print("Initial scale", scale, "RMS by depth", signal(scale))
print("Clipped", clip(np.array([6., 8.]), 5.))

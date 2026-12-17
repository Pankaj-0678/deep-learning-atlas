import numpy as np


def compress(rows, keep):
    if not 1 <= keep <= min(rows.shape):
        raise ValueError("Choose a valid number of axes")
    mean = rows.mean(axis=0)
    centered = rows - mean
    u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    axes = vt[:keep].T
    scores = centered @ axes
    return mean, axes, scores, singular


rows = np.array([[7., 7.], [3., 3.], [6., 4.], [4., 6.]])
mean, axes, scores, singular = compress(rows, 1)
reconstructed = scores @ axes.T + mean
print("Axis", axes)
print("Scores", scores)
print("Recovered", reconstructed)
print("Retained fraction", singular[0] ** 2 / (singular ** 2).sum())

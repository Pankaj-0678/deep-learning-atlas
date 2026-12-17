"""Train a softmax classifier with manual gradients. Requires numpy, scikit-learn.

E. Alpaydin and C. Kaynak (1998), Optical Recognition of Handwritten Digits,
UCI Machine Learning Repository, https://doi.org/10.24432/C50P49
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
We use the test subset bundled by scikit-learn, resplit it locally, and
divide pixel counts by 16. This is not the original benchmark split.
"""
import numpy as np
from sklearn.datasets import load_digits


def load():
    features, labels = load_digits(return_X_y=True)
    rng = np.random.default_rng(16)
    order = rng.permutation(len(labels))
    # Each column is an 8 by 8 image flattened to 64 values.
    return features[order].T / 16., labels[order]


def objective(w, b, x, y):
    z = w @ x + b
    z -= z.max(axis=0, keepdims=True)
    weights = np.exp(z)
    total = weights.sum(axis=0, keepdims=True)
    cols = np.arange(len(y))
    loss = (np.log(total[0]) - z[y, cols]).mean()
    dz = weights / total
    dz[y, cols] -= 1.
    dz /= len(y)
    return loss, dz @ x.T, dz.sum(axis=1, keepdims=True)


def run(epochs=12):
    x, y = load()
    w, b = np.zeros((10, 64)), np.zeros((10, 1))
    best = float("inf")
    rng = np.random.default_rng(11)
    for epoch in range(epochs):
        order = rng.permutation(1200)
        for start in range(0, len(order), 40):
            batch = order[start:start+40]
            _, dw, db = objective(w, b, x[:, batch], y[batch])
            w -= 0.25 * dw
            b -= 0.25 * db
        valid_loss = objective(w, b, x[:, 1200:1500], y[1200:1500])[0]
        print("Epoch", epoch + 1, "validation loss", valid_loss)
        if valid_loss < best:
            best = valid_loss
            saved = w.copy(), b.copy()

    w, b = saved
    test_labels = y[1500:]
    pred = (w @ x[:, 1500:] + b).argmax(axis=0)
    # Rows are true digits, columns are predictions. Repeated pairs must add.
    counts = np.zeros((10, 10), dtype=int)
    np.add.at(counts, (test_labels, pred), 1)
    accuracy = (pred == test_labels).mean()
    print("Test accuracy", accuracy)
    print("Confusion matrix", counts)
    errors = np.flatnonzero(pred != test_labels)
    if errors.size:
        i = errors[0]
        print("Actual", test_labels[i], "predicted", pred[i])
        print((x[:, 1500 + i] * 16).astype(int).reshape(8, 8))
    return accuracy, counts


if __name__ == "__main__":
    run()

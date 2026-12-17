import numpy as np


def batch_loss(logits, targets):
    # Each column is one example. targets stores one class index per column.
    shifted = logits - logits.max(axis=0, keepdims=True)
    weights = np.exp(shifted)
    total = weights.sum(axis=0, keepdims=True)
    p = weights / total
    cols = np.arange(logits.shape[1])
    loss = (np.log(total[0]) - shifted[targets, cols]).mean()
    grad = p.copy()
    grad[targets, cols] -= 1
    return loss, p, grad / len(cols)


logits = np.array([[1000., 0.], [1000. + np.log(2), -1.], [1000., 2.]])
targets = np.array([1, 2])
print(batch_loss(logits, targets))

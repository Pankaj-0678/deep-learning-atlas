"""Manual full-softmax skip-gram in NumPy. The objective uses one neighbor per pair."""
import numpy as np

FULL = False
rng = np.random.default_rng(43)
sentences = ["sky turns blue", "sea turns blue", "sky looks bright",
             "sea looks bright", "clay feels soft", "wool feels soft",
             "clay stays warm", "wool stays warm"]
tokens = [line.split() for line in sentences]
vocab = sorted({word for line in tokens for word in line})
ids = {word: i for i, word in enumerate(vocab)}

# Window radius one. Each adjacency contributes in both directions.
pairs = []
for line in tokens:
    for a, b in zip(line, line[1:]):
        pairs.extend([(ids[a], ids[b]), (ids[b], ids[a])])
center, context = np.array(pairs).T
v = len(vocab)
width = 8 if FULL else 4
inputs = rng.normal(0, 0.2, (v, width))
outputs = rng.normal(0, 0.2, (v, width))


def objective(a, b):
    h = a[center]  # one row per training pair
    logits = h @ b.T
    logits -= logits.max(axis=1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    loss = -logp[np.arange(len(center)), context].mean()
    score_grad = np.exp(logp)
    score_grad[np.arange(len(center)), context] -= 1
    score_grad /= len(center)
    da = np.zeros_like(a)
    # Multiple occurrences of a center must all contribute to its row.
    np.add.at(da, center, score_grad @ b)
    db = score_grad.T @ h
    return loss, da, db


initial_loss = objective(inputs, outputs)[0]
for step in range(900 if FULL else 250):
    loss, d_inputs, d_outputs = objective(inputs, outputs)
    inputs -= 1.5 * d_inputs
    outputs -= 1.5 * d_outputs

final_loss = objective(inputs, outputs)[0]
print("Training cross-entropy, before and after", initial_loss, final_loss)
for word in ["sky", "clay"]:
    scores = inputs[ids[word]] @ outputs.T
    print(word, "predicts neighbors", [vocab[i] for i in np.argsort(-scores)[:3]])


"""Search a local co-occurrence index with NumPy. No downloaded vocabulary."""
import numpy as np

# First token is the index entry, remaining tokens describe its context.
records = ["maple leaf shade wood", "birch leaf shade bark", "cedar bark wood",
           "otter river swim fur", "beaver river swim wood", "seal swim fur coast"]
entries = [row.split()[0] for row in records]
contexts = [row.split()[1:] for row in records]
features = sorted({token for row in contexts for token in row})
counts = np.array([[row.count(token) for token in features] for row in contexts],
                  dtype=float)
# Reduce the influence of features shared by many entries.
document_frequency = (counts > 0).sum(axis=0)
idf = 1 + np.log((1 + len(entries)) / (1 + document_frequency))
weighted = counts * idf
norms = np.linalg.norm(weighted, axis=1, keepdims=True)
index = weighted / np.maximum(norms, 1e-12)


def search(word, k=2):
    if word not in entries:
        raise ValueError(f"Choose one of {entries}")
    i = entries.index(word)
    scores = index @ index[i]
    scores[i] = -np.inf  # exclude only the queried row
    ranking = np.argsort(-scores, kind="stable")[:min(k, len(entries) - 1)]
    return [(entries[j], round(float(scores[j]), 4)) for j in ranking]


# Hand-defined relevance judgments, used only for evaluation.
groups = [set(entries[:3]), set(entries[3:])]
hits = 0
for word in entries:
    result = search(word)
    print(word, result)
    relevant = next(group for group in groups if word in group)
    hits += sum(name in relevant for name, score in result)
precision = hits / (2 * len(entries))
print("Mean precision at two", precision)


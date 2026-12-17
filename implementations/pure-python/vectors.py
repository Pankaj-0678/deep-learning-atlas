def dot(a, b):
    if len(a) != len(b):
        raise ValueError("Expected one weight per feature")
    total = 0
    for weight, feature in zip(a, b):
        total += weight * feature
    return total


def outer(a, b):
    return [[u * v for v in b] for u in a]


w, x = [2, 1], [3, 2]
print([u * v for u, v in zip(w, x)])
print(dot(w, x))
print(outer(w, x))

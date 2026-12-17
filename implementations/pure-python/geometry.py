from math import sqrt


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm(a):
    return sqrt(dot(a, a))


def cosine(a, b):
    size = norm(a) * norm(b)
    if size == 0:
        raise ValueError("A zero vector has no direction")
    return dot(a, b) / size


def project(a, u):
    if dot(u, u) == 0:
        raise ValueError("Choose a nonzero direction")
    k = dot(a, u) / dot(u, u)
    return [k * x for x in u]


a = [3, 4]
print(cosine(a, [6, 8]), cosine(a, [4, 3]))
print(project(a, [1, 1]))

def loss(x, y):
    return (x * y - 8) ** 2


def gradient(x, y):
    upstream = 2 * (x * y - 8)
    return [upstream * y, upstream * x]


def check(f, point, h=1e-5):
    estimates = []
    for i in range(len(point)):
        left, right = point.copy(), point.copy()
        left[i] -= h
        right[i] += h
        # The star passes the coordinates as separate arguments.
        estimates.append((f(*right) - f(*left)) / (2 * h))
    return estimates


print(gradient(2, 3))
print(check(loss, [2., 3.]))

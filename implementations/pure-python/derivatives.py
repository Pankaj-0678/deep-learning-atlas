def slope(f, x, h):
    if h <= 0:
        raise ValueError("Choose a positive interval")
    return (f(x + h) - f(x - h)) / (2 * h)


def garden(x):
    return (2 * x + 1) ** 2


for step in [0.1, 1e-4, 1e-18]:
    print(step, slope(garden, 1., step))

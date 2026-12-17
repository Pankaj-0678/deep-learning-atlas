from math import sqrt


def trace(method, rate=0.1, steps=20, decay=0.01):
    w = 5.
    m = v = 0.
    path = [w]
    for t in range(1, steps + 1):
        g = w - 3.
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        if method == "gd":
            direction = g
        elif method == "momentum":
            direction = m
        elif method in ("adam", "adamw"):
            corrected_m = m / (1 - 0.9 ** t)
            corrected_v = v / (1 - 0.999 ** t)
            direction = corrected_m / (sqrt(corrected_v) + 1e-8)
            if method == "adamw":
                direction += decay * w
        else:
            raise ValueError("Unknown optimizer")
        w -= rate * direction
        path.append(w)
    return path


for method in ["gd", "momentum", "adam", "adamw"]:
    print(method, trace(method)[::5])

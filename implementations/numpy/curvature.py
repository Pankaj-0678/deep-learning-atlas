"""Run with Python and NumPy. All vectors use shape (2,) in x, y order."""
import numpy as np


def loss(p):
    x, y = p
    return (x * y - 8) ** 2


def gradient(p):
    x, y = p
    return 2 * (x * y - 8) * np.array([y, x])


def hessian(p):
    # Explicit 2 by 2 matrix for comparison with the direct product below.
    x, y = p
    mixed = 4 * x * y - 16
    return np.array([[2 * y**2, mixed], [mixed, 2 * x**2]])


def hvp(p, v):
    """Differentiate the two factors in gradient(p) along v."""
    x, y = p
    a, b = v
    error = x * y - 8
    change = y * a + x * b
    return 2 * change * np.array([y, x]) + 2 * error * np.array([b, a])


def unit(v):
    length = np.linalg.norm(v)
    if length == 0:
        raise ValueError("Choose a nonzero direction.")
    return np.asarray(v, dtype=float) / length


def predictions(p, v, t):
    """Use a unit v to measure t as signed distance."""
    linear = loss(p) + t * (gradient(p) @ v)
    quadratic = linear + 0.5 * t**2 * (v @ hvp(p, v))
    return linear, quadratic, loss(p + t * v)


def differences(p, v, h=1e-3):
    """Check the vector Hv from gradients and the scalar vᵀHv from losses."""
    if h <= 0:
        raise ValueError("The finite difference spacing must be positive.")
    left, right = p - h * v, p + h * v
    product = (gradient(right) - gradient(left)) / (2 * h)
    curvature = (loss(right) - 2 * loss(p) + loss(left)) / h**2
    return product, curvature


if __name__ == "__main__":
    p = np.array([2., 3.])
    v = unit([3., 4.])
    print("gradient", gradient(p), "Hessian", hessian(p), sep="\n")
    print("Hv directly", hvp(p, v), "via matrix", hessian(p) @ v)
    print("slope", gradient(p) @ v, "curvature", v @ hvp(p, v))
    print("distance   first order   second order    actual loss")
    for t in (0.01, 0.1, 0.5, 1., 2.):
        print(f"{t:8.2f}", *(f"{value:13.8f}" for value in predictions(p, v, t)))
    for h in (1e-1, 1e-3, 1e-5, 1e-8):
        product, curvature = differences(p, v, h)
        print("h", h, "estimated Hv", product, "estimated curvature", curvature)

    # All three slices begin at zero gradient. Step one unit along each.
    for point, direction in [([0., 0.], [1, 1]), ([0., 0.], [1, -1]),
                             ([2., 4.], [1, -2])]:
        p, v = np.array(point), unit(direction)
        print("point", p, "direction", v, "curvature", v @ hvp(p, v))
        print("first, second, actual", predictions(p, v, 1.))

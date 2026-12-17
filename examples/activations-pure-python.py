from math import erf, exp, log1p, pi, sqrt, tanh


def curves(z):
    t = exp(-abs(z))
    s = 1 / (1 + t) if z >= 0 else t / (1 + t)
    cdf = (1 + erf(z / sqrt(2))) / 2
    density = exp(-z * z / 2) / sqrt(2 * pi)
    return {
        "sigmoid": (s, s * (1 - s)),
        "tanh": (tanh(z), 1 - tanh(z) ** 2),
        "relu": (max(0, z), float(z > 0)),
        "leaky": (z, 1) if z > 0 else (0.01 * z, 0.01),
        "elu": (z, 1) if z >= 0 else (exp(z) - 1, exp(z)),
        "softplus": (max(z, 0) + log1p(t), s),
        "silu": (z * s, s + z * s * (1 - s)),
        "gelu": (z * cdf, cdf + z * density),
    }


for z in [-2., 0., 2.]:
    print(z, curves(z))

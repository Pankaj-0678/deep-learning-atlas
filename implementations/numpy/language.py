import numpy as np
rng = np.random.default_rng(6)
def distribution(scores, temperature, mass):
    if temperature <= 0 or not 0 < mass <= 1:
        raise ValueError("Temperature must be positive and mass in (0,1].")
    w = np.exp((scores - scores.max())/temperature)
    order = np.argsort(-w)
    cumulative = np.cumsum(w[order]/w.sum())
    w[order[1:][cumulative[:-1] >= mass]] = 0
    return w/w.sum()
scores = np.log([4., 2., 1.])
for t in (.5, 1., 2.):
    p = distribution(scores, t, .8)
    print(t, p, "sampled indices", rng.choice(3, size=10, p=p))

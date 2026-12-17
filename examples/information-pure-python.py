from math import log, isclose


def cross_entropy(p, q):
    for dist in [p, q]:
        if not isclose(sum(dist), 1.0) or min(dist) < 0:
            raise ValueError("Expected a probability distribution")
    score = 0.0
    for weight, forecast in zip(p, q, strict=True):
        if weight > 0:
            if forecast == 0:
                return float("inf")
            score -= weight * log(forecast)
    return score


p, q = [0.75, 0.25], [0.5, 0.5]
entropy = cross_entropy(p, p)
forecast_loss = cross_entropy(p, q)
print(entropy, forecast_loss, forecast_loss - entropy)

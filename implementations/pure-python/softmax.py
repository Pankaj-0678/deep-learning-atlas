from math import exp, log


def softmax_loss(logits, target):
    m = max(logits)
    shifted = [z - m for z in logits]
    weights = [exp(z) for z in shifted]
    total = sum(weights)
    p = [weight / total for weight in weights]
    loss = log(total) - shifted[target]
    dz = p.copy()
    dz[target] -= 1
    return loss, p, dz


def backward(p, upstream):
    dot = sum(a * b for a, b in zip(p, upstream, strict=True))
    return [a * (b - dot) for a, b in zip(p, upstream)]


loss, p, dz = softmax_loss([1000, 1000 + log(2), 1000], 1)
print(loss, p, dz)
print(backward(p, [0., -1 / p[1], 0.]))
print(softmax_loss([0, -1000], 1))

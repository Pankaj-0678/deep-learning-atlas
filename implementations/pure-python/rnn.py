"""Python standard library. Forecast a sequence with one memory number."""
from math import exp, tanh, log


def trace(wx=.5, wh=.8, bh=0., wy=(1., -1.), by=(0., 0.)):
    h = 0.
    history = []
    loss = 0.
    for x, target in [(1, 1), (-1, 0), (1, 1)]:
        old = h
        a = wx * x + wh * old + bh
        h = tanh(a)
        scores = [w * h + b for w, b in zip(wy, by)]
        peak = max(scores)
        mass = [exp(s - peak) for s in scores]
        p = [m / sum(mass) for m in mass]
        step_loss = log(sum(mass)) - (scores[target] - peak)
        loss += step_loss
        history.append((x, target, old, a, h, scores, p, step_loss))
    return loss, history


if __name__ == "__main__":
    total, history = trace()
    print("x, target, previous, a, hidden, scores, probabilities, loss")
    for row in history:
        print(*row)
    print("Total", total)

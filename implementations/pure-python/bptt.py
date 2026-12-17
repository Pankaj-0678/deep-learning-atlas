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


def backward(wx=.5, wh=.8, bh=0., wy=(1., -1.), by=(0., 0.)):
    loss, history = trace(wx, wh, bh, wy, by)
    future = dwx = dwh = dbh = 0.
    dwy, dby = [0., 0.], [0., 0.]
    for x, target, old, a, h, scores, p, _ in reversed(history):
        dy = p.copy()
        dy[target] -= 1
        for j in range(2):
            dwy[j] += dy[j] * h
            dby[j] += dy[j]
        immediate = sum(w * g for w, g in zip(wy, dy))
        da = (immediate + future) * (1 - h*h)
        dwx += da * x
        dwh += da * old
        dbh += da
        future = wh * da
    return loss, [dwx, dwh, dbh, dwy, dby]


if __name__ == "__main__":
    print("Loss and gradients", backward())
    step = 1e-5
    print("Numerical dWhh", (trace(wh=.8+step)[0] - trace(wh=.8-step)[0]) / (2*step))

"""Standard Python. Inspect one memory coordinate without an array library."""
from math import tanh

initial = [[[.1, .4]], [[.2, -.3]], [[-.2, .5]], [[.3, .1]]].copy()
rows = [matrix[0] for matrix in initial]


def sigmoid(score):
    return .5 + .5 * tanh(score / 2)


def evaluate(w=rows, xs=(1., -1., 1.)):
    h = 0.
    cell = 0.
    states = []
    for x in xs:
        def score(i, previous):
            # Bias starts at zero and stays fixed in this demonstration.
            return w[i][0] * previous + w[i][1] * x
        forget = sigmoid(score(0, h))
        write = sigmoid(score(1, h))
        candidate = tanh(score(2, h))
        read = sigmoid(score(3, h))
        cell = forget * cell + write * candidate
        h = read * tanh(cell)
        states.append((forget, write, candidate, read, cell, h))
    return .5 * (h - .2)**2, states


def difference(step=1e-5):
    plus, minus = [r.copy() for r in rows], [r.copy() for r in rows]
    plus[2][1] += step
    minus[2][1] -= step
    return (evaluate(plus)[0] - evaluate(minus)[0]) / (2*step)


if __name__ == "__main__":
    loss, states = evaluate()
    print("Forget, write, candidate, read, cell, hidden")
    for row in states:
        print(row)
    print("Loss", loss, "numerical candidate input gradient", difference())

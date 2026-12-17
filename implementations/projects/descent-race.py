"""Simulate constant-step gradient descent in standard Python 3.10+."""
from math import sqrt


def simulate(rate, steps=20, start=5., curvature=1., momentum=0.):
    # loss = curvature * (w - 3)^2 / 2. Record the starting point too.
    w, velocity = start, 0.
    path = []
    for step in range(steps + 1):
        gap = w - 3.
        path.append((step, w, 0.5 * curvature * gap * gap))
        if step == steps:
            break
        gradient = curvature * gap
        velocity = momentum * velocity + gradient
        w -= rate * velocity
    return path


def report(path):
    hits = [step for step, w, loss in path if abs(w - 3.) < 0.01]
    rms_gap = sqrt(sum((w - 3.) ** 2 for step, w, loss in path) / len(path))
    print("First step inside tolerance", min(hits, default="never"))
    print("RMS distance along path", rms_gap, "final loss", path[-1][-1])
    # Text trace. One character is 1/4 unit, with the optimum at the bar.
    for step, w, loss in path[::2]:
        offset = round(4 * (w - 3.))
        clipped = min(20, max(-20, offset))
        plot = list(" " * 20 + "|" + " " * 20)
        plot[20 + clipped] = "*" if offset == clipped else "!"
        print(f"{step:2d} {''.join(plot)}  w={w:.4f}")


def run():
    for rate in [0.2, 1., 1.6, 2., 2.2]:
        print("Learning rate", rate)
        report(simulate(rate))
    print("With momentum")
    report(simulate(0.2, momentum=0.8))


if __name__ == "__main__":
    run()

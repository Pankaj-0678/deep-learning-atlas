"""Scalar reverse-mode differentiation in standard Python 3.10+."""
from math import tanh


class Value:
    """A number with its parents and the local derivative along each edge."""

    def __init__(self, number, edges=()):
        self.number = number
        self.edges = edges
        self.grad = 0.

    def __add__(self, other):
        return Value(self.number + other.number, ((self, 1.), (other, 1.)))

    def __mul__(self, other):
        # x * x has two edges even when the parent object is identical.
        return Value(self.number * other.number,
                     ((self, other.number), (other, self.number)))

    def tanh(self):
        h = tanh(self.number)
        return Value(h, ((self, 1. - h * h),))

    def backward(self):
        ordered, seen = [], set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent, rate in node.edges:
                visit(parent)
            ordered.append(node)

        visit(self)
        for node in ordered:
            node.grad = 0.
        self.grad = 1.
        # Consumers come first, so each node has all of its contributions.
        for node in reversed(ordered):
            for parent, rate in node.edges:
                parent.grad += node.grad * rate


def loss_at(w):
    # Scalar model tanh(2w + w), desired answer 0.5.
    shared = Value(w)
    hidden = (Value(2.) * shared + shared).tanh()
    error = hidden + Value(-0.5)
    loss = error * error
    loss.backward()
    return loss.number, shared.grad


def run(steps=40):
    w = 0.1
    eps = 1e-5
    finite = (loss_at(w + eps)[0] - loss_at(w - eps)[0]) / (2 * eps)
    print("Engine and numerical gradients", loss_at(w)[1], finite)
    for step in range(steps):
        loss, grad = loss_at(w)
        if step % 10 == 0:
            print("Step", step, "loss", loss)
        w -= 0.05 * grad
    print("Learned weight", w, "prediction", tanh(3 * w))
    return w


if __name__ == "__main__":
    run()

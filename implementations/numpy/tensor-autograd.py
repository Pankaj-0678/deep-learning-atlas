import numpy as np


def unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1:
            g = g.sum(axis=axis, keepdims=True)
    return g


class Tensor:
    def __init__(self, data, edges=()):
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.edges = edges

    def __add__(self, other):
        return Tensor(self.data + other.data, [
            (self, lambda g: unbroadcast(g, self.data.shape)),
            (other, lambda g: unbroadcast(g, other.data.shape)),
        ])

    def __mul__(self, other):
        return Tensor(self.data * other.data, [
            (self, lambda g: unbroadcast(g * other.data, self.data.shape)),
            (other, lambda g: unbroadcast(g * self.data, other.data.shape)),
        ])

    def __matmul__(self, other):
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("Use two matrices")
        return Tensor(self.data @ other.data, [
            (self, lambda g: g @ other.data.T),
            (other, lambda g: self.data.T @ g),
        ])

    def tanh(self):
        h = np.tanh(self.data)
        return Tensor(h, [(self, lambda g: g * (1 - h * h))])

    def sum(self):
        return Tensor(self.data.sum(), [
            (self, lambda g: np.ones_like(self.data) * g)
        ])

    def backward(self):
        if self.data.ndim:
            raise ValueError("Reduce to a scalar first")
        seen, order = set(), []

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent, rule in node.edges:
                visit(parent)
            order.append(node)

        visit(self)
        for node in order:
            node.grad.fill(0.)
        self.grad.fill(1.)
        for node in reversed(order):
            for parent, rule in node.edges:
                contribution = rule(node.grad)
                if contribution.shape != parent.data.shape:
                    raise ValueError("Incorrect reverse shape")
                parent.grad += contribution


def objective(w, x, b):
    z = w @ x + b
    return (z * z).sum()


w = Tensor([[2., -1.]])
x = Tensor([[1., 2.], [3., 4.]])
b = Tensor([[1.]])
loss = objective(w, x, b)
loss.backward()
print("Loss", loss.data)
print("Weight, input and bias gradients", w.grad, x.grad, b.grad)
new_w = Tensor(w.data - 0.01 * w.grad)
new_b = Tensor(b.data - 0.01 * b.grad)
print("New loss", objective(new_w, x, new_b).data)

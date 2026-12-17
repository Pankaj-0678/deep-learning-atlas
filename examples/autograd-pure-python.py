from math import tanh


class Scalar:
    def __init__(self, value, edges=()):
        self.value = value
        self.edges = edges
        self.grad = 0.

    def __add__(self, other):
        return Scalar(self.value + other.value, [(self, 1.), (other, 1.)])

    def __mul__(self, other):
        return Scalar(self.value * other.value,
                      [(self, other.value), (other, self.value)])

    def tanh(self):
        out = tanh(self.value)
        return Scalar(out, [(self, 1 - out * out)])

    def backward(self):
        order = []
        seen = set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent, local in node.edges:
                visit(parent)
            order.append(node)

        visit(self)
        for node in order:
            node.grad = 0.
        self.grad = 1.
        for node in reversed(order):
            for parent, local in node.edges:
                parent.grad += node.grad * local


def graph(x):
    a = x * x
    b = a + x
    return a * b


x = Scalar(2.)
loss = graph(x)
loss.backward()
print("Loss and reverse derivative", loss.value, x.grad)
h = 1e-5
print("Central difference", (graph(2 + h) - graph(2 - h)) / (2 * h))

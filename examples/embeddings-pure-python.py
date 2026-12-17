def backward(ids, gradients, size, width):
    table = [[0.] * width for _ in range(size)]
    for token, row in zip(ids, gradients, strict=True):
        for k, amount in enumerate(row):
            table[token][k] += amount
    return table


E = [[1., 0.], [0.8, 0.6], [0., 1.]]
ids = [1, 0, 1]
G = [[2., -1.], [1., 3.], [-0.5, 4.]]
print([E[i] for i in ids])
print(backward(ids, G, 3, 2))

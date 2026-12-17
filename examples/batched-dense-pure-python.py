"""Standard Python. Follow a single example through two dense layers."""

x = [[1., 0., 2.], [0., 1., 1.]]
target = [[1., 4.5, 3.], [-1., 2., 6.]]
initial = (
    [[1., -1.], [-1., 2.], [1., 1.]],  # W
    [[.5], [-.5], [-.5]],              # b
    [[1., 2., 1.], [-1., 1., 2.]],     # U
    [[0.], [.5]],                      # c
)


def zeros(rows, columns):
    # Allocate each row separately so changing one cannot alter another.
    return [[0.] * columns for _ in range(rows)]


def column(params, features):
    w, b, u, c = params
    h = []
    for j, row in enumerate(w):
        z = b[j][0] + sum(a * v for a, v in zip(row, features))
        h.append(max(0., z))
    y = []
    for i, row in enumerate(u):
        y.append(c[i][0] + sum(a * v for a, v in zip(row, h)))
    return h, y


def evaluate(params, inputs=x, targets=target):
    w, b, u, c = params
    batch_size = len(inputs[0])
    if (not batch_size or len(inputs) != len(w[0]) or len(targets) != len(u)
            or any(len(row) != batch_size for row in inputs + targets)):
        raise ValueError("Check input and target columns")
    dw, db, du, dc = [zeros(len(p), len(p[0])) for p in params]
    dx = zeros(len(inputs), batch_size)
    prediction = zeros(len(u), batch_size)
    count = batch_size * len(u)
    loss = 0.
    for k in range(batch_size):
        features = [row[k] for row in inputs]
        h, y = column(params, features)
        # Only the shared parameter gradients persist between examples.
        dh = [0.] * len(h)
        for i, value in enumerate(y):
            prediction[i][k] = value
            error = value - targets[i][k]
            loss += .5 * error ** 2 / count
            dy = error / count
            dc[i][0] += dy
            for j, activation in enumerate(h):
                du[i][j] += dy * activation
                dh[j] += u[i][j] * dy
        for j, activation in enumerate(h):
            dz = dh[j] if activation > 0. else 0.
            db[j][0] += dz
            for r, feature in enumerate(features):
                dw[j][r] += dz * feature
                dx[r][k] += w[j][r] * dz
    return loss, (dw, db, du, dc), dx, prediction


if __name__ == "__main__":
    # Copy the rows to preserve the initial values.
    params = [[row[:] for row in p] for p in initial]
    for step in range(20):
        loss, grads, dx, prediction = evaluate(params)
        if step == 0:
            print("Predictions, loss", prediction, loss)
            print("Gradients W, b, U, c", grads, "input gradient", dx)
        for p, grad in zip(params, grads):
            for row, rates in zip(p, grad):
                for j, rate in enumerate(rates):
                    row[j] -= .06 * rate
        if step == 0:
            print("After one update", evaluate(params)[0])
    print("Final training loss", evaluate(params)[0])
    print("New column (1,1)", column(params, [1., 1.])[1])

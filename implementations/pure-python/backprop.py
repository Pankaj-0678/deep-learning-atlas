"""Standard Python, scalar inputs and parameters."""


def evaluate(w=.5, b=0., u=3., c=-1., x=2., target=1.):
    z = w * x + b
    h = max(z, 0)
    prediction = u * h + c
    error = prediction - target
    loss = .5 * error**2
    dy = error
    du, dc = dy * h, dy
    dh = u * dy
    dz = dh if z > 0 else 0.
    dw, db = dz * x, dz
    return loss, [dw, db, du, dc], prediction


if __name__ == "__main__":
    params = [.5, 0., 3., -1.]
    for step in range(20):
        loss, gradients, y = evaluate(*params)
        print(step, y, loss, gradients)
        params = [w - .01 * g for w, g in zip(params, gradients)]

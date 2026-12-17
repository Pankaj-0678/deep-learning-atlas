"""PyTorch. Gate order is forget, input, candidate, output."""
import torch

dtype = torch.float64
weights = torch.tensor([[[.1, .4]], [[.2, -.3]], [[-.2, .5]], [[.3, .1]]], dtype=dtype)
initial = [weights, torch.zeros_like(weights[:, :, :1])]
xs = torch.tensor([[[1.]], [[-1.]], [[1.]]], dtype=dtype)


def evaluate(params):
    w, b = params
    h = torch.zeros_like(b[0])
    cell = torch.zeros_like(h)
    for x in xs:
        joined = torch.cat([h, x])
        a = w @ joined + b
        f = torch.sigmoid(a[0])
        i = torch.sigmoid(a[1])
        candidate = torch.tanh(a[2])
        o = torch.sigmoid(a[3])
        cell = f * cell + i * candidate
        h = o * torch.tanh(cell)
    return .5 * (h[0, 0] - .2)**2, h


if __name__ == "__main__":
    params = [torch.nn.Parameter(x.clone()) for x in initial]
    optimizer = torch.optim.SGD(params, lr=.01)
    for step in range(20):
        optimizer.zero_grad()
        loss, _ = evaluate(params)
        loss.backward()
        if step == 0:
            print("Initial loss and gradients", loss, [x.grad for x in params])
        optimizer.step()
    with torch.no_grad():
        print("Final training loss and hidden state", evaluate(params))

"""PyTorch. Check a one-head model against the NumPy gradients."""
import torch
import torch.nn.functional as F

ids = torch.tensor([0, 1, 0])
labels = torch.tensor([1, 0, 1])
eye = torch.eye(3, dtype=torch.float64)
pos = eye.new_tensor([[0., 0., 0.], [.1, 0., 0.], [0., .2, 0.]])
pair = [eye.new_ones(3), eye.new_zeros(3)]
initial = [eye, pos, *pair, eye, eye, eye, eye, *pair, .5*eye, .25*eye]


def evaluate(params):
    e, position, g1, b1, wq, wk, wv, wo, g2, b2, a, b = params
    x = e[ids] + position
    n = F.layer_norm(x, (3,), g1, b1)
    q, k, v = n @ wq, n @ wk, n @ wv
    scores = q @ k.T / (3 ** .5)
    future = torch.ones_like(scores).triu(1).bool()
    weights = scores.masked_fill(future, -torch.inf).softmax(-1)
    y = x + weights @ v @ wo
    z = y + torch.tanh(F.layer_norm(y, (3,), g2, b2) @ a) @ b
    logits = z @ e.T
    return F.cross_entropy(logits, labels), logits.softmax(-1)


if __name__ == "__main__":
    params = [torch.nn.Parameter(tensor.clone()) for tensor in initial]
    optimizer = torch.optim.SGD(params, lr=.05)
    for step in range(100):
        optimizer.zero_grad()
        loss, _ = evaluate(params)
        loss.backward()
        if step == 0:
            print("Initial", loss.item(), "embedding gradient", params[0].grad)
        optimizer.step()
    with torch.no_grad():
        loss, probabilities = evaluate(params)
        print("Training loss", loss.item(), "predictions", probabilities.argmax(dim=1))

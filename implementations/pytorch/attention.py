"""PyTorch. Double precision and explicit weights for gradient comparisons."""
from tempfile import TemporaryDirectory
import torch
from torch import nn

x = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
initial = [[[1., 0.], [0., 1.]] for _ in range(3)]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.params = nn.ParameterList([
            nn.Parameter(torch.tensor(m, dtype=torch.float64)) for m in initial
        ])

    def forward(self, x):
        wq, wk, wv = self.params
        q, k, v = x @ wq, x @ wk, x @ wv
        scores = q @ k.T / (2 ** .5)
        p = torch.softmax(scores, dim=1)
        out = p @ v
        return out[0, 0], out


if __name__ == "__main__":
    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    for step in range(20):
        optimizer.zero_grad()
        probe, output = model(x)
        objective = 0.5 * probe**2
        objective.backward()
        if step == 0:
            print("Initial", probe, output, "training gradients", [p.grad for p in model.params])
        optimizer.step()
    with TemporaryDirectory() as folder:
        path = folder + "/model.pt"
        torch.save(model.state_dict(), path)
        restored = Model()
        restored.load_state_dict(torch.load(path, weights_only=True))
        restored.eval()
        with torch.no_grad():
            print("Final objective probe and output", restored(x))

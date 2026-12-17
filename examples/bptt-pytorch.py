"""PyTorch. Double precision and explicit weights for gradient comparisons."""
from tempfile import TemporaryDirectory
import torch
from torch import nn

x = torch.tensor([[[1.]], [[-1.]], [[1.]]], dtype=torch.float64)
initial = [[[.5]], [[.8]], [[0.]], [[1.], [-1.]], [[0.], [0.]]]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.params = nn.ParameterList([
            nn.Parameter(torch.tensor(m, dtype=torch.float64)) for m in initial
        ])

    def forward(self, x):
        wx, wh, bh, wy, by = self.params
        h = torch.zeros_like(bh)
        loss, probabilities = 0., []
        for token, target in zip(x, [1, 0, 1]):
            h = torch.tanh(wx @ token + wh @ h + bh)
            scores = (wy @ h + by)[:, 0]
            logp = scores.log_softmax(dim=0)
            probabilities.append(logp.exp())
            loss = loss - logp[target]
        return loss, torch.stack(probabilities)


if __name__ == "__main__":
    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    for step in range(20):
        optimizer.zero_grad()
        probe, output = model(x)
        objective = probe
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

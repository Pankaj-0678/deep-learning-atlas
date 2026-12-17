"""Run with Python and PyTorch. nn.Linear takes one example per row."""
from tempfile import TemporaryDirectory

import torch
from torch import nn

dtype = torch.float64
x = torch.tensor([[1., 0.], [0., 1.], [2., 1.]], dtype=dtype)
target = torch.tensor([[1., -1.], [4.5, 2.], [3., 6.]], dtype=dtype)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 3, dtype=dtype)
        self.readout = nn.Linear(3, 2, dtype=dtype)
        # Replace every random initialization. Linear stores (out, in).
        with torch.no_grad():
            self.hidden.weight.copy_(torch.tensor([[1., -1.], [-1., 2.], [1., 1.]]))
            self.hidden.bias.copy_(torch.tensor([.5, -.5, -.5]))
            self.readout.weight.copy_(torch.tensor([[1., 2., 1.], [-1., 1., 2.]]))
            self.readout.bias.copy_(torch.tensor([0., .5]))

    def forward(self, rows):
        return self.readout(torch.relu(self.hidden(rows)))


def objective(prediction, targets):
    return .5 * (prediction - targets).square().mean()


if __name__ == "__main__":
    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=.06)
    # Request gradients for the inputs, but keep them out of the optimizer.
    rows = x.clone().requires_grad_()
    for step in range(20):
        optimizer.zero_grad()
        rows.grad = None
        prediction = model(rows)
        loss = objective(prediction, target)
        loss.backward()
        if step == 0:
            print("Predictions, loss", prediction.detach(), loss.item())
            print("Gradients W, b, U, c", [p.grad for p in model.parameters()])
            print("Input gradient", rows.grad)
        optimizer.step()
        if step == 0:
            print("After one update", objective(model(x), target).item())

    with TemporaryDirectory() as folder:
        path = folder + "/model.pt"
        torch.save(model.state_dict(), path)
        restored = Model()
        restored.load_state_dict(torch.load(path, weights_only=True))
        restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(x), model(x))
            print("Final training loss", objective(restored(x), target).item())
            print("New row (1,1)", restored(torch.ones((1, 2), dtype=dtype)))

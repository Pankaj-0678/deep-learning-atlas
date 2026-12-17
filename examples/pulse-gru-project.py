"""Identify which channel fired first despite noise. PyTorch 2.x."""
import torch
from torch import nn

FULL = False
torch.set_num_threads(1)
torch.manual_seed(48)


def pulses(n, seed):
    rng = torch.Generator().manual_seed(seed)
    labels = torch.arange(n) % 2
    x = 0.15 * torch.randn(n, 12, 2, generator=rng)
    first = torch.randint(1, 5, (n,), generator=rng)
    second = torch.randint(7, 11, (n,), generator=rng)
    rows = torch.arange(n)
    x[rows, first, labels] += 1
    x[rows, second, 1 - labels] += 1
    return x, labels


class Order(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(2, 12, batch_first=True)
        self.readout = nn.Linear(12, 2)

    def forward(self, inputs):
        _, hidden = self.gru(inputs)
        return self.readout(hidden[-1])  # [layers, batch, hidden] → [batch, 2]


train_x, train_y = pulses(512 if FULL else 128, 1)
model = Order()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
for step in range(160 if FULL else 70):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(train_x), train_y)
    loss.backward()
    opt.step()

model.eval()
with torch.no_grad():
    test, labels = pulses(256, 2)
    accuracy = (model(test).argmax(1) == labels).float().mean().item()
    # Reversing time should flip which channel fired first.
    reversed_accuracy = (model(test.flip(1)).argmax(1) == 1-labels).float().mean().item()
    early_only = (model(test[:, :6]).argmax(1) == labels).float().mean().item()
    print("Accuracy", accuracy, "reversed", reversed_accuracy, "first half only", early_only)


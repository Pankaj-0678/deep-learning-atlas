"""Forecast the next point in a synthetic signal. PyTorch 2.x."""
import torch
from torch import nn

FULL = False
torch.set_num_threads(1)
torch.manual_seed(47)
time = torch.arange(500, dtype=torch.float32)
signal = torch.sin(time * 0.25) + 0.25 * torch.cos(time * 0.08)
signal += 0.05 * torch.randn_like(signal)
split, lookback = 380, 16
# Estimate preprocessing statistics with the training prefix only.
mean, scale = signal[:split].mean(), signal[:split].std()
standard = (signal - mean) / scale


def windows(segment):
    blocks = segment.unfold(0, lookback + 1, 1)
    return blocks[:, :-1].unsqueeze(-1), blocks[:, -1]  # [batch, 16, 1], [batch]


x, y = windows(standard[:split])
test_x, test_y = windows(standard[split:])


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.LSTM(1, 12, batch_first=True)
        self.head = nn.Linear(12, 1)

    def forward(self, inputs):
        states, _ = self.cell(inputs)
        return self.head(states[:, -1]).squeeze(-1)


model = Forecaster()
opt = torch.optim.Adam(model.parameters(), lr=0.025)
for step in range(300 if FULL else 90):
    opt.zero_grad()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step()

model.eval()
with torch.no_grad():
    forecast = model(test_x)
    # Convert absolute deviations back to original units. The mean cancels.
    mae = ((forecast - test_y).abs().mean() * scale).item()
    persistence = ((test_x[:, -1, 0] - test_y).abs().mean() * scale).item()
    print("One-step MAE", mae, "repeat-last baseline", persistence)
    print("First observed and predicted", (test_y[0]*scale+mean).item(),
          (forecast[0]*scale+mean).item())


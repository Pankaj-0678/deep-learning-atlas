"""A one-head Transformer encoder from basic PyTorch layers."""
from itertools import product
import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.token = nn.Embedding(3, width)  # 0, 1 and a summary token
        self.position = nn.Parameter(torch.randn(1, 6, width))
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(),
                                nn.Linear(2*width, width))
        self.classify = nn.Linear(width, 2)

    def forward(self, bits):
        summary = torch.full_like(bits[:, :1], 2)
        x = self.token(torch.cat([summary, bits], dim=1)) + self.position
        q, k, v = self.qkv(x).chunk(3, dim=-1)  # (batch, 6, width)
        scores = q @ k.transpose(1, 2) / q.size(-1)**.5
        weights = scores.softmax(-1)
        y = x + self.out(weights @ v)
        z = y + self.ff(self.norm(y))
        return self.classify(z[:, 0]), weights[:, 0]


def main():
    torch.manual_seed(19)
    torch.set_num_threads(1)
    bits = torch.tensor(list(product([0, 1], repeat=5)))
    labels = (bits[:, 0] == bits[:, -1]).long()
    # Hold out the middle pattern 101 for all four endpoint combinations.
    held = (bits[:, 1:4] == torch.tensor([1, 0, 1])).all(dim=1)
    model = Encoder()
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    for step in range(250):
        logits, _ = model(bits[~held])
        loss = F.cross_entropy(logits, labels[~held])
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        logits, weights = model(bits[held])
        accuracy = (logits.argmax(1) == labels[held]).float().mean()
        print("Train loss before final update", loss.item())
        print("Held-out labels, guesses", labels[held], logits.argmax(1))
        print("Held-out accuracy", accuracy.item(), "summary attention", weights)
        return loss.item(), accuracy.item()


if __name__ == "__main__":
    main()

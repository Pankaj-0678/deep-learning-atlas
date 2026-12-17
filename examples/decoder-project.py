"""PyTorch. Build a causal decoder and audit its first prediction."""
import torch
from torch import nn
from torch.nn import functional as F


class Decoder(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.token = nn.Embedding(5, width)
        self.position = nn.Embedding(6, width)
        self.norm1 = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.mix = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                nn.ReLU(), nn.Linear(2*width, width))
        self.read = nn.Linear(width, 5)

    def forward(self, ids):
        t = ids.size(1)
        x = self.token(ids) + self.position(torch.arange(t))
        n = self.norm1(x)
        raw = self.query(n) @ self.key(n).transpose(1, 2) / n.size(-1)**.5
        future = torch.ones(t, t, dtype=torch.bool).triu(1)
        p = raw.masked_fill(future, -torch.inf).softmax(dim=-1)
        y = x + self.mix(p @ self.value(n))
        return self.read(y + self.ff(y))


def sequences(start):
    # Advance two positions around a five-note scale after every note.
    return (start[:, None] + 2*torch.arange(7)) % 5


def main():
    torch.manual_seed(20)
    torch.set_num_threads(1)
    data = sequences(torch.arange(4))
    model = Decoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008)
    for _ in range(120):
        scores = model(data[:, :-1])
        loss = F.cross_entropy(scores.reshape(-1, 5), data[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        target = sequences(torch.tensor([4]))
        altered = target[:, :-1].clone()
        altered[:, 3:] = (altered[:, 3:] + 1) % 5
        before = model(target[:, :-1])
        torch.testing.assert_close(before[:, :3], model(altered)[:, :3])
        generated = target[:, :1]
        for _ in range(6):
            next_id = model(generated)[:, -1].argmax(1, keepdim=True)
            generated = torch.cat([generated, next_id], dim=1)
        print("Train loss before last update", loss.item())
        print("Teacher-forced guesses", before.argmax(-1))
        print("Free generation", generated, "expected", target)
        return loss.item(), generated, target


if __name__ == "__main__":
    main()

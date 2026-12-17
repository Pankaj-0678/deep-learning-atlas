"""PyTorch. Train a small character-level, decoder-only language model."""
from itertools import product
import math
import torch
from torch import nn
import torch.nn.functional as F

# In this synthetic language the word after '=' must copy the word before it.
alphabet = '^abcd=$'
length = 8


def samples():
    words = [''.join(row) for row in product('abcd', repeat=3)]
    records = ['^' + word + '=' + word + '$' for word in words]
    ids = torch.tensor([[alphabet.index(c) for c in row] for row in records])
    # Hold out entire words before constructing any training pairs.
    held = torch.arange(len(ids)) % 7 == 0
    return ids[~held], ids[held]


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width),
                                nn.GELU(), nn.Linear(4*width, width))
        self.register_buffer("future", torch.ones(length, length, dtype=torch.bool).triu(1))

    def forward(self, x):
        n = self.norm(x)
        t = x.size(1)
        delta, _ = self.attn(n, n, n, attn_mask=self.future[:t, :t], need_weights=False)
        y = x + delta
        return y + self.ff(y)


class LanguageModel(nn.Module):
    def __init__(self, width=32, heads=4, depth=2):
        super().__init__()
        self.token = nn.Embedding(len(alphabet), width)
        self.position = nn.Embedding(length, width)
        self.layers = nn.Sequential(*(Block(width, heads) for _ in range(depth)))
        self.norm = nn.LayerNorm(width)

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.size(1)))
        return self.norm(self.layers(x)) @ self.token.weight.T


def objective(model, data):
    logits = model(data[:, :-1])
    return F.cross_entropy(logits.transpose(1, 2), data[:, 1:])


def text(row):
    return ''.join(alphabet[i] for i in row.tolist())


def main(full=False):
    torch.manual_seed(21)
    torch.set_num_threads(1)
    train, test = samples()
    model = LanguageModel(64, 4, 3) if full else LanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    for _ in range(400 if full else 140):
        loss = objective(model, train)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()

    model.eval()
    with torch.no_grad():
        validation = objective(model, test).item()
        generated = test[:, :5]
        for _ in range(4):
            logits = model(generated)[:, -1]
            generated = torch.cat([generated, logits.argmax(-1, keepdim=True)], 1)
        correct = (generated == test).all(dim=1).float().mean()
        print("Train and held-out loss", objective(model, train).item(), validation)
        print("Held-out perplexity", math.exp(validation))
        print("Greedy exact copy fraction", correct.item())
        for guess, target in zip(generated[:4], test[:4]):
            print(text(guess), "expected", text(target))
        return validation, correct.item()


if __name__ == "__main__":
    main()

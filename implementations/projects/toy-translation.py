"""Translate three words into a fictional language with a different word order. PyTorch 2.x."""
from itertools import product

import torch
from torch import nn

FULL = False
torch.set_num_threads(1)
torch.manual_seed(50)
sizes = ["small", "tall", "wide", "thin"]
colors = ["red", "blue", "green", "gold"]
objects = ["vase", "lamp", "book", "cup"]
source_vocab = sizes + colors + objects
target_vocab = "mi to vi la ru bo gi ze va lum ka po <end> <start>".split()
train, test = [], []
for i, j, k in product(range(4), repeat=3):
    # English size color object → fictional object size color <end>.
    pair = ([i, j+4, k+8], [k+8, i, j+4, 12])
    (test if (i+j+k) % 4 == 0 else train).append(pair)


def tensors(rows):
    source, target = zip(*rows)
    return torch.tensor(source), torch.tensor(target)


class Translator(nn.Module):
    def __init__(self):
        super().__init__()
        self.src = nn.Embedding(12, 16)
        self.tgt = nn.Embedding(14, 16)
        self.encoder = nn.GRU(16, 48, batch_first=True)
        self.decoder = nn.GRU(16, 48, batch_first=True)
        self.head = nn.Linear(48, 13)  # include end, exclude start

    def forward(self, words, gold):
        _, state = self.encoder(self.src(words))
        start = torch.full_like(gold[:, :1], 13)
        prev = torch.cat((start, gold[:, :-1]), dim=1)
        states, _ = self.decoder(self.tgt(prev), state)
        return self.head(states)

    @torch.no_grad()
    def translate(self, words):
        # Run one sentence at a time so each has its own stopping point.
        _, state = self.encoder(self.src(words.unsqueeze(0)))
        result = []
        prev = torch.tensor([[13]])
        for _ in range(8):
            states, state = self.decoder(self.tgt(prev), state)
            prev = self.head(states).argmax(-1)
            result.append(prev.item())
            if prev.item() == 12:
                break
        return result


model = Translator()
opt = torch.optim.Adam(model.parameters(), lr=0.015)
x, y = tensors(train)
for step in range(300 if FULL else 100):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(x, y).reshape(-1, 13), y.flatten())
    loss.backward()
    opt.step()

model.eval()
correct = 0
for i, (source, reference) in enumerate(test):
    prediction = model.translate(torch.tensor(source))
    correct += prediction == reference
    if i < 3:
        print("Source", " ".join(source_vocab[t] for t in source))
        print("Output", " ".join(target_vocab[t] for t in prediction))
        print("Reference", " ".join(target_vocab[t] for t in reference))
exact = correct / len(test)
print("Exact match including end", exact)


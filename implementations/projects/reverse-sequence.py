"""Learn reversal with an encoder and a recurrent decoder. PyTorch 2.x."""
from itertools import product

import torch
from torch import nn

FULL = False
torch.set_num_threads(1)
torch.manual_seed(49)
# Four data symbols 0..3, plus a decoder start symbol 4.
all_rows = torch.tensor(list(product(range(4), repeat=4)))
order = torch.randperm(len(all_rows))
train, test = all_rows[order[:208]], all_rows[order[208:]]


class Reverse(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(5, 12)
        self.encoder = nn.GRU(12, 40, batch_first=True)
        self.decoder = nn.GRU(12, 40, batch_first=True)
        self.output = nn.Linear(40, 4)

    def forward(self, source, target=None):
        _, state = self.encoder(self.embed(source))
        start = torch.full_like(source[:, :1], 4)
        if target is not None:
            # Teacher forcing. Shift targets right so the current answer is hidden.
            previous = torch.cat([start, target[:, :-1]], dim=1)
            decoded, _ = self.decoder(self.embed(previous), state)
            return self.output(decoded)
        # At inference, the output length is known but the symbols are unknown.
        previous = start
        predictions = []
        for _ in range(source.size(1)):
            decoded, state = self.decoder(self.embed(previous), state)
            previous = self.output(decoded).argmax(-1)
            predictions.append(previous)
        return torch.cat(predictions, dim=1)


model = Reverse()
optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
target = train.flip(1)
for epoch in range(300 if FULL else 110):
    optimizer.zero_grad()
    logits = model(train, target)
    loss = nn.functional.cross_entropy(logits.reshape(-1, 4), target.flatten())
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

model.eval()
with torch.no_grad():
    generated = model(test)
    matches = generated == test.flip(1)
    exact = matches.all(1).float().mean().item()
    token_accuracy = matches.float().mean().item()
    print("Token accuracy", token_accuracy, "exact sequence accuracy", exact)
    print("First input", test[0].tolist(), "output", generated[0].tolist())


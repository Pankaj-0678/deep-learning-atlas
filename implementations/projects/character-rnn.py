"""Predict the next character of a repeating rhythm. PyTorch 2.x."""
import math
import torch
from torch import nn

FULL = False
torch.set_num_threads(1)
torch.manual_seed(44)
alphabet = "abc"
pattern = "abac"
# Two occurrences of 'a' have different successors. Remember the previous symbol.
def pairs(length, start):
    stream = (pattern * (length + start + 2))[start:start + length + 1]
    ids = torch.tensor([[alphabet.index(c) for c in stream]])
    return ids[:, :-1], ids[:, 1:]


class Rhythm(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.RNN(3, 12, batch_first=True)
        self.readout = nn.Linear(12, 3)

    def forward(self, ids):
        inputs = nn.functional.one_hot(ids, 3).float()  # [batch, time, 3]
        states, _ = self.cell(inputs)
        return self.readout(states)


model = Rhythm()
opt = torch.optim.Adam(model.parameters(), lr=0.025)
criterion = nn.CrossEntropyLoss()
train_x, train_y = pairs(64 if FULL else 24, 0)
for epoch in range(160 if FULL else 60):
    opt.zero_grad()
    logits = model(train_x)
    loss = criterion(logits.reshape(-1, 3), train_y.flatten())
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

model.eval()
with torch.no_grad():
    # Evaluate a fresh segment at a different phase with hidden state reset.
    test_x, test_y = pairs(40, 1)
    logits = model(test_x)
    ce = criterion(logits.reshape(-1, 3), test_y.flatten()).item()
    accuracy = (logits.argmax(-1) == test_y).float().mean().item()
    print("Next-character accuracy", accuracy, "perplexity", math.exp(ce))
    for prefix in ["ba", "ca"]:
        ids = torch.tensor([[alphabet.index(c) for c in prefix]])
        print(prefix, "→", dict(zip(alphabet, model(ids)[0, -1].softmax(0).tolist())))


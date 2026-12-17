"""Fit a character RNN, then sample names one character at a time. PyTorch 2.x."""
import torch
from torch import nn

FULL = False
torch.set_num_threads(1)
torch.manual_seed(45)
names = "mavi miri lira lina navi nira veli vera tari tira sari sera".split()
held_out = ["vila", "nari"]
alphabet = sorted(set("^$" + "".join(names)))
v = len(alphabet)


def encode(strings):
    return torch.tensor([[alphabet.index(c) for c in word] for word in strings])


class Names(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(v, 8)
        self.core = nn.RNN(8, 24, batch_first=True)
        self.head = nn.Linear(24, v)

    def forward(self, ids, hidden=None):
        state, hidden = self.core(self.embed(ids), hidden)
        return self.head(state), hidden


model = Names()
opt = torch.optim.Adam(model.parameters(), lr=0.02)
criterion = nn.CrossEntropyLoss()


def objective(strings):
    ids = encode(["^" + name + "$" for name in strings])
    logits, _ = model(ids[:, :-1])
    return criterion(logits.reshape(-1, v), ids[:, 1:].flatten())


for step in range(200 if FULL else 60):
    opt.zero_grad()
    loss = objective(names)
    loss.backward()
    opt.step()


@torch.no_grad()
def sample(temperature, seed):
    rng = torch.Generator().manual_seed(seed)
    hidden = None
    char, result = "^", ""
    for _ in range(12):  # stop even if the model never emits the end symbol
        scores, hidden = model(encode([char]), hidden)
        logits = scores[0, 0] / temperature
        logits[alphabet.index("^")] = -torch.inf
        index = torch.multinomial(logits.softmax(0), 1, generator=rng).item()
        char = alphabet[index]
        if char == "$":
            break
        result += char
    return result


model.eval()
with torch.no_grad():
    train_ce = objective(names).item()
    test_ce = objective(held_out).item()
    print("Training and held-out cross-entropy", train_ce, test_ce)
    for t in [0.6, 1.4]:
        samples = [sample(t, seed) for seed in range(10)]
        print("Temperature", t, samples)
        print("Exact training matches", sum(s in names for s in samples))


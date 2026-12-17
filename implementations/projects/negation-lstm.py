"""Classify a constrained review grammar containing negation. PyTorch 2.x."""
import torch
from torch import nn

FULL = False
torch.set_num_threads(1)
torch.manual_seed(46)
subjects = ["film", "play", "story", "show"]
modifiers = ["quite", "not"]
adjectives = ["fun", "warm", "dull", "flat"]
vocab = subjects + modifiers + adjectives
train, test = [], []
for s, subject in enumerate(subjects):
    for a, adjective in enumerate(adjectives):
        for m, modifier in enumerate(modifiers):
            # Negate the adjective when modifier is "not".
            label = int((a < 2) != (m == 1))
            row = ([vocab.index(w) for w in (subject, modifier, adjective)], label)
            # Hold out one adjective per subject, for both modifiers.
            (test if s == a else train).append(row)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(vocab), 8)
        self.cell = nn.LSTM(8, 16, batch_first=True)
        self.head = nn.Linear(16, 2)

    def forward(self, ids):
        states, _ = self.cell(self.embed(ids))
        return self.head(states[:, -1])  # one prediction per whole phrase


def tensors(examples):
    x, y = zip(*examples)
    return torch.tensor(x), torch.tensor(y)


model = Classifier()
opt = torch.optim.Adam(model.parameters(), lr=0.025)
x, y = tensors(train)
for step in range(240 if FULL else 100):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()

model.eval()
with torch.no_grad():
    inputs, labels = tensors(test)
    scores = model(inputs)
    accuracy = (scores.argmax(-1) == labels).float().mean().item()
    for row, score in zip(inputs, scores):
        phrase = " ".join(vocab[i.item()] for i in row)
        print(phrase, "P(positive)", round(score.softmax(-1)[1].item(), 3))
    print("Held-out phrase accuracy", accuracy)


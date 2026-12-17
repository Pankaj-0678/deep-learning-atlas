"""PyTorch. Recover a missing symbol using context on both sides."""
import torch
from torch import nn
import torch.nn.functional as F


class MaskedReader(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.token = nn.Embedding(5, width)
        self.pos = nn.Embedding(5, width)
        layer = nn.TransformerEncoderLayer(
            width, 3, dim_feedforward=64, dropout=0., batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.read = nn.Linear(width, 4)

    def forward(self, tokens):
        x = self.token(tokens) + self.pos(torch.arange(5))
        # No causal mask. The missing word has already been replaced by ID 4.
        return self.read(self.encoder(x)[:, 2])


def examples():
    # Outer symbols are distractors. Inner symbols determine a missing dial setting.
    rows = torch.cartesian_prod(*(torch.arange(4) for _ in range(4)))
    a, left, right, b = rows.T
    label = (left + right) % 4
    masked = torch.stack((a, left, torch.full_like(a, 4), right, b), dim=1)
    held = a == b  # Every inner pair occurs in both splits.
    return masked[~held], label[~held], masked[held], label[held]


def main():
    torch.manual_seed(22)
    torch.set_num_threads(1)
    train, labels, test, truth = examples()
    model = MaskedReader()
    opt = torch.optim.AdamW(model.parameters(), lr=.006)
    for _ in range(180):
        scores = model(train)
        loss = F.cross_entropy(scores, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        guess = model(test).argmax(-1)
        ablation = test.clone()
        ablation[:, 3] = 4  # Remove the right-hand clue at evaluation only.
        blind = model(ablation).argmax(-1)
        accuracy = (guess == truth).float().mean().item()
        restricted = (blind == truth).float().mean().item()
        print("First five masked rows", test[:5])
        print("Labels and guesses", truth[:5], guess[:5])
        print("Accuracy, then right clue removed", accuracy, restricted)
        return accuracy, restricted


if __name__ == "__main__":
    main()

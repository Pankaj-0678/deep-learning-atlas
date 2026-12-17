"""Classify noisy horizontal and vertical stripes. Requires PyTorch 2.x."""
import torch
from torch import nn

# Change to True for more independent training examples and updates.
FULL = False
torch.set_num_threads(1)
torch.manual_seed(41)


def stripes(n, seed, noise=0.4):
    rng = torch.Generator().manual_seed(seed)
    target = torch.arange(n) % 2  # 0 horizontal, 1 vertical
    location = torch.randint(1, 7, (n,), generator=rng)
    yy, xx = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
    position = torch.where(target[:, None, None] == 0, yy, xx)
    image = (position == location[:, None, None]).float()
    image += noise * torch.randn(n, 8, 8, generator=rng)
    return image.unsqueeze(1), target  # [batch, channel, height, width]


x, y = stripes(512 if FULL else 96, seed=1)
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),  # eight local response maps
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((1, 1)),  # average away location
    nn.Flatten(),
    nn.Linear(8, 2),  # unnormalized scores for each orientation
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
criterion = nn.CrossEntropyLoss()
for epoch in range(120 if FULL else 50):
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    test, truth = stripes(128, seed=2)
    logits = model(test)
    prediction = logits.argmax(1)
    accuracy = (prediction == truth).float().mean().item()
    # Row = true orientation, column = prediction.
    confusion = torch.bincount(2 * truth + prediction, minlength=4).reshape(2, 2)
    print("First example probabilities", logits[0].softmax(0).tolist())
    print("Confusion matrix", confusion.tolist(), "accuracy", accuracy)


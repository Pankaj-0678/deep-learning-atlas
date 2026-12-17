"""Denoise synthetic 8 by 8 patches with a small autoencoder. PyTorch 2.x."""
import torch
from torch import nn

FULL = False
torch.set_num_threads(1)
torch.manual_seed(42)


def patches(n, seed):
    rng = torch.Generator().manual_seed(seed)
    centers = torch.randint(1, 7, (n, 2, 1, 1), generator=rng)
    y, x = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
    # Each clean patch contains one 3 by 3 square.
    clean = ((y - centers[:, 0]).abs() <= 1) & ((x - centers[:, 1]).abs() <= 1)
    clean = clean.float().unsqueeze(1)
    noise = torch.randn(clean.shape, generator=rng) * 0.35
    return (clean + noise).clamp(0, 1), clean


model = nn.Sequential(
    nn.Conv2d(1, 6, 3, padding=1),
    nn.ReLU(),
    nn.Conv2d(6, 2, 4, stride=2, padding=1),  # 2 x 4 x 4 bottleneck
    nn.ReLU(),
    nn.ConvTranspose2d(2, 6, 4, stride=2, padding=1),
    nn.ReLU(),
    nn.Conv2d(6, 1, 3, padding=1),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCEWithLogitsLoss()
for step in range(450 if FULL else 180):
    # Resample corruption every update so memorizing one noisy input is unhelpful.
    noisy, clean = patches(32, seed=step)
    opt.zero_grad()
    loss = criterion(model(noisy), clean)
    loss.backward()
    opt.step()

model.eval()
with torch.no_grad():
    test, target = patches(96, seed=5000)
    output = model(test).sigmoid()  # map logits to foreground probabilities
    baseline = nn.functional.mse_loss(test, target).item()
    mse = nn.functional.mse_loss(output, target).item()
    print("Noisy MSE", baseline, "reconstructed MSE", mse)
    for label, sample in [("Noisy", test), ("Reconstruction", output), ("Clean", target)]:
        print(label)
        for row in sample[0, 0]:
            print("".join("#" if value >= 0.5 else "." for value in row))


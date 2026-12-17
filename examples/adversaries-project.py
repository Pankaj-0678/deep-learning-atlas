"""A generator and a binary classifier on two separated clusters."""
import torch
from torch import nn
torch.manual_seed(23)
torch.set_num_threads(1)
def network():
    return nn.Sequential(nn.Linear(1,32),nn.LeakyReLU(.2),nn.Linear(32,32),
                         nn.LeakyReLU(.2),nn.Linear(32,1))
G, D = network(), network()
gopt, dopt = [torch.optim.Adam(m.parameters(),lr=.001,betas=(.5,.999)) for m in (G,D)]
criterion = nn.BCEWithLogitsLoss()
for step in range(800):
    noise = torch.randn(64,1)
    real = 2*torch.randn_like(noise).sign() + .25*torch.randn_like(noise)
    fake = G(noise)
    ones = torch.ones_like(noise)
    d_loss = criterion(D(real),ones)+criterion(D(fake.detach()),1-ones)
    dopt.zero_grad()
    d_loss.backward()
    dopt.step()
    # Keep gradients with respect to fake while treating D as fixed.
    D.requires_grad_(False)
    g_loss = criterion(D(fake),ones)
    gopt.zero_grad()
    g_loss.backward()
    gopt.step()
    D.requires_grad_(True)

with torch.no_grad():
    x = G(torch.randn(2000,1))
    print("Left fraction", (x<0).float().mean().item())
    print("Mean distance to closest center", (x.abs()-2).abs().mean().item())

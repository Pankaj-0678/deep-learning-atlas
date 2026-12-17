"""Learn a two-dimensional Gaussian code for three-dimensional observations."""
import torch
from torch import nn
torch.manual_seed(8)
torch.set_num_threads(1)

def batch(n):
    t = torch.rand(n,1)*2*torch.pi
    return torch.cat([t.cos(), t.sin(), (2*t).sin()],1)

encoder = nn.Sequential(nn.Linear(3,32), nn.SiLU(), nn.Linear(32,4))
decoder = nn.Sequential(nn.Linear(2,32), nn.SiLU(), nn.Linear(32,3))
opt = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=.01)
for step in range(500):
    x = batch(64)
    mu, logvar = encoder(x).chunk(2, dim=1)
    z = mu + torch.exp(logvar/2)*torch.randn_like(mu)
    # Observation variance 0.04. Sum coordinates, average examples.
    reconstruction = ((decoder(z)-x)**2).sum(1)/.08
    kl = .5*(mu**2 + logvar.exp() - logvar - 1).sum(1)
    loss = (reconstruction + kl).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

with torch.no_grad():
    x = batch(500)
    mu, _ = encoder(x).chunk(2,dim=1)
    print("Fresh MSE using mean code", ((decoder(mu)-x)**2).mean().item())
    print("Prior samples", decoder(torch.randn(4,2)))

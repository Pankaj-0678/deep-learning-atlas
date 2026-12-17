"""Synthetic data. Use CPU PyTorch. Compare DDPM and DDIM with the same prior."""
import torch
from torch import nn
torch.manual_seed(53)
torch.set_num_threads(1)
steps = 40
beta = torch.linspace(.001,.25,steps)
alpha = 1-beta
retention = torch.cumprod(alpha,0)
conditional = False
shape = (1,8,8)
class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(2,12,3,padding=1),nn.SiLU())
        self.down = nn.Sequential(nn.Conv2d(12,24,4,2,1),nn.SiLU(),
                                  nn.Conv2d(24,24,3,padding=1),nn.SiLU())
        self.up = nn.ConvTranspose2d(24,12,4,2,1)
        self.decode = nn.Sequential(nn.Conv2d(24,12,3,padding=1),nn.SiLU(),
                                    nn.Conv2d(12,1,1))
    def forward(self,x,t,label):
        time_plane = (t.reshape(-1,1,1,1)/steps).expand_as(x)
        skip = self.enc(torch.cat([x,time_plane],dim=1))
        small = self.down(skip)
        return self.decode(torch.cat([skip,self.up(small)],dim=1))

def batch(n):
    x = -torch.ones(n,*shape)
    for i,pos in enumerate(torch.randint(1,6,(n,))):
        x[i,0,:,pos:pos+2] = 1
    return x,None

net = Denoiser()
opt = torch.optim.Adam(net.parameters(),lr=.003)
def objective(n):
    x,label = batch(n)
    t = torch.randint(steps,(n,))
    a = retention[t].reshape(n,*([1]*len(shape)))
    eps = torch.randn_like(x)
    noisy = a.sqrt()*x + (1-a).sqrt()*eps
    return (net(noisy,t+1,label)-eps).square().mean(), eps.square().mean()

for step in range(600):
    loss,_ = objective(32)
    opt.zero_grad()
    loss.backward()
    opt.step()

@torch.no_grad()
def sample(x,label,stochastic):
    # i indexes x_(i+1). Destination retention is one at clean time.
    for i in reversed(range(steps)):
        t = torch.full((len(x),),i+1)
        eps = net(x,t,label)
        prev = retention[i-1] if i else torch.tensor(1.)
        if stochastic:
            mean = (x-beta[i]*eps/(1-retention[i]).sqrt())/alpha[i].sqrt()
            var = beta[i]*(1-prev)/(1-retention[i])
            x = mean + var.sqrt()*torch.randn_like(x)
        else:
            clean = (x-(1-retention[i]).sqrt()*eps)/retention[i].sqrt()
            x = prev.sqrt()*clean+(1-prev).sqrt()*eps
    return x

with torch.no_grad():
    loss,baseline = objective(256)
    print("Fresh noise MSE and zero baseline",loss.item(),baseline.item())
    start = torch.randn(128,*shape)
    tags = torch.tensor([[-1.],[1.]]).repeat(64,1)
    for stochastic in (True,False):
        draws = sample(start,tags,stochastic)
        print("DDPM" if stochastic else "DDIM")
        for grid in draws[:2,0]:
            print("\n".join("".join("#" if v>0 else "." for v in row) for row in grid))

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
class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3+int(conditional),64),nn.SiLU(),
                                 nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x,t,label):
        parts = [x,t.reshape(-1,1).float()/steps]
        if conditional:
            parts.append(label)
        return self.net(torch.cat(parts,dim=1))

def batch(n):
    label = torch.randint(2,(n,1))*2.-1
    x = label*torch.tensor([[1.,-.6]]) + .15*torch.randn(n,2)
    return x,label

shape = (2,)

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
        print("Left fraction", (draws[:,0]<0).float().mean().item())
        print("Center distance", torch.cdist(draws,torch.tensor([[1.,-.6],[-1.,.6]])).min(1).values.mean().item())
        if conditional:
            print("Requested sign agreement", (draws[:,0].sign()==tags[:,0]).float().mean().item())

"""A one-block vision transformer on original 8 by 8 stripe images."""
import torch
from torch import nn
torch.manual_seed(4)
torch.set_num_threads(1)

def batch(n):
    y = torch.randint(2, (n,))
    x = torch.randn(n, 1, 8, 8)*.2
    # A vertical or horizontal bright stripe at a random location.
    for i, pos in enumerate(torch.randint(7,(n,))):
        if y[i]:
            x[i,:,:,pos:pos+2] += 1
        else:
            x[i,:,pos:pos+2,:] += 1
    return x, y

class PatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(1,16,kernel_size=2,stride=2)
        self.position = nn.Parameter(.02*torch.randn(1,16,16))
        self.block = nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True)
        self.head = nn.Linear(16,2)

    def forward(self,x):
        tokens = self.patch(x).flatten(2).transpose(1,2)
        hidden = self.block(tokens+self.position)
        return self.head(hidden.mean(1))

model = PatchModel()
opt = torch.optim.AdamW(model.parameters(), lr=.005)
for step in range(120):
    x,y = batch(32)
    loss = nn.functional.cross_entropy(model(x),y)
    opt.zero_grad()
    loss.backward()
    opt.step()
model.eval()
with torch.no_grad():
    x,y = batch(256)
    print("Fresh stripe accuracy", (model(x).argmax(1)==y).float().mean().item())

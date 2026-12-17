"""A complete miniature model-selection run. Requires Python and NumPy."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
rng = np.random.default_rng(3)
X = rng.normal(size=(800,3))*[.2,4,12]+[1,5,-1]
y = (X @ np.array([4., .3, -.1]) + rng.normal(size=800) > 5).astype(float)
train, val, test = np.split(rng.permutation(len(y)),[480,640])
mean = X[train].mean(0)
std = X[train].std(0)

def prepare(x,mean,std):
    return np.column_stack([(x-mean)/std,np.ones(len(x))])
def logloss(scores,labels):
    return (np.logaddexp(0,scores)-scores*labels).mean()

features = prepare(X,mean,std)
best = np.inf
with TemporaryDirectory() as root:
    path = Path(root)/"classifier.npz"
    for penalty in (0.,.01,.1):
        w = np.zeros(4)
        for epoch in range(150):
            scores = features[train] @ w
            residuals = 1/(1+np.exp(-scores))-y[train]
            gradient = features[train].T @ residuals/len(train)
            gradient[:-1] += penalty*w[:-1]
            w -= .15*gradient
            loss = logloss(features[val] @ w,y[val])
            if loss < best:
                best = loss
                np.savez(path,w=w,mean=mean,std=std,epoch=epoch,penalty=penalty)
    with np.load(path) as checkpoint:
        test_scores = prepare(X[test],checkpoint["mean"],checkpoint["std"]) @ checkpoint["w"]
        print("Selected epoch, penalty", checkpoint["epoch"], checkpoint["penalty"])
        print("Final test log loss",logloss(test_scores,y[test]))
        print("Test accuracy", ((test_scores>=0)==y[test]).mean())

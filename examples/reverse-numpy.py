import numpy as np

def step(xt, A, a, eps, fresh):
    b = 1-a
    x0 = (xt-np.sqrt(1-a*A)*eps)/np.sqrt(a*A)
    var = b*(1-A)/(1-a*A)
    mean = (xt-b*eps/np.sqrt(1-a*A))/np.sqrt(a)
    return mean+np.sqrt(var)*fresh, np.sqrt(A)*x0+np.sqrt(1-A)*eps

if __name__ == '__main__':
    xt = np.sqrt(.4)*2 - np.sqrt(.6)
    print("Known-noise illustration, DDPM and DDIM", step(xt, .8, .5, -1., 0.))

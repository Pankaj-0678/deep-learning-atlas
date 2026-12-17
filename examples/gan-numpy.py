import numpy as np
rng = np.random.default_rng(7)
a, b, w, c = 1., 0., 1., 0.
def prob(x):
    return 1/(1+np.exp(-(a*x+b)))
for step in range(300):
    real = rng.normal(2, 1, 128)
    z = rng.normal(size=128)
    fake = w*z+c
    dr, df = prob(real)-1, prob(fake)
    a -= .05*np.mean(dr*real+df*fake)
    b -= .05*np.mean(dr+df)
    # Re-evaluate with updated discriminator. Only update the generator.
    g = (prob(fake)-1)*a
    w -= .05*np.mean(g*z)
    c -= .05*np.mean(g)
sample = w*rng.normal(size=1000)+c
print("Generated mean and spread", sample.mean(), sample.std())

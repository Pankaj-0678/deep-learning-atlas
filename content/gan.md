---
module: 24
order: 1
title: "Learning from a changing critic"
summary: "Use a classifier as a source of derivatives for a generator, then separate the two updates."
prerequisites: ["logistic","backprop"]
objectives: ["Compute the two adversarial gradients","Explain a weak generator signal and mode collapse"]
quiz: [{"question":"For a fake sample scored with probability 0.01, what is the derivative of −log D with respect to its logit?","options":["0.01","−0.99","−100"],"answer":1,"hint":"Use the logistic loss with target one.","explanation":"The derivative with respect to probability is −100, but sigmoid contributes 0.0099. The fake classification target zero belongs to the discriminator update."}]
---

## A target without a paired example

Suppose we have real points scattered near 2 and a generator producing points near zero. We have no instruction pairing a particular random seed with a particular real point. Forcing every seed to reconstruct every target in squared error encourages an average. Instead train a classifier to answer whether a point looks real. Its slope can guide a generator.

Let a generator transform random input $z$ into $f=G(z)$. Let a discriminator assign a probability $D(x)=\sigma(ax+b)$ of being real, using slope $a$ and offset $b$. This scalar discriminator can see a shift of location. It cannot detect every difference in shape.

## Two different games of differentiation

For a real point $r$ and a generated point $f$, minimize the sum of two classification losses

$$
L_D=-\log D(r)-\log(1-D(f)).
$$

Treat the fake point as fixed in this step. Each score derivative equals probability minus label. The slope multiplies the input, so

$$
\partial_a L_D=(D(r)-1)r+D(f)f,\quad
\partial_b L_D=D(r)-1+D(f).
$$

Now freeze the classifier weights. Still differentiate **through** its input. Choose a non-saturating generator loss $L_G=-\log D(G(z))$. We want the fake sample to be classified as real. If $G(z)=wz+c$, chain the probability loss, classifier slope and generator derivatives.

$$
\partial_c L_G=(D(f)-1)a,\quad \partial_w L_G=(D(f)-1)az.
$$

## Check the signs

At $r=2,z=1,w=c=b=0,a=1$ the fake point is 0. The discriminator scores are approximately 0.881 and 0.5. Its slope gradient is $-0.238$ and its offset gradient is $0.381$. At the same starting point both generator gradients equal $-0.5$. A small subtraction moves the fake point toward positive values. If alternating updates, recompute the scores after the first update.

In the original minimax formulation the generator minimizes $\log(1-D(f))$. Its score derivative is $-D(f)$ by the sigmoid derivative. When the classifier is confident the sample is fake, this derivative nearly vanishes. The alternative above keeps a useful signal in that regime.

## Diagnose a misleading victory

A classifier output near one half might mean indistinguishable distributions or a classifier that learned nothing. Plot generated and real points together. With two real clusters, check the fraction of generated points near each. Generating the same convincing cluster for every seed is mode collapse. Trying multiple initializations exposes instability. The linear generator here cannot turn a single Gaussian into two separated clusters. Increase model capacity before interpreting the failure.

Compare these updates with the two-player objective in [Goodfellow and colleagues](https://arxiv.org/abs/1406.2661).

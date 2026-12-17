---
module: 23
order: 1
title: "How to differentiate a random code"
summary: "Learn a distribution for each observation and move the randomness outside the trainable calculation."
prerequisites: ["autoencoder","information"]
objectives: ["Derive the variational lower bound","Differentiate a Gaussian sample and its regularizer"]
quiz: [{"question":"Keep the sampled noise fixed at −2. If σ rises from 0.5 to 0.6 with μ unchanged, what happens to z?","options":["It falls by 0.2","It rises by 0.1","It is redrawn independently"],"answer":0,"hint":"Difference the two expressions using the same noise.","explanation":"The shift is −2 times 0.1. Independent noise would obscure the derivative."},{"question":"Which encoder has zero KL cost against a standard normal?","options":["Mean 0, variance 0","Mean 1, variance 1","Mean 0, variance 1"],"answer":2,"hint":"Zero divergence means the distributions match.","explanation":"Matching the mean alone is insufficient. Zero variance would concentrate all mass at one point."}]
---

## Leave room for a new observation

A decoder trained on just two isolated codes may produce nonsense between them. Instead, make an encoder describe a small cloud of plausible codes for each observation $x$. Call its distribution $q(z|x)$. The vertical bar means given. Sample a code $z$ from this cloud, then ask a decoder to assign high probability to $x$. To generate independently, pick codes from a simple reference distribution $p(z)$ called a prior.

Use a standard normal prior, a bell curve centered at zero with variance one. The decoder defines $p(x|z)$. Their product gives the joint density $p(x,z)$. The unknown density of codes after observing $x$ is the posterior $p(z|x)=p(x,z)/p(x)$.

## Derive an objective we can compute

The evidence $p(x)$ adds up contributions from all possible codes. Integrating over them is expensive. Start from the divergence between the encoder and true posterior. KL divergence averages the log ratio of two densities under the first distribution. It is nonnegative. One way to see why is the inequality $-\log u\geq1-u$ for positive $u$. Set $u=p/q$ and average under $q$. For densities with shared support the right side integrates to zero.

$$
D_{\rm KL}(q\Vert p(z|x))=E_q[\log q(z|x)-\log p(x,z)+\log p(x)].
$$

The evidence is constant with respect to $z$, so move it outside the average and rearrange. Drop the nonnegative posterior divergence to obtain a lower bound. Splitting the joint log into two terms gives

$$
\log p(x)\geq E_q[\log p(x|z)]-D_{\rm KL}(q\Vert p(z)).
$$

This is the evidence lower bound, or ELBO. Maximize it by improving reconstruction and keeping the clouds near the prior. With a unit-variance Gaussian decoder centered at $y$, negative log likelihood is half the squared distance plus a constant. Minimizing the negative bound therefore adds a positive penalty to reconstruction loss.

## Move the random draw

Let the encoder emit a mean $\mu$ and log variance $s$. Exponentiating keeps variance positive. Standard deviation is the square root, $\sigma=e^{s/2}$. Draw standard normal noise $\epsilon$ independently of encoder weights. Form $z=\mu+\sigma\epsilon$. Its mean is $\mu$ and variance $\sigma^2$. This reparameterization makes the path from parameters to the sample differentiable for fixed noise.

For a scalar normal encoder, subtract the two normal log densities. Constants cancel. Under the encoder, $E[(z-\mu)^2/\sigma^2]=1$ and $E[z^2]=\mu^2+e^s$. Thus the penalty is $(\mu^2+e^s-1-s)/2$. Independent coordinates contribute a sum.

## Check a sample by hand

Take $x=1,\mu=0.5,s=0,\epsilon=-0.25$ and decoder $y=wz$ with $w=2$. Then $z=0.25$, $y=0.5$ and residual $r=-0.5$. Reconstruction costs 0.125 and KL costs 0.125. The gradient at $w$ is $rz=-0.125$. The arriving derivative at $z$ is $wr=-1$. Add the two paths at each encoder output.

$$
\partial_\mu L=wr+\mu=-0.5,\qquad
\partial_s L=wr\,\sigma\epsilon/2+(e^s-1)/2=0.125.
$$

Resampling inside a finite-difference check changes the function between measurements. Freeze the draw. In training draw fresh noise to estimate the expectation. If the decoder ignores the code, the encoder can match the prior for every input. This failure is called posterior collapse. Inspect whether swapping codes changes reconstructions before celebrating a small KL.

Read [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) alongside the noise transformation.

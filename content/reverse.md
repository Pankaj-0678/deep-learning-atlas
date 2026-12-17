---
module: 25
order: 2
title: "A single step back from noise"
summary: "Multiply two Gaussian curves to derive the reverse posterior and compare stochastic and deterministic steps."
prerequisites: ["diffusion"]
objectives: ["Recover the posterior variance and mean","Distinguish DDPM from a deterministic DDIM step"]
quiz: [{"question":"At the final transition from t = 1 to 0, what is the posterior variance given clean data?","options":["Zero","One","β₁"],"answer":0,"hint":"Set the empty retention product to one.","explanation":"The clean value is already specified. A fresh random term at this step would disturb it."}]
---

## The missing starting point

Given a noisy value $x_t$, which previous value $z=x_{t-1}$ could have produced it? Knowing the clean data $x_0$ during training makes this a problem with two clues. The shorter forward chain predicts a range for $z$. The last corruption tells us how compatible each candidate is with the observed $x_t$.

Write $A=\bar\alpha_{t-1}$, $a=\alpha_t$, $b=1-a$, so $\bar\alpha_t=aA$. Bayes' rule gives

$$
q(z|x_t,x_0)\propto q(x_t|z)q(z|x_0).
$$

The symbol means proportional as a function of $z$. The missing normalizing factor cannot depend on the candidate. Both factors are Gaussian. For $t>1$ take negative twice the log and ignore terms independent of $z$.

$$
\frac{(x_t-\sqrt a z)^2}{b}+\frac{(z-\sqrt A x_0)^2}{1-A}
=Pz^2-2Rz+\text{constant}.
$$

## Complete the square

The quadratic coefficient is $P=a/b+1/(1-A)=(1-aA)/(b(1-A))$. The linear coefficient gives $R=\sqrt a x_t/b+\sqrt A x_0/(1-A)$. Replacing the quadratic by $P(z-R/P)^2$ only changes a constant. Compare to the normal density. The posterior variance is $1/P$ and the mean is $R/P$.

$$
\tilde\beta_t=\frac{b(1-A)}{1-aA},\qquad
\tilde\mu_t=\frac{\sqrt A b\,x_0+\sqrt a(1-A)x_t}{1-aA}.
$$

For $A=0.8,a=0.5,x_0=2,x_t=0.49$ the variance is $0.1/0.6=0.1667$ and the mean is approximately $(0.8944+0.0693)/0.6=1.6062$. At $t=1$ take the clean endpoint directly. The previous state is then known if conditioned on $x_0$.

## Replace what we cannot observe

At generation time we only have $x_t$. Substitute the denoiser's estimated clean sample from the previous lesson. Collecting the terms in $x_t$ and predicted noise gives the mean

$$
\mu_\theta=\frac{1}{\sqrt a}\left(x_t-\frac{b}{\sqrt{1-aA}}\epsilon_\theta(x_t,t)\right).
$$

One DDPM choice draws $\mu_\theta+\sqrt{\tilde\beta_t}\eta$ with fresh independent normal $\eta$. Other variance choices exist. The exact posterior conditioned on clean data was Gaussian. The learned reverse transition without clean data is an approximation.

A deterministic DDIM step instead combines the predicted clean value with **the same predicted noise** at the earlier level. For an earlier cumulative retention $A$, including a skipped level, use $\sqrt A\hat x_0+\sqrt{1-A}\hat\epsilon$. With $A=0.8$, $\hat x_0=2$, $\hat\epsilon=-1$ this gives about 1.342. Removing the random term from the DDPM update alone gives a different answer.

Start at a nearly standard normal terminal state. Recompute predictions at every chosen time and move toward clean data. Using fewer calls can lose detail. Compare both samplers with fixed initial noise across multiple seeds. Never feed the true training noise into an inference demo and call it a learned prediction.

See [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) for the family of intermediate stochastic choices.

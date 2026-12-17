---
module: 25
order: 1
title: "How to add exactly the right amount of noise"
summary: "Build a corruption process one step at a time, then bypass the chain and train a noise predictor."
prerequisites: ["vae","backprop"]
objectives: ["Derive the cumulative signal and noise coefficients","Compute the full backward pass of a time-conditioned predictor"]
quiz: [{"question":"Two steps preserve 0.8 and 0.5 of the previous signal variance. What is the final noise standard deviation?","options":["0.6","√0.6","√0.4"],"answer":1,"hint":"First multiply retention factors. Noise fills the remaining variance.","explanation":"Retained variance is 0.4. Noise variance is 0.6, so multiply unit noise by its square root."},{"question":"At training time, why can we skip generating earlier noisy states?","options":["The predictor already knows the answer","The loss ignores noise","We can sample the correct marginal directly"],"answer":2,"hint":"Consider the sum of independent normal variables.","explanation":"The cumulative formula gives the same conditional distribution given clean data. It does not recover a particular trajectory."}]
---

## Turn generation into a sequence of smaller problems

Drawing a convincing picture in one operation is hard. Removing a faint disturbance from a picture sounds easier. If we can train a network to handle many disturbance levels, can we begin with pure static and repeatedly clean it? We first need a precise description of damage.

Consider one brightness measurement $x_0$. A Gaussian noise variable $\epsilon$ has mean zero and variance one. Adding noise repeatedly without scaling makes variance grow. We want to replace a fraction of the variation with noise at each step. Choose a number $0<\beta_t<1$ for step $t$ and set $\alpha_t=1-\beta_t$. The list of these choices is the noise schedule.

## Why square roots appear

Scaling a random quantity by $c$ scales its squared deviations by $c^2$. Independent terms have additive variances. If the previous state has variance one and fresh noise is independent, the following output also has variance one.

$$
x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon_t
$$

Fixing $x_{t-1}$ leaves only the new noise random. The conditional law, written using a normal distribution with mean and variance as its arguments, is

$$
q(x_t|x_{t-1})=\mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_t).
$$

Here $q$ is our chosen corruption process. Its next step depends on the present state alone given the time. This is the Markov property. For a vector of pixels, draw independent noise in each coordinate. That gives covariance $\beta_t I$ where the identity $I$ leaves coordinates unmixed.

## Unroll twice, then skip ahead

Substitute the first step into the second.

$$
x_2=\sqrt{\alpha_2\alpha_1}x_0+\sqrt{\alpha_2\beta_1}\epsilon_1+\sqrt{\beta_2}\epsilon_2.
$$

The last two terms are independent Gaussian contributions. Together they form a zero-mean Gaussian with variance $\alpha_2(1-\alpha_1)+(1-\alpha_2)=1-\alpha_2\alpha_1$. At each new step the existing signal is multiplied by another square root. Call the accumulated product $\bar\alpha_t=\prod_{i=1}^t\alpha_i$. The same argument gives

$$
q(x_t|x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,1-\bar\alpha_t),\qquad
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon.
$$

The single $\epsilon$ represents all the preceding noise combined. These equations describe a distribution. Independently drawing a new noise at every displayed time using this shortcut gives correct snapshots but does not simulate a connected Markov path.

Take $x_0=2$, retention factors 0.8 and 0.5 and combined noise $-1$. The signal contribution is $2\sqrt{0.4}=1.265$. The noise contributes $-\sqrt{0.6}=-0.775$. The resulting observation is about 0.490. When the product is very small, the clean contribution almost disappears.

## Teach a network using noise we know

Sample a clean example, a random step from 1 through $T$ and one noise array. By recording that noise we have a free target. A model $\epsilon_\theta(x_t,t)$ with parameters $\theta$ predicts it. Without the time index, it would have to guess how much corruption to expect. The simplified DDPM objective averages squared discrepancies.

$$
L=E_{x_0,t,\epsilon}\left[\|\epsilon_\theta(x_t,t)-\epsilon\|^2\right].
$$

Randomly sampling times estimates the average across all levels without one update per level. At a fixed observation many noise values may be plausible. The best squared-error prediction is their conditional mean. To see this, write the error around the mean. The mixed term averages to zero, leaving the variance plus the squared distance of the prediction from that mean. The model cannot generally identify the exact random draw.

## One complete backward pass

Use a tiny predictor $h=\tanh(wx_t+u t/T+b)$ and $\hat\epsilon=vh+c$. The first two weights mix observation and time. The offsets allow shifts. Let the observation be 0.490, normalized time 1, $w=1$, $u=-0.490$, $v=2$, $b=c=0$. The hidden input is zero, so $h=0$ and the prediction is zero. With target $-1$ the loss is 1.

The arriving derivative $g=2(\hat\epsilon-\epsilon)=2$ gives $\partial_v L=gh=0$ and $\partial_c L=g=2$. Across the output weight and tanh, the hidden input receives $d=gv(1-h^2)=4$. Thus $\partial_w L=dx_t=1.96$, $\partial_u L=dt/T=4$, and $\partial_b L=d=4$. Here $d$ is a number multiplying each input. Even a zero hidden output can carry gradient to earlier weights.

The clean data, sampled noise, schedule and time are fixed for this update. The model ran once. Ordinary training does not differentiate through an entire reverse sampling run. In an image model the final derivative is one number per pixel, divided by the pixel count for a mean reduction. A U-Net downsamples to aggregate context, then upsamples and combines earlier features at matching resolutions. At a concatenation split the gradient by channel. Where a feature fed both a skip and a deeper layer, add their gradients.

## Recover an estimate

Subtract predicted noise and undo the signal scale.

$$
\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon)/\sqrt{\bar\alpha_t}.
$$

With perfect noise in our example this returns 2. At high corruption the tiny denominator amplifies errors. The next lesson derives how to move just one step back instead. See the [original DDPM paper](https://arxiv.org/abs/2006.11239) for the distinction between its variational bound and simplified training loss.

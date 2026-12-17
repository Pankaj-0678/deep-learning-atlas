---
title: "The hidden paths in normalization"
module: 9
order: 3
summary: "Trace how one feature changes its neighbors when a layer uses a shared mean and scale."
objectives: ["Choose normalization axes for batch, layer and RMS normalization","Derive and test gradients through centering and scaling"]
prerequisites: ["regularization"]
quiz: [{"question":"If all features of one example increase by the same amount before layer normalization, what changes?","options":["Only the mean changes, among the mean, variance and normalized features","Only the variance changes","Each normalized feature grows"],"answer":0,"hint":"Subtract the new mean from the shifted features.","explanation":"Centering cancels a common shift exactly, so variance and normalized values stay fixed. Each feature has a path through the mean."},{"question":"For an ordinary dense batch shaped (examples, features), which values enter the mean for layer normalization?","options":["The whole batch","The same feature in every example","All features of one example"],"answer":2,"hint":"Would the answer depend on another example?","explanation":"Layer normalization here uses one row. Batch normalization normally uses the feature column, while a global mean would mix both axes."}]
---

## Choose what should be comparable

Suppose a layer produces feature scores $[101,103,105]$. Another example gives $[-1,1,3]$. Their relative patterns agree, but a sigmoid would saturate on the entire first row. Subtract a typical value and divide by a typical spread to expose the pattern. This deliberately discards some information, so consider whether absolute level matters for your task.

For an array of shape $(B,D)$ with examples in rows, **layer normalization** computes statistics across the $D$ features of each example. **Batch normalization** for a dense layer computes them across $B$ examples per feature during training, usually using saved running statistics at evaluation. The group over which statistics are shared determines which coordinates interact during backpropagation.

## Center and scale one group

For one group of $n$ values, define its mean $\mu$, centered values $c_i$, variance $v$, inverse scale $r$ and normalized values $u_i$. The small positive $\epsilon$ prevents division by zero. Use a learned gain $\gamma_i$ and shift $\beta_i$ for each feature.

$$
\mu=\frac1n\sum_i x_i,\quad c_i=x_i-\mu,\quad v=\frac1n\sum_i c_i^2,\quad
r=(v+\epsilon)^{-1/2}
$$

$$
u_i=c_i r,\qquad y_i=\gamma_i u_i+\beta_i
$$

For easy arithmetic take $x=[1,2,3]$, $\epsilon=1/3$, unit gains and zero shifts. Then $\mu=2$, $c=[-1,0,1]$, $v=2/3$, $r=1$ and $y=[-1,0,1]$. The unusually large stabilizer makes the example exact. The variance after normalization is $v/(v+\epsilon)$, which approaches one when $\epsilon$ is tiny relative to $v$.

## Reverse the shared scale

Let $g_i=\partial L/\partial y_i$ for a scalar loss $L$. Gain and shift receive $g_i u_i$ and $g_i$ respectively, summed over every use of the same parameter. The gradient arriving at $u_i$ is $a_i=g_i\gamma_i$.

Each product $u_i=c_i r$ sends $a_i r$ directly to $c_i$ and $a_i c_i$ to the shared inverse scale. Sum the latter contributions and apply the power rule.

$$
\frac{\partial L}{\partial r}=\sum_j a_j c_j,\qquad
\frac{\partial L}{\partial v}=-\frac12 r^3\sum_j a_j c_j
$$

Since $\partial v/\partial c_i=2c_i/n$, the total derivative reaching $c_i$ is

$$
b_i=a_i r-\frac{c_i r^3}{n}\sum_j a_j c_j
=r\left(a_i-u_i\,\mathrm{mean}(au)\right).
$$

Here $\mathrm{mean}(au)$ averages corresponding products. The factor two from the square cancels the half from the inverse square root.

## Reverse the shared mean

Every centered coordinate subtracts the same mean, giving $-\sum_j b_j$ at $\mu$. Each input contributes $1/n$ to that mean as well as passing directly to its centered value. Therefore the input derivative is $b_i-\mathrm{mean}(b)$. Centered values sum to zero, so the average of $u$ is zero and the expression simplifies.

$$
\frac{\partial L}{\partial x_i}=r\left(a_i-\mathrm{mean}(a)-u_i\,\mathrm{mean}(au)\right)
$$

With upstream $[1,2,0]$ in our example, $a=g$, $\mathrm{mean}(a)=1$ and $\mathrm{mean}(au)=-1/3$. The result is $[-1/3,1,-2/3]$. Its entries sum to zero. If all inputs moved equally, centering would remove the change. This gives a practical debugging check.

## What if we skip centering?

**RMS normalization** divides by the square root of the mean of $x_i^2$ plus $\epsilon$. Set $c=x$ and keep the scale calculation. There is no mean-subtraction path, so the input derivative is simply $b_i$. A uniform shift can now change the answer. For batch normalization with fixed evaluation statistics there are no gradient paths through those statistics, leaving only the direct gain-times-scale path.

The NumPy example keeps reduced dimensions to broadcast over the right rows. Change `axis=1` to `axis=0` throughout the statistic calculations for dense batch statistics. Feature gains are still shared across rows. See the papers on [layer normalization](https://arxiv.org/abs/1607.06450) and [batch normalization](https://arxiv.org/abs/1502.03167).

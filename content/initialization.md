---
title: "Keep deep signals in range"
module: 9
order: 4
summary: "Choose an initialization scale, locate vanishing gradients and clip an unusually large update direction."
objectives: ["Derive Xavier and He initialization scales from squared signal size","Distinguish clipping, learning-rate schedules and numerical repairs"]
prerequisites: ["normalization","activations"]
quiz: [{"question":"For a ReLU layer with 128 inputs, what standard deviation does the fan-in He rule use?","options":["0.015625","0.125","0.25"],"answer":1,"hint":"The variance is 2 / 128. Take its positive square root.","explanation":"Two over 128 equals 1/64. Its square root is 1/8. The first choice uses the variance directly and the last doubles the correct scale."},{"question":"A gradient (6, 8) is globally clipped to norm 5. What vector reaches the optimizer?","options":["(5, 5)","(0.6, 0.8)","(3, 4)"],"answer":2,"hint":"Scale the entire vector by the ratio of desired to original length.","explanation":"Its original length is 10. Scaling by 0.5 retains direction. Clamping entries independently rotates it and unit normalization makes it unnecessarily small."},{"question":"Early hidden-layer gradients are nearly zero while later layers have large gradients. What diagnostic is most informative?","options":["Inspect per-layer activations and derivative scales","Clip gradients even more aggressively","Report only the final mean loss"],"answer":0,"hint":"Locate the first stage at which scale changes sharply.","explanation":"Saturated activations and small weight products can shrink signals. Clipping limits excessive sizes and cannot restore a lost gradient. The final loss alone cannot localize the problem."}]
---

## Why identical neurons can stay identical

Suppose two hidden units start with exactly the same input weights, biases and outgoing weights. Their activations match on every example. Their incoming gradients also match, so a deterministic update preserves the equality. We have paid for two features while effectively learning one. Independent random weights help break this symmetry. Biases can still begin at zero.

The size of the random numbers matters. A chain of ten scalar multiplications by 0.5 reduces a unit signal to $0.5^{10}\approx0.000977$. Ten multiplications by 2 amplify it to 1024. The chain rule repeats these factors backward. Such products are a source of **vanishing** and **exploding gradients**.

## Estimate the forward scale

One neuron receives $n$ inputs. Ignore bias at initialization. Its score is $z=\sum_{j=1}^n w_j x_j$. Assume the weights are independent, centered at zero, independent of the input vector, and have common variance $s^2$. Suppose each input has the same second moment $q=E[x_j^2]$. The second moment measures average squared size, including any nonzero mean.

Expand the square. Cross terms contain distinct independent weights with zero means, giving zero expectation. Each remaining diagonal term factors into the weight and input second moments.

$$
E[z^2]=\sum_j E[w_j^2] E[x_j^2]=ns^2q
$$

For a linear layer preserving squared size we want $ns^2=1$, giving variance $1/n$. The number of inputs to each unit is called **fan-in**.

## Account for the return trip

For $m$ outputs, the backward product $W^\top g$ sums $m$ weighted contributions per input. The number of outgoing connections is **fan-out**. Under similar simplifying independence assumptions, squared gradient size scales approximately by $ms^2$. Matching both directions exactly is impossible with a single variance if $m\ne n$. One compromise sets the average of the two multipliers to one.

$$
\frac{n+m}{2}s^2=1\qquad\Rightarrow\qquad
s^2=\frac{2}{n+m}
$$

This is the unit-gain **Xavier** or Glorot variance. For 64 inputs and 32 outputs it is $2/96$, giving standard deviation about 0.1443. A normal random-number generator usually takes standard deviation, so pass the square root.

## Rectification changes the calculation

Assume the scores have a distribution symmetric about zero. ReLU discards the negative half, which accounts for half of the expected squared size by symmetry. Therefore $E[\mathrm{ReLU}(z)^2]=ns^2q/2$. Setting this equal to $q$ gives the **He** fan-in variance $2/n$. At 64 inputs the standard deviation is about 0.1768.

This argument tracks second moments. ReLU outputs have a positive mean, so their variance need not equal their second moment. The assumptions can deteriorate as training couples weights, inputs and gradients. See [Glorot and Bengio](https://proceedings.mlr.press/v9/glorot10a.html) and [He and colleagues](https://arxiv.org/abs/1502.01852) for the initialization principles.

## Diagnose before changing the optimizer

The script feeds a fixed batch through eight randomly initialized square ReLU layers. It samples independent matrices with the same seeded sequence across settings, changing only their scale. Inspect the root mean square at each depth. Random variation is expected even with the derived scale.

For a trained system, record the size of activations and gradients by layer. If every layer has zero gradients, check whether the loss is connected to the model. If a value becomes infinite, identify the first operation to produce it. Taking the log of zero or exponentiating an enormous score requires a numerically stable formula. Clipping cannot repair an undefined derivative.

## Limit the size of an exceptional gradient

Global norm clipping treats all parameter gradients as one vector $g$. For positive threshold $c$, leave $g$ alone when $\|g\|_2\le c$. Otherwise scale it by $c/\|g\|_2$. At $g=[6,8]$ and $c=5$ the norm is 10, so the clipped gradient is $[3,4]$. Apply this after accumulating the batch and before the optimizer update. An adaptive optimizer can still transform the direction and scale afterward.

A **learning-rate schedule** changes every step's multiplier over training. A warmup can increase it gradually at the beginning. Cosine annealing then lowers it smoothly. For a decay lasting $T$ steps, the multiplier $(1+\cos(\pi t/T))/2$ starts at one, reaches one half halfway and finishes at zero. Here $t$ counts steps since decay began and $\pi$ is half a turn in radians. Keep the same schedule when comparing initialization schemes so the two effects are distinguishable.

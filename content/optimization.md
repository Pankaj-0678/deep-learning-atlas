---
title: "From gradient descent to AdamW"
module: 9
order: 1
summary: "Test update rules on a loss whose optimum you can see and diagnose an overshoot."
objectives: ["Derive a stable range of step sizes for a quadratic","Compute momentum, Adam bias correction and decoupled weight decay"]
prerequisites: ["backprop"]
quiz: [{"question":"On the worked loss, rate 2 starts at w = 5. Where is w after two ordinary gradient steps?","options":["3","1","5"],"answer":2,"hint":"The initial error is 2 and the multiplier is 1 minus the rate.","explanation":"The error changes sign twice, with unchanged size. The first step reaches 1 and the second returns to 5."},{"question":"With first gradient 4 and β₁ = 0.9, what is the first corrected mean in Adam?","options":["0.4","4","40"],"answer":1,"hint":"The initial mean receives only a tenth of the observation.","explanation":"The stored mean is 0.4. Dividing by 1 − 0.9 restores 4. Dividing the original gradient instead would incorrectly produce 40."}]
---

## Separate the gradient from the update

Backpropagation tells us the local slope. An **optimizer** decides how far and in which direction to change parameters. To evaluate that decision, use a scalar problem with a known answer. Let $L(w)=\tfrac12(w-3)^2$. The minimum is at 3, and the slope $g=w-3$ points uphill.

The gradient descent update is $w'=w-\eta g$. Subtract 3 from both sides to track the remaining error.

$$
w'-3=(1-\eta)(w-3)
$$

At $w=5$ and rate $\eta=0.25$ the error shrinks from 2 to 1.5. At rate 1.5 it flips sign and halves. At rate 2 it flips forever, and above 2 it grows. We need $|1-\eta|<1$ for convergence from any starting point. Scaling the loss also scales the gradient, so these bounds are specific to this example.

## Estimate the gradient with fewer examples

For a dataset mean, the gradient is the mean of example gradients. **Full-batch descent** uses all examples per update. **Stochastic gradient descent** in its single-example form samples one example uniformly. Its expected gradient equals the full mean. A **mini-batch** averages several examples to reduce variability while still taking frequent steps. Practitioners often use SGD to include mini-batches.

If gradients are 6 and −2, the full mean is 2. A single draw may even point the other way. Shuffle training examples before grouping when order carries no information. Keep the original order within a sequence. Log whether the loss is summed or averaged before changing batch size.

## Carry a memory of direction

In a narrow valley, small sideways errors may cause alternating gradients. A running average cancels some oscillation while reinforcing consistent progress. One **momentum** convention uses

$$
m_t=\beta m_{t-1}+(1-\beta)g_t,\qquad
w_t=w_{t-1}-\eta m_t.
$$

Here $t$ counts steps, $m_0=0$ and $0\le\beta<1$. At $\beta=0.8$ and gradients 6 then −2, $m_1=1.2$ and $m_2=0.96-0.4=0.56$. Some implementations omit the factor $1-\beta$ and use a differently scaled learning rate. Nesterov momentum in a look-ahead formulation evaluates the gradient after a tentative move along the previous velocity.

## Scale each coordinate separately

A feature with consistently large gradients may need smaller steps. **AdaGrad** accumulates squared gradients per coordinate and divides by the square root of that sum plus a stabilizer. The sum can grow until progress stalls. **RMSProp** forgets old squares using a moving average. **Adam** combines that second estimate with a moving average of the signed gradient.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

All products, squares and divisions here act per coordinate. Both buffers start at zero. For a constant gradient $g$, expanding the first recurrence gives $(1-\beta_1)(1+\beta_1+\cdots+\beta_1^{t-1})g=(1-\beta_1^t)g$. The same argument applies to the square. Divide out these factors to correct the initial shrinkage.

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\quad
\hat v_t=\frac{v_t}{1-\beta_2^t},\quad
w_t=w_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

With $g_1=2$, $\beta_1=0.9$ and $\beta_2=0.999$, the buffers become 0.2 and 0.004. Their corrected values are 2 and 4. At rate 0.1 and tiny positive $\epsilon$ the first step subtracts almost 0.1. The stabilizer avoids division by zero.

## Decouple shrinkage

For ordinary gradient descent, adding $\lambda w^2/2$ to the objective adds $\lambda w$ to the gradient, equivalent to multiplying the old weight by $1-\eta\lambda$ before subtracting the data update. In Adam, adding this term inside the gradient also changes both buffers. **AdamW** applies the shrinkage separately. At $w=5$, rate 0.1 and decay 0.01, shrinkage subtracts an additional 0.005. The regularized optimum may differ from the unregularized one.

The script prints traces, with steps numbered from one for bias correction. Compare the final distance from 3 at several rates. One easy loss cannot establish that any optimizer wins generally. See [Kingma and Ba on Adam](https://arxiv.org/abs/1412.6980) and [Loshchilov and Hutter on weight decay](https://arxiv.org/abs/1711.05101).

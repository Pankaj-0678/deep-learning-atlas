---
title: "Differentiate a complete Transformer block"
module: 20
order: 1
summary: "Derive layer normalization and follow the tied embedding, attention and residual gradients into one manual NumPy update."
objectives: ["Reverse a masked language prediction graph from a scalar loss.","Explain why layer normalization couples all features.","Check a repeated lookup and tied output weight against automatic differentiation."]
prerequisites: ["transformer"]
quiz:
  - {"question":"Word ID 0 appears at positions 1 and 3. Which contributions belong to its tied table row?","options":["Only the output projection","Both input rows and its output projection row","Only the later lookup"],"answer":1,"hint":"Imagine perturbing the same stored row in every place it is read.","explanation":"One parameter serves three roles. Replacing instead of adding a contribution can drop earlier lookups or the projection path."}
  - {"question":"Why does one feature's loss gradient depend on other features during layer normalization?","options":["The mask connects future positions","Every row shares the same hidden state","Each feature contributes to the row mean and variance"],"answer":2,"hint":"Perturb one component and recompute the other normalized entries.","explanation":"Statistics couple features within a single position. Attention is a separate route between tokens. No shared recurrent state is required."}
  - {"question":"Two residual sublayers run consecutively. What enters the earlier sublayer's reverse pass?","options":["The total gradient returned by reversing the later sublayer","Only the gradient of the second branch","Only the raw gradient of the logits"],"answer":0,"hint":"Each residual addition contributes an identity path and a transformed path.","explanation":"The earlier representation is used along both routes. Ignoring one loses credit. Raw logits also have the wrong meaning and usually a different width."}
---
## Start at the scalar

Use the [worked Transformer](/lessons/transformer/). Every token is a row. A bar means the derivative of the same scalar loss with respect to an array of matching shape. For vocabulary logits $F=ZE^\top$, let $U$ be the row softmax and $T$ the number of target positions. The mean loss is $L=-\sum_t\log U_{t,y_t}/T$.

Substituting softmax gives one negative target score plus the log of the sum of exponentials per row. Differentiating the log term returns the probability. The target term subtracts one at the observed class. Divide by $T$ once for the mean.

$$
D_{tj}=\bar F_{tj}=(U_{tj}-\mathbf{1}_{j=y_t})/T.
$$

For the first position in “we see we”, the target is see. The incoming row is approximately $(0.311648,-0.322490,0.010843)$. Its entries sum to zero before rounding. If a padded sequence has only two scored tokens, omit padded rows and divide by two.

Each score is a dot product of a hidden row with a vocabulary row. The hidden row receives a weighted sum of vocabulary vectors. The vocabulary row receives a weighted sum of hidden vectors.

$$
\bar Z=DE,\qquad \bar E_{\mathrm{output}}=D^\top Z.
$$

Keep that second matrix. The input lookup uses the same parameters, and its contribution is still to come.

## Reverse the feedforward residual

The forward equations were $Z=Y+HB$, $H=\tanh(MA)$ and $M=\operatorname{LN}_2(Y)$. The addition copies the upstream gradient unchanged down both paths. One copy contributes directly to $\bar Y$. Use the other to undo the product with $B$.

$$
\bar B=H^\top\bar Z,\qquad \bar H=\bar ZB^\top.
$$

Let $J$ denote the derivative of the loss with respect to the preactivation $MA$, meaning $J=\partial L/\partial(MA)$. Multiply matching entries by the tanh slopes.

$$
J=\bar H\odot(1-H^2),\qquad \bar A=M^\top J,\qquad \bar M=JA^\top.
$$

For inner width $f$ and model width $d$, $J$ has shape $(T,f)$ and $\bar A$ has shape $(d,f)$. The residual still requires $B$ to return $f$ features to $d$.

## Derive the normalization backward pass

Zoom into one row $x$ of width $d$. Let $\mu$ be its mean, $c=x-\mu$, $r=\sqrt{\operatorname{mean}(c^2)+\epsilon}$ and $z=c/r$. The normalized output $m=\gamma\odot z+\beta$ has incoming rate $g$. Gain and bias are shared by all rows. Accumulate $g\odot z$ for gain and $g$ for bias. Pass $u=g\odot\gamma$ into $z$.

First pretend the denominator is fixed. The direct signal to $c$ is $u/r$. Changing the denominator also changes every coordinate of $z$. Add all contributions to its scalar gradient:

$$
\bar r=-\sum_j u_j c_j/r^2.
$$

The derivative of $r$ with respect to $c_i$ is $c_i/(dr)$ because the factor 2 from the square cancels the half from the root. Multiplying by $\bar r$ and adding the direct route yields

$$
\bar c_i=\frac{u_i-z_i\operatorname{mean}(u\odot z)}{r}.
$$

Finally $c_i=x_i-\mu$ sends its gradient directly to $x_i$ and its negative into the mean. Each feature contributes $1/d$ to that mean, so subtract the average of $\bar c$. Since the centered $z$ has mean zero, the result simplifies to

$$
\bar x=\frac{u-\operatorname{mean}(u)-z\operatorname{mean}(u\odot z)}{r}.
$$

For $x=(1,0,0)$, unit gains and $g=(1,0,0)$, we have $r\approx0.471415$, $z\approx(1.414182,-0.707091,-0.707091)$ and mean $u=1/3$. The large terms nearly cancel. A common shift to all input entries cannot change the normalized output, so the resulting gradient must sum to zero. Use this invariant to catch a mistaken reduction axis. [Layer Normalization](https://arxiv.org/abs/1607.06450) explains why the statistics belong to each example.

Apply this rule to the second normalization and add back the direct path: $\bar Y=\bar Z+\operatorname{LN}_2^{\mathrm{back}}(\bar M)$. Here the backward function uses cached values from the forward call.

## Reverse the attention residual

For $Y=X+CW_O$ the direct path to $X$ gets $\bar Y$. The output weights receive $C^\top\bar Y$ and the context receives $\bar C=\bar YW_O^\top$. With several heads, split this last matrix into the same feature groups that were concatenated. Each group reverses its own head.

For a single head with $C=PV$, reverse the [attention read](/lessons/attention/) as follows. Write $k$ for key width and $S$ for the scaled scores.

$$
\bar V=P^\top\bar C,\quad \bar P=\bar C V^\top,\quad
\bar S=P\odot(\bar P-\operatorname{rowsum}(P\odot\bar P)).
$$

The row sum retains a singleton column so every entry in a row subtracts the same weighted mean. Future probabilities are zero, making their score gradients zero as well. The first row attends to only one key. Its score gradient vanishes even though its value route remains active.

$$
\bar Q=\bar S K/\sqrt k,\qquad \bar K=\bar S^\top Q/\sqrt k.
$$

For $A'$ equal to $Q,K,V$ in turn, the projection receives $N^\top\bar A'$. The shared normalized input $N$ receives the sum $\bar Q W_Q^\top+\bar K W_K^\top+\bar V W_V^\top$. Add contributions from every head, reverse the first normalization, then merge the identity path to get $\bar X=\bar Y+\operatorname{LN}_1^{\mathrm{back}}(\bar N)$. A stack repeats this entire procedure from the last block to the first.

## Merge the lookup and output routes

The forward input was $X_t=E_{\mathrm{id}_t}+R_t$. Therefore $\bar R_t=\bar X_t$. Each embedding row $j$ collects

$$
\bar E_j=(D^\top Z)_j+\sum_{t:\mathrm{id}_t=j}\bar X_t.
$$

Both uses of “we” belong to row zero. In NumPy `np.add.at(de, tokens, dx)` preserves repeated contributions. Buffered indexing such as `de[tokens] += dx` can lose one. The unused input word “now” still receives a signal through the output projection.

| E row | First feature | Second | Third |
|---|---|---|---|
| we | 2.367307 | −2.824637 | 0.782247 |
| see | −2.712266 | 1.458903 | 0.893232 |
| now | 0.049033 | 0.014640 | −0.028457 |

For one gradient step of size 0.05 the first entry changes from 1 to $1-0.05(2.367307)\approx0.881635$. Use the same old weights for all derivatives before applying any updates.

## Verify each implementation

The NumPy version prints the forward trace and returns twelve gradients. The PyTorch and TensorFlow versions use separate parameter objects even where several matrices start at the identity. Reusing a single trainable object there would accidentally tie the projections too.

The tests perturb each parameter entry by $\pm10^{-5}$, rerun the whole mean loss and divide the difference by $2\cdot10^{-5}$. They also compare with both frameworks in double precision. In the supplied example the manual run drops from 3.058664 to about 0.054317 over 100 plain gradient steps. The training sequence is the entire dataset. This measures fitting and says nothing about novel messages.

**Fault injection.** Remove only the direct $\bar Y$ term in the last residual merge. Test the position and feedforward matrices separately. The position gradient now fails because it lies upstream of the missing edge. The feedforward weights can still pass because their derivatives were calculated before that branch was lost.

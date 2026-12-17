---
title: "Backpropagation through time"
module: 14
order: 1
summary: "Follow a later forecast into an earlier memory. Compute every shared weight gradient by hand, then check it numerically."
objectives: ["Separate the immediate and future contributions to a state.","Derive the reverse loop and audit every shape.","Diagnose missing, vanishing and exploding gradients.","Check a truncated gradient by holding boundary states fixed."]
prerequisites: ["rnn"]
quiz:
  - {"question":"At step two the immediate contribution is −1.128853. The future contributes +0.933473. What enters the tanh backward rule?","options":["−1.053756","−0.195380","−1.128853"],"answer":1,"hint":"A state has two outgoing edges. Both affect the same scalar loss.","explanation":"Contributions add before applying the local derivative. Multiplication would chain parallel routes. Dropping the future ignores the third loss."}
  - {"question":"Why is the first local contribution to dWhh zero?","options":["The previous state is zero","The first forecast is correct","The gradient cannot cross the first step"],"answer":0,"hint":"Find the factor paired with da in dWhh.","explanation":"The local factor is h₀. The forecast is wrong and the gradient sent to h₀ is about 0.804145, even though h₀ is fixed."}
  - {"question":"A programmer replaces dWxh += da @ x.T by assignment. Which value remains after this reverse loop?","options":["2.364123","1.166842","1.005181"],"answer":2,"hint":"The last loop iteration processes the earliest observation.","explanation":"The first value is the accumulated gradient. The second is the contribution at time 3, which gets overwritten. Only time 1 survives."}
  - {"question":"Day three reads a detached h₂. Which test checks this truncated dWhh?","options":["Recompute all states for both perturbations","Give day three the original h₂ for both perturbations","Start day three from zero for both perturbations"],"answer":1,"hint":"A detached state keeps its value. What response to a weight change does the backward pass assume for it?","explanation":"Use the original h₂ at the boundary while perturbing every use of Whh. Recomputing that incoming value restores the missing path and checks full BPTT. Replacing it with zero changes the forward forecast and removes the local day-three contribution."}
  - {"question":"With zero states and Whh = 2, the last loss sends a gradient of 128 to h₁. What does this imply for dWhh?","options":["It must be 128","It must be at least 2","It is zero"],"answer":2,"hint":"For each use of the shared weight, multiply da by the state that entered that use.","explanation":"Every local recurrent contribution contains a zero previous state, including the fixed h₀. The large signal is a derivative with respect to a state. It places no positive lower bound on this weight derivative."}
---
## A mistake tomorrow can teach us about today

On day two the weather network favored rain when sun came next. Should its hidden state increase? Raising the state increases the sun score and lowers the rain score. That helps this forecast. But the same state feeds day three, where we want rain. Today and tomorrow disagree.

Our objective is still a **single scalar**, $L=L_1+L_2+L_3=3.228872$. All derivatives in this lesson refer to that sum. Reopen the [three-day forward table](/lessons/rnn/) alongside this calculation. We use its fixed parameters, columns and unrounded cache.

Imagine temporarily labeling each use of $W_{hh}$ with a different day. Ordinary [backpropagation](/lessons/backprop/) can now differentiate a finite graph. In the real model, changing one shared parameter changes all its copies together. The chain rule adds their derivatives. This reverse walk through the unrolled graph is **backpropagation through time** (BPTT).

## Start with the local forecast

At time $t$, write $o$ for the class scores, $p$ for their softmax and $y$ for the target index. Substitute softmax into the negative log probability:

$$
L_t=-o_y+\log\left(\sum_j e^{o_j}\right).
$$

For score $o_i$, the first term contributes $-1$ only at the target. The log contributes the reciprocal of the sum times its derivative $e^{o_i}$. Thus $\bar o_i=p_i-\mathbf{1}_{i=y}$, where the indicator equals one for a true condition and zero otherwise. Scores here have only this one loss as a child. Teacher forcing makes tomorrow's input independent of today's score.

In the code `dy` means the score gradient, with shape $(C,1)$. `probabilities.copy()` keeps the forward cache intact. `dy[target] -= 1` subtracts the one-hot target without allocating another vector. The entries of `dy` must sum to approximately zero. Adding a constant to all class scores cannot change a probability.

## Trace the two paths from memory

A bar denotes the gradient of $L$ with respect to the marked quantity. The current output $o_t=W_{hy}h_t+b_y$ sends back $W_{hy}^\top\bar o_t$. The next preactivation $a_{t+1}=W_{xh}x_{t+1}+W_{hh}h_t+b_h$ sends back $W_{hh}^\top\bar a_{t+1}$. There is no edge beyond the final state, so initialize its future contribution to zero.

$$
\bar h_t=W_{hy}^\top\bar o_t+W_{hh}^\top\bar a_{t+1}.
$$

For the first product, changing hidden coordinate $j$ by a small amount changes every score $i$ at rate $(W_{hy})_{ij}$. Weight each rate by its score gradient and sum over $i$. This reads a **column** of the old matrix as a row in the reverse map. The same argument explains the recurrent transpose.

We must convert $\bar h_t$ into the gradient of the preactivation. For a scalar $a$, put $s=e^{2a}$. Then $\tanh a=(s-1)/(s+1)$ and $ds/da=2s$. The quotient rule gives

$$
\frac{d\tanh a}{da}
=\frac{(s+1)-(s-1)}{(s+1)^2}2s
=\frac{4s}{(s+1)^2}
=1-\left(\frac{s-1}{s+1}\right)^2.
$$

Each state coordinate depends on just its own preactivation. Multiply matching entries, denoted by $\odot$, to get $\bar a_t=(1-h_t^2)\odot\bar h_t$. Reusing the cached state avoids another exponential.

## Audit the reverse loop

Let input width be $D$, hidden width $H$ and class count $C$. Each statement contributes to the same loss. Here `@` is matrix multiplication, `*` is element-wise and `.T` swaps rows with columns.

| NumPy statement | Shape and reason |
|---|---|
| `dWhy += dy @ h.T` | $(C,1)(1,H)\to(C,H)$. Score $i$ depends on weight $ij$ at rate $h_j$. Pair every score derivative with every state value. |
| `dby += dy` | $(C,1)$. Each output bias adds directly to one score. |
| `dh = Why.T @ dy + dh_next` | $(H,C)(C,1)+(H,1)$. Combine the immediate forecast and later losses. |
| `da = (1 - h ** 2) * dh` | $(H,1)$. Scale each incoming entry by its tanh slope. |
| `dWxh += da @ x.T` | $(H,1)(1,D)\to(H,D)$. Pair each preactivation derivative with today's input features. |
| `dWhh += da @ previous.T` | $(H,1)(1,H)\to(H,H)$. The source for this edge was yesterday's state. |
| `dbh += da` | $(H,1)$. Hidden bias enters before tanh. |
| `dh_next = Whh.T @ da` | $(H,H)(H,1)\to(H,1)$. Distribute today's sensitivities back to yesterday's coordinates. |

Each weight update above is an **outer product**. For example, changing one recurrent weight $W_{ij}$ at time $t$ moves only $a_{t,i}$ at rate $h_{t-1,j}$. This gives entry $\bar a_{t,i} h_{t-1,j}$. Summing these outer products over all times is exactly what `+=` does. The future-state variable instead gets replaced. Its contents have already been included in `da`.

The array `dh_next` holds the contribution **from** the next step relative to the next loop iteration. It is a gradient, never a hidden state. For a trainable input representation also compute $\bar x_t=W_{xh}^\top\bar a_t$, a $(D,1)$ column.

## Compute all three reverse steps

Here $H=D=1$, $C=2$. Because the output weights are $(1,-1)^\top$ and the two score derivatives are opposites, the immediate gradient is twice the first score derivative.

**Time 3.** Subtract one from the rain probability. We get $\bar o_3=(0.679969,-0.679969)^\top$. The hidden gradient is $1(0.679969)+(-1)(-0.679969)+0=1.359937$. The local slope is $1-0.376814^2=0.858011$, so $\bar a_3=1.166842$. Send $0.8(1.166842)=0.933473$ to time 2.

**Time 2.** The target is sun. Now $\bar o_2=(-0.564427,0.564427)^\top$. Add $-1.128853+0.933473=-0.195380$. The local slope is $1-(-0.129574)^2=0.983211$. This gives $\bar a_2=-0.192100$ and a message of $-0.153680$ to time 1. The future has almost canceled the immediate request.

**Time 1.** We get $\bar o_1=(0.715904,-0.715904)^\top$. The hidden gradient is $1.431808-0.153680=1.278128$. Multiply by $1-0.462117^2=0.786448$ to get $1.005181$. The signal to $h_0$ is $0.804145$. The initial state is fixed, so this signal stops here.

The table records contributions before the optimizer takes any step. Output entries show only the first row. The second row is its negative in this two-class example.

| Time | $\bar W_{hy,1}$ | $\bar b_{y,1}$ | $\bar W_{xh}$ | $\bar W_{hh}$ | $\bar b_h$ | $\bar x_t$ |
|---|---|---|---|---|---|---|
| 3 | 0.256222 | 0.679969 | 1.166842 | −0.151192 | 1.166842 | 0.583421 |
| 2 | 0.073135 | −0.564427 | 0.192100 | −0.088773 | −0.192100 | −0.096050 |
| 1 | 0.330832 | 0.715904 | 1.005181 | 0 | 1.005181 | 0.502591 |
| Shared sum | 0.660188 | 0.831446 | 2.364123 | −0.239965 | 1.979923 | separate inputs |

For example, the first time-3 output entry is $0.679969(0.376814)$. The time-2 input weight contribution is positive because $(-0.192100)(-1)=0.192100$. Its recurrent contribution uses the previous positive state, $(-0.192100)(0.462117)=-0.088773$. Totals use unrounded values.

With a learning rate of 0.01, the recurrent weight becomes $0.8-0.01(-0.239965)=0.802400$ approximately. As a check, recompute the entire sequence at recurrent weights $0.80001$ and $0.79999$. The loss difference divided by $0.00002$ gives $-0.239964644$ to nine decimals. Changing just one use would verify only its local contribution.

## When memories span many steps

In the scalar network each backward hop along the memory path multiplies by $W_{hh}(1-h_t^2)$. If each factor is 0.8, twenty hops leave $0.8^{20}\approx0.0115$. At 1.3 per hop the product is about 190. These numbers describe one path. Fresh local losses can still produce large gradients even when distant signals vanish.

For several hidden coordinates the local Jacobian, or table of all state-to-state derivatives, is $J_t=\operatorname{diag}(1-h_t^2)W_{hh}$. The diagonal matrix scales one row per coordinate. A distant signal travels through a product of transposed Jacobians. For a fixed linear map, a direction mapped back onto itself with multiplier $\lambda$ grows as $\lambda^k$ after $k$ hops. In a real RNN the slopes and directions change, so the eigenvalues of $W_{hh}$ alone do not decide stability.

**Clip an explosion.** Concatenate all parameter gradients into $g$. If its Euclidean length exceeds a threshold $c$, use $cg/\lVert g\rVert$. A vector $(3,4)$ with limit 2 becomes $(1.2,1.6)$. This preserves direction and caps the update under plain gradient descent. It cannot restore a vanished path.

**Isolate one forecast.** In the [time lab](/labs/10/), try both gradient presets. Each sets $W_{xh}=0$ and uses eight observations. Every state stays at zero, so the last forecast gives both classes probability $1/2$. Since the final target is rain, its score derivatives are $(0.5,-0.5)^\top$. The final loss alone sends $1$ into $h_8$. It must cross seven edges to reach $h_1$. The tanh slope at each step equals one, so the absolute signal there is $|W_{hh}|^7$, or $0.0078125$ versus $128$. The bars isolate this path. The table includes all eight losses. Even in the exploding case, $\bar W_{hh}$ is zero because every previous state is zero.

## Keep a memory but cut its derivative

Imagine learning from a year's weather on a device that can store just two days of intermediate results. Resetting the memory every two days would change the forecasts. Instead, carry the last state of each two-day chunk into the next chunk as a fixed input. This is one form of **truncated BPTT**. The boundary keeps its forward value and blocks its returning gradient. We can process and discard each chunk's cache while accumulating weight gradients at a single set of weights. Updating between chunks is another training scheme. The lab keeps all days visible for comparison and updates once.

Reset the lab and choose **Chunks of 2 steps**. The chunks are days 1–2 and day 3. Write $w=W_{hh}$ and name the carried value $c=h_2=-0.129574$ approximately. The first two losses still depend on the first two states. The last loss now reads

$$
a_3=0.5+wc,\qquad h_3=\tanh(a_3),\qquad
L_3=\log(1+e^{2h_3}).
$$

The last equality follows by dividing both masses in the rain probability by $e^{-h_3}$ and taking the negative log. If $c$ varies with $w$, the product rule gives $da_3/dw=c+w\,dc/dw$. Detaching $c$ means treating $dc/dw$ as zero. We keep the direct term $c$. This explains exactly which entries change in the reverse pass.

| Day | Return from later days | $\bar a_t$ | Local contribution to $\bar w$ |
|---|---|---|---|
| 3 | 0 | $1.166842$ | $1.166842(-0.129574)\approx-0.151192$ |
| 2 | 0 at the cut | $(-1.128853)(0.983211)\approx-1.109901$ | $(-1.109901)(0.462117)\approx-0.512904$ |
| 1 | $0.8(-1.109901)\approx-0.887921$ | $(1.431808-0.887921)(0.786448)\approx0.427739$ | $0.427739(0)=0$ |

Summing even across the cut gives $-0.664096$. The forward loss is still $3.228872$. Only the rule for assigning credit has changed. With learning rate $0.01$ the truncated update gives $w\approx0.806641$. Replay the entire sequence with this weight to measure the new loss. The carried state can now change again.

## Which finite difference should agree?

Let $F(w,c)$ be the sum of all three losses when day three receives the fixed input $c$. In full BPTT we differentiate $F(w,h_2(w))$. For the truncated check first store $c_0=h_2(0.8)$ at full precision. In both trials recompute days one and two as usual but feed **the same** $c_0$ into day three. With $\epsilon=10^{-6}$ this gives

$$
\frac{F(0.8+\epsilon,c_0)-F(0.8-\epsilon,c_0)}{2\epsilon}
\approx -0.664096.
$$

Recomputing the input to day three in both trials instead yields the full derivative $-0.239965$. The difference comes from one discarded route. In this example $h_1$ is independent of $w$ because $h_0=0$. Thus $dh_2/dw=(1-h_2^2)h_1$ and the omitted term is $0.933473(0.983211)(0.462117)\approx0.424132$. Adding it back recovers the full gradient up to rounding.

**Predict before clicking.** Change to chunks of one step. Which of $\bar W_{hh}$ and $\bar W_{xh}$ changes from the two-step result? The extra cut affects only day one's returning gradient. Its previous state is zero, so $\bar W_{hh}$ stays the same. Its input is one, so the sum $\bar W_{xh}=\sum_t\bar a_t x_t$ changes from $2.704481$ to $3.402785$. A successful check of a single parameter can miss a broken path.

**Experiment.** Set `dh_next` to zero after every reverse iteration. Compare the resulting recurrent gradient with the finite difference. The model still predicts the same probabilities before updating, but the check now fails. This isolates a backward error from a forward error. For a longer mathematical treatment see [Dive into Deep Learning, Backpropagation Through Time](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html).

---
title: "GRUs and two ways to reset memory"
module: 16
order: 1
summary: "Combine a retained state and a fresh candidate, then test which side of the matrix the reset gate belongs on."
objectives: ["Calculate the two gates and candidate by hand.","Reverse the direct and gated paths.","Compare parameter counts under explicit bias conventions."]
prerequisites: ["bptt"]
quiz:
  - {"question":"With a keep fraction of 0.9, an old state of 2 and a candidate of −1, what does this lesson's update produce?","options":["−0.7","1.7","1.9"],"answer":1,"hint":"Apply complementary fractions to the old and candidate values.","explanation":"0.9 × 2 + 0.1 × (−1) = 1.7. The first answer reverses the convention. The last loses the negative sign."}
  - {"question":"If the old state is zero, which first-step gate has zero gradient in the reset-before variant?","options":["Reset","Update","Both always vanish"],"answer":0,"hint":"The reset fraction multiplies the old state.","explanation":"The candidate cannot depend on the reset fraction when the old state vanishes. The keep fraction still matters whenever the candidate differs from zero."}
---
## Keep one state instead of two

An [LSTM](/lessons/lstm/) can store a value without exposing it. Suppose the task only needs a running estimate, such as a noisy sensor's average. We might share the stored and visible states. A gated recurrent unit (GRU) learns how much of the current estimate to keep and how much old context to use when proposing a replacement.

Use $p=h_{t-1}$ for the previous hidden column of width $H$ and $x$ for the current input column of width $D$. Stack them to obtain $u=[p;x]$. Two sigmoid gates read this column.

$$
r=\sigma(W_r u+b_r),\qquad z=\sigma(W_z u+b_z).
$$

The **reset** gate $r$ controls the old information seen by the candidate. The **update** gate $z$ uses the convention that a large number keeps the old state. Some presentations give that role to $1-z$. Read the update before interpreting any plot.

$$
v=[r\odot p;x],\qquad n=\tanh(W_n v+b_n),\qquad
h=z\odot p+(1-z)\odot n.
$$

Each matrix has shape $(H,H+D)$, each bias and gate has shape $(H,1)$, and $v$ has the same shape as $u$. A small reset can propose a fresh candidate even when a large update gate keeps most of yesterday's state. A reset alone cannot guarantee that memory disappears.

## Run one step

Use $p=0$, $x=1$ and rows $W_r=(0.1,0.4)$, $W_z=(0.2,-0.3)$ and $W_n=(-0.2,0.5)$. Biases start at zero. Then $r=\sigma(0.4)=0.598688$, $z=\sigma(-0.3)=0.425557$ and $v=(0,1)^\top$. The candidate is $\tanh(0.5)=0.462117$. The visible output is $0+0.574443(0.462117)=0.265460$.

For comparison, hold $p=0.6$ and the same input. The reset now changes the candidate. Reducing $r$ toward zero removes the term $-0.2r(0.6)$ and raises the candidate. Forgetting more can produce a larger numerical state.

## Reverse the mixture

Take the final loss to be half the sum of squared differences from 0.2. For a one-step scalar example the incoming $\bar h=h-0.2=0.065460$. For a longer sequence it includes the derivative from the next step. Expand $h=n+z\odot(p-n)$ to expose the slope with respect to the keep gate.

$$
\bar z=\bar h\odot(p-n),\qquad
\bar n=\bar h\odot(1-z),\qquad
\bar p_{\mathrm{direct}}=\bar h\odot z.
$$

This gives $\bar z=-0.030250$ and $\bar n=0.037603$. The negative gate gradient means increasing retention would lower this loss locally. The old state is closer to zero than the candidate.

Reverse tanh with $d_n=\bar n\odot(1-n^2)$. Split $W_n^\top d_n$ into a top column $a$ of length $H$ and a bottom column $b$ of length $D$. These are the derivatives of $r\odot p$ and $x$ along the candidate route. Thus $\bar r=a\odot p$ and the old state gets another $a\odot r$.

Reverse the two sigmoids with $d_r=\bar r\odot r\odot(1-r)$ and $d_z=\bar z\odot z\odot(1-z)$. Split $W_r^\top d_r+W_z^\top d_z$ into top and bottom columns $s,t$. All paths now meet:

$$
\bar p=\bar h\odot z+a\odot r+s,\qquad \bar x=b+t.
$$

Accumulate $d_r u^\top,d_z u^\top,d_n v^\top$ into the three respective weights and $d_r,d_z,d_n$ into the biases. Using $u$ for the candidate weight would silently omit the reset. For the single step the bias derivatives are $(0,-0.007395,0.029573)$, giving $\bar p=0.022837$ and $\bar x=0.017005$. Try the code with `inputs[:1]` before running all three steps. With several observations, even the reset bias can receive a gradient.

## Compare reset conventions

Write $U$ for the recurrent columns of $W_n$. Here we calculate $U(r\odot p)$. A reset-after implementation can instead use $r\odot(Up+b_{\mathrm{rec}})$ plus a separate input term. Let $U$ exchange two coordinates, $r=(1,0)$ and $p=(2,3)$ with zero bias. Reset first and then exchange to get $(0,2)$. Exchange first and then reset to get $(3,0)$. Those extreme gates are limiting cases. The difference persists with ordinary sigmoid outputs.

[PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) uses the reset-after arrangement. [Keras GRU](https://www.tensorflow.org/api_docs/python/tf/keras/layers/GRU) exposes `reset_after`. Set it to false for the reset ordering here and check the packed gate order before transferring weights. Compare step two with a nonzero initial state to catch errors a first-step test could miss.

## Budget a comparison

With one bias per gate and no output projection, a plain recurrent layer has $H(D+H+1)$ parameters. The GRU has three times that number and the LSTM four times. With $H=4,D=3$ the counts are 32, 96 and 128. Two bias vectors per gate add another $H$ per gate. Matrix work scales with the same gate count, but measured speed also depends on parallel kernels.

To compare the cells, train on the same split, evaluate at equal width and again at approximately equal parameter count. Record both accuracy and runtime across several seeds. The tiny examples here fit one sequence and measure arithmetic, so their losses cannot establish which architecture generalizes best. For early work on gated encoder-decoder models see [Cho and colleagues](https://arxiv.org/abs/1406.1078).

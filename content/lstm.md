---
title: "LSTM cells and the path through memory"
module: 15
order: 1
summary: "Build separate controls for keeping, writing and exposing memory, then reverse every route through a cell."
objectives: ["Distinguish the cell state from its visible output.","Compute a gated memory update with scalar weights.","Accumulate hidden and cell gradients through several steps."]
prerequisites: ["bptt"]
quiz:
  - {"question":"The previous memory is 4. The forget gate is 0.75 and the input gate is 0.2 with candidate −0.5. What is the new memory?","options":["2.9","3.1","0.5"],"answer":0,"hint":"Keep a fraction of the previous memory, then add a signed write.","explanation":"The old part is 3 and the write is −0.1. A positive write loses the sign. Taking half ignores both gate values."}
  - {"question":"The visible output receives zero gradient, but the future cell sends 2 back. With forget gate 0.8, what passes to the old cell along the direct edge?","options":["0","2","1.6"],"answer":2,"hint":"The future cell path bypasses the visible output.","explanation":"The incoming cell rate is 2, multiplied by 0.8. Dropping this path gives zero, and returning 2 ignores forgetting."}
---
## A record that can survive a distraction

Imagine reading a receipt. The first line specifies euros. Forty product names later the total still needs that currency. A [vanilla recurrent network](/lessons/bptt/) repeatedly transforms the same state. Each transformation may attenuate an earlier signal even when the current product has nothing to say about currency.

A long short-term memory network (LSTM) keeps a **cell state** $c_t$ alongside a visible **hidden state** $h_t$. It can carry a currency coordinate forward with almost no change while updating other coordinates. A gate is a learned fraction between zero and one. It controls how much information passes. The gate is computed from the data every step.

## Design four calculations

Stack the previous hidden column of length $H$ on top of the input column of length $D$ to get $z=[h_{t-1};x_t]$ of shape $(H+D,1)$. For each label $j$ among $f,i,g,o$, compute $a_j=W_j z+b_j$. Each $W_j$ has shape $(H,H+D)$ and each bias has shape $(H,1)$. The matrix multiplication mixes coordinates. The four results have distinct jobs.

| Quantity | Calculation | Job |
|---|---|---|
| Forget gate | $f=\sigma(a_f)$ | Fraction of old memory retained |
| Input gate | $i=\sigma(a_i)$ | Strength of new write |
| Candidate | $g=\tanh(a_g)$ | Signed content to write |
| Output gate | $o=\sigma(a_o)$ | Fraction exposed to other layers |

The sigmoid $\sigma(a)=1/(1+e^{-a})$ maps a real number into the range from zero to one. A zero score gives a half-open gate. The candidate uses tanh so it can add or subtract. All four columns have $H$ entries. The next equations use $\odot$ for multiplication of matching coordinates.

$$
c_t=f\odot c_{t-1}+i\odot g,\qquad
h_t=o\odot\tanh(c_t).
$$

The addition permits independent decisions to keep and write. Closing the output can hide a stored value without erasing it. Squashing before exposure bounds the visible state even if the memory grows large. These equations describe a common variant with no direct cell inputs to gates. **Peephole** variants let gate computations inspect the cell itself.

## Run one coordinate

Set both initial states to zero and take $x_1=1$. In the accompanying NumPy file each gate row stores the coefficient of the old hidden value followed by the coefficient of the current input. Biases start at zero.

| Row | Weights | Score | Activation |
|---|---|---|---|
| $f$ | (0.1, 0.4) | 0.4 | 0.598688 |
| $i$ | (0.2, −0.3) | −0.3 | 0.425557 |
| $g$ | (−0.2, 0.5) | 0.5 | 0.462117 |
| $o$ | (0.3, 0.1) | 0.1 | 0.524979 |

The cell becomes $0.598688(0)+0.425557(0.462117)=0.196657$. The hidden signal is $0.524979\tanh(0.196657)=0.101930$. With a one-step target of 0.2 the half-squared error is $0.004809$. For this trace pass `xs=inputs[:1]` to `evaluate`. By default the script runs three observations and charges only the final state.

## Follow both backward routes

For the full sequence let $L=\tfrac12\sum_j(h_{T,j}-0.2)^2$. Initialize the final hidden gradient to the final error and the incoming cell gradient to zero. At any earlier step add a local hidden loss gradient, if present, to the one sent from the next hidden calculation. Call their sum $\bar h$. Write $r=\tanh(c_t)$.

The product rule gives $\bar o=\bar h\odot r$. The other route crosses the output gate and tanh before meeting the future cell contribution:

$$
\bar c_t=\bar c_{\mathrm{future}}+\bar h\odot o\odot(1-r^2).
$$

In the one-step example $\bar h=-0.098070$, $\bar o=-0.019041$ and $\bar c_t=-0.049544$. Reverse each product entering the memory. The two branches both receive the entire gradient of the addition.

$$
\bar f=\bar c_t\odot c_{t-1},\quad
\bar i=\bar c_t\odot g,\quad
\bar g=\bar c_t\odot i,\quad
\bar c_{t-1}=\bar c_t\odot f.
$$

The four values are $0,-0.022895,-0.021084,-0.029661$. Even a gate with a zero weight gradient here can pass a nonzero gradient to the previous cell. The previous cell was zero, which removes any first-step sensitivity to the forget fraction itself.

Sigmoid has derivative $e^{-a}/(1+e^{-a})^2=\sigma(a)(1-\sigma(a))$ by differentiating the reciprocal. Apply that slope to each gate and the tanh slope to the candidate:

$$
\bar a_j=\bar j\odot j\odot(1-j)\quad(j=f,i,o),\qquad
\bar a_g=\bar g\odot(1-g^2).
$$

Each affine route contributes $\bar a_j z^\top$ to its weight matrix and $\bar a_j$ to its bias. Add across time. Sum the four products $W_j^\top\bar a_j$ to form $\bar z$. Its first $H$ entries are the previous hidden gradient. The remaining $D$ entries are the input gradient. In packed order $f,i,g,o$, the one-step bias gradients are approximately $(0,-0.005597,-0.016581,-0.004748)$. Each weight row is that rate times $(0,1)$. The resulting input gradient is $-0.007086$.

## Check the path you intended

The NumPy arrays have an extra front axis for gates. `da @ joined.T` computes four outer products at once. `sum(axis=0)` merges the four routes into the shared column. To check the candidate's input weight, perturb `weights[2, 0, 1]` by plus and minus $10^{-5}$. Recompute both complete three-step losses, subtract and divide by $2\cdot10^{-5}$. Expect approximately $-0.010812$. A one-step check alone cannot test the return path through a future cell.

The direct memory path has a product of forget fractions. At 0.99 over 100 steps it retains about 0.366 of a signal. At 0.8 it retains roughly $2\cdot10^{-10}$. There are also paths through the hidden state and gates. Long-range learning is possible but still sensitive to saturation and training.

A stacked LSTM feeds the visible sequence into another layer. A bidirectional one maintains separate states in each direction and requires future inputs. When moving weights into [PyTorch's LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html), check the documented **input, forget, candidate, output** order, split input and recurrent columns, and account for its two bias vectors. Swapping input and forget rows can leave every shape correct while changing every prediction.

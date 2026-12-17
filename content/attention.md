---
title: "Scaled dot-product attention"
module: 18
order: 1
summary: "Give each token its own mixture of context, then follow a single output coordinate back through every projection."
objectives: ["Construct and normalize a three-token attention map.","Explain the square root, row axis and mask order.","Derive all input and projection gradients without storing a softmax Jacobian."]
prerequisites: ["backprop","softmax"]
quiz:
  - {"question":"With four queries, six keys and key width eight, what is the score shape?","options":["4 × 6","4 × 8","8 × 8"],"answer":0,"hint":"Count one score for every query and key pair.","explanation":"The width of eight is contracted away. Four by eight is the query shape. Eight by eight would compare feature dimensions."}
  - {"question":"A causal mask lets the first query see only itself. What is its derivative with respect to its one allowed score?","options":["1","0","The reciprocal of the key width"],"answer":1,"hint":"Can changing the score change a probability when only one option exists?","explanation":"The probability is identically one. Its derivative is zero. The value still receives a gradient of one for the probed coordinate. Scaling scores does not restore sensitivity."}
  - {"question":"Every value vector is identical. What happens to the loss gradient through the attention scores if the loss depends only on the mixture?","options":["All scores get equal positive gradients","It depends only on key length","Every score gradient is zero"],"answer":2,"hint":"A normalized weighted sum of a constant returns that constant.","explanation":"The incoming probability gradients are identical within each row, and subtracting their weighted mean cancels them. Keys can alter weights without changing this output."}
  - {"question":"Red occurs twice. Its two first-feature input derivatives are 0.569397 and 0.457207 for one scalar probe. Which slope should a centered difference on the shared embedding entry recover?","options":["0.457207","1.026604","0.513302"],"answer":1,"hint":"Nudging one table entry moves both occurrences by the same amount. Add the two changes to the probe.","explanation":"Both paths reach the same parameter, so the chain rule gives 0.569397 + 0.457207 = 1.026604. Assignment would keep only the last contribution. Averaging would introduce an extra factor of one half absent from this objective."}
  - {"question":"The probe is −0.4 and its derivative with respect to one weight is 0.3. What derivative should a training loop minimizing half the squared probe report?","options":["−0.12","0.3","0.12"],"answer":0,"hint":"First differentiate the outer function, one half times the square. Then follow the path to the weight.","explanation":"The derivative of half the square is the signed probe. Multiply −0.4 by 0.3 to get −0.12. Reporting 0.3 omits the loss derivative. Using absolute magnitude would move this negative prediction farther from zero during descent."}
---
## Replace a fixed summary with a lookup

Suppose a translator must choose a verb form. It needs the subject now, but the next word might require a different clue. Packing an entire sentence into one fixed summary forces all these decisions to use the same stored record. What if each decision could consult the original records again?

A **token** is a piece of input such as a word. Give each token a list of numbers, called an embedding. From a token's numbers we can make three different lists.

- A **query** describes what the reader is looking for.
- A **key** describes what a record can be found by.
- A **value** carries what the record will contribute if selected.

Imagine looking up a train. Departure city and time might help identify the right row. Platform number is the information you want to take away. Matching fields and returned fields can differ. A neural network learns those fields. Instead of committing to a single row, it can take a weighted mixture and adjust the matching rule through gradients.

## Score every pair

In this lesson each token occupies a **row**. The [recurrent network](/lessons/rnn/) used one column at a time. Stacking transposed tokens makes it convenient to process all positions together.

Let $X$ hold $n$ rows of width $d$. The weight matrices $W_Q,W_K$ each have shape $(d,k)$ and $W_V$ has shape $(d,v)$. Here $k$ counts matching features and $v$ counts returned features. Multiplying on the right gives

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.
$$

The score for query $i$ and key $j$ begins as $\sum_{r=1}^k Q_{ir}K_{jr}$. This is a dot product. Agreement in sign contributes positively. Large magnitudes matter too. The transpose in $QK^\top$ places the matching dimensions together, yielding $(n,k)(k,n)\to(n,n)$, one entry for every pair.

Why divide by $\sqrt{k}$? For a simple scale estimate suppose the products are independent, with mean zero and variance one. Their sum has variance $k$ and typical spread $\sqrt{k}$. Dividing by that spread makes the variance one. Without scaling, large differences can push softmax close to a hard winner where many gradients are tiny. Real learned features need not satisfy these assumptions. The scale is a design choice motivated by the estimate.

## From scores to a weighted read

Define $S=QK^\top/\sqrt{k}+M$. The optional mask $M$ is zero at allowed entries and negative infinity at forbidden entries. A **causal** mask hides future positions $j>i$ so a next-word predictor cannot read its answer. A padding mask excludes dummy tokens added to equalize sequence lengths.

Each query needs its own budget of one. For its row, take $m_i$ as the maximum allowed score, exponentiate shifted scores and divide by their row sum. This yields the alignment weights $P$.

$$
P_{ij}=\frac{\exp(S_{ij}-m_i)}{\sum_\ell\exp(S_{i\ell}-m_i)},\qquad
O_{ir}=\sum_j P_{ij}V_{jr}.
$$

The shift cancels between top and bottom and keeps the largest exponential at 1. A forbidden entry gets zero mass. Every evaluated row needs at least one valid key. For an entirely padded query, skip the row or explicitly define a zero output instead of dividing by zero.

The last weighted sum is $O=PV$ of shape $(n,v)$. Each value row contributes in proportion to the corresponding weight. Masking **after** softmax without renormalizing would spend part of the budget on missing values.

## Calculate a complete head

Use the illustrative sequence **red blue sky**. Assign the three rows below by hand. An identity matrix copies its input, so choosing it for all three projections makes $Q=K=V=X$. Width $k=v=2$. We first allow all positions.

$$
X=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},
\qquad QK^\top=\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}.
$$

Divide by $\sqrt2$. The first row becomes $(0.707107,0,0.707107)$. Shift by its maximum. Exponentials are $(1,0.493069,1)$ with sum $2.493069$. For the third row the shifted masses are $(0.493069,0.493069,1)$. Normalizing gives

$$
P\approx\begin{bmatrix}
0.401112&0.197776&0.401112\\
0.197776&0.401112&0.401112\\
0.248255&0.248255&0.503490
\end{bmatrix}.
$$

Red reads $0.401112(1,0)+0.197776(0,1)+0.401112(1,1)=(0.802224,0.598888)$. The blue row exchanges the two features. Sky reads $(0.751745,0.751745)$. These are consequences of handpicked coordinates. They say nothing about real word meaning.

Turn on the causal mask. The first row becomes $(1,0,0)$ and returns $(1,0)$. Blue can see red and blue. Its two allowed masses are $0.493069$ and $1$, giving weights about $0.330238$ and $0.669762$. The sky row stays unchanged.

## Send a gradient through the read

Return to the unmasked example. Choose the scalar probe $L=O_{11}$, the first feature of red, written `out[0, 0]` in Python. This isolates a single sensitivity. Its incoming gradient $G=\bar O$ is a $(3,2)$ matrix with a 1 at that position and zeros elsewhere. A general training loss supplies its own $G$.

For $O_{ir}=\sum_j P_{ij}V_{jr}$, a change to value entry $V_{jr}$ affects every output row $i$ at rate $P_{ij}$. A change to one weight $P_{ij}$ affects every returned feature $r$ at rate $V_{jr}$. Sum across those affected entries.

$$
\bar V=P^\top G,\qquad \bar P=GV^\top.
$$

The shape of $\bar V$ is $(n,v)$. Its first column is $(0.401112,0.197776,0.401112)^\top$ and its second is zero. The shape of $\bar P$ is $(n,n)$. Its first row is $(1,0,1)$ and the rest vanish. The value path rewards the blue row even though the blue value's first coordinate is currently zero.

## Differentiate the competition

Take probabilities $p$ from one row of scores $s$. Every probability shares the denominator $Z=\sum_j e^{s_j}$. Applying the quotient rule to $p_i=e^{s_i}/Z$ gives

$$
\frac{\partial p_i}{\partial s_j}
=\frac{\mathbf{1}_{i=j} e^{s_i}Z-e^{s_i}e^{s_j}}{Z^2}
=p_i(\mathbf{1}_{i=j}-p_j).
$$

The Jacobian is $J=\operatorname{diag}(p)-pp^\top$ with $p$ temporarily viewed as a column. The diagonal term raises the selected probability. The outer product accounts for all probabilities being diluted by the larger denominator.

We only need its product with the incoming rates $g_i=\bar p_i$. Collect terms that multiply the same $p_j$:

$$
\bar s_j=\sum_i g_i p_i(\mathbf{1}_{i=j}-p_j)
=p_j\left(g_j-\sum_i p_i g_i\right).
$$

That weighted mean takes one pass over the row. A second pass multiplies the centered rates by the probabilities. This vector-Jacobian product needs no explicit square matrix per row. For the red row the mean is $0.802224$, so $\bar S_{1,:}=(0.079330,-0.158661,0.079330)$ to rounding. Its entries sum to zero because shifting all allowed scores together leaves the distribution unchanged. Masked scores receive zero gradient.

## Return through matches and projections

A query appears on the left of each dot product. Accumulate the key vectors weighted by their score gradients. A key appears in many query rows, so collect a column of score gradients for its update. Both routes cross the scale.

$$
\bar Q=\bar S K/\sqrt k,\qquad
\bar K=\bar S^\top Q/\sqrt k.
$$

Each result has shape $(n,k)$. Only the first query row is active, giving $(0.112190,-0.056095)$. The key gradients have first column $(0.056095,-0.112190,0.056095)^\top$ and second column zero.

For each projection $A=XW_A$, write one output as $A_{ir}=\sum_a X_{ia}(W_A)_{ar}$. The same weight multiplies feature $a$ at every position $i$. Its local derivative is $X_{ia}$. In contrast, one input entry feeds every output feature $r$ at its own position, each with local derivative $(W_A)_{ar}$. Collect those paths separately.

$$
\begin{aligned}
(\bar W_A)_{ar}&=\sum_i X_{ia}\bar A_{ir}
                  =(X^\top\bar A)_{ar},\\
(\bar X^{(A)})_{ia}&=\sum_r\bar A_{ir}(W_A)_{ar}
                  =(\bar A W_A^\top)_{ia}.
\end{aligned}
$$

For keys this gives $(d,n)(n,k)\to(d,k)$ for the weights and $(n,k)(k,d)\to(n,d)$ for the inputs. The width of values can be different, but their input gradient still has shape $(n,d)$. All three routes meet at the same input, so their contributions add.

$$
\bar X=\bar QW_Q^\top+\bar KW_K^\top+\bar VW_V^\top.
$$

| Gradient | First row | Second row | Third row |
|---|---|---|---|
| $\bar W_Q$ | (0.112190, −0.056095) | (0, 0) | — |
| $\bar W_K$ | (0.112190, 0) | (−0.056095, 0) | — |
| $\bar W_V$ | (0.802224, 0) | (0.598888, 0) | — |
| $\bar X$ | (0.569397, −0.056095) | (0.085586, 0) | (0.457207, 0) |

Take the first feature of red. Because the projections are identities, the three paths contribute $0.112190+0.056095+0.401112=0.569397$. The last term is the attention weight. Looking at the heatmap alone misses the two matching paths.

## Two ways a gradient can be shared

In the [attention lab](/labs/14/), enter **red blue red**. Keep the first query selected, open **Trace the gradient**, and inspect the last key. The new last vector $(1,0)$ still scores $1/\sqrt 2$ against the first query and still returns first feature $1$. The probe and its attention weights therefore stay the same. At the last position the query path contributes zero, the key path contributes $0.056095$ and the value path contributes $0.401112$ to the first feature.

Now suppose both occurrences came from a single [embedding table](/lessons/embeddings/) $E$. Changing one entry $e=E_{\text{red},1}$ by $h$ changes both $X_{11}$ and $X_{31}$ by $h$. Each lookup has local derivative one. The gradient first sums the three routes at each position, then sums the positions sharing the word.

$$
\frac{\partial L}{\partial e}
=\bar X_{11}+\bar X_{31}
\approx 0.569397+0.457207=1.026604.
$$

**Check it independently.** Keep all projections fixed. Run the forward pass twice, nudging both red rows together by $+h$ and then $-h$. For $h=10^{-5}$, the centered slope $(L(e+h)-L(e-h))/(2h)$ agrees to six decimals. Perturbing only the last row checks a different derivative, $0.457207$. The lab shows both the addends and the slope before you edit the projections.

**Predict before masking.** If you hide both later keys from query one, which gradient survives? The first value passes straight through. Its first feature has derivative one. The last red position gets zero, yet the shared red entry still gets one from the first position. You may see $\bar P_{13}=1$ alongside $\bar S_{13}=0$. Treating the weight as an independent input to the read would change the probe at rate one. The mask fixes that weight to zero, cutting the path from the score.

## From a sensitivity to a training step

Reset the lab to **red blue sky**. Choose **Training loss** under **Differentiate**. Call the selected coordinate $z=L=0.802224$ and give it a target of zero. Training uses the scalar $J=z^2/2$. The [chain rule](/lessons/backprop/) supplies a new upstream derivative $dJ/dz=z$. Every entry in the previous gradient table is multiplied by this same signed factor. A negative probe reverses the direction of all its gradients.

For the first entry $w$ of $W_V$, the probe derivative was $0.802224$. At learning rate $\eta=0.01$ the update is

$$
\frac{\partial J}{\partial w}\approx0.802224^2=0.643564,
\qquad w_{\mathrm{new}}\approx1-0.01(0.643564)=0.993564.
$$

Compute **all** projection gradients at the old weights. Update the three matrices together, leave the inputs fixed and run the forward pass again. The loss changes from $0.321782$ to $0.315164$ after one step. Try raising the rate to 3. A gradient predicts a local slope, so a long step can overshoot even when the derivative is correct. This tiny fit checks the learning mechanics. It gives no evidence of language understanding.

## Experiments and design choices

Run the pure Python example to see the row loops and then find their NumPy equivalents. NumPy's evaluate function returns the raw probe gradients. Its training loop multiplies them by the probe. PyTorch and TensorFlow differentiate the squared objective directly during training, so compare their initial training gradients to the lab with **Training loss** selected.

**Find the bug.** Replace the row sum in NumPy with a sum over axis 0. Even if the shape still works, each column now has a shared budget across unrelated readers. Check the row sums, then replace all values by the same constant. Every correct read must return that constant.

**Self-attention** uses one sequence for all three projections. **Cross-attention** takes queries from a different sequence than keys and values. With $m$ queries and $n$ records, its map is $(m,n)$. Multiplicative scoring can also insert a learned matrix between query and key. Additive attention instead combines projected features by addition, applies a nonlinear function, then reads one score per pair. See [Bahdanau, Cho and Bengio on learned alignment](https://arxiv.org/abs/1409.0473).

Explicit self-attention stores $n^2$ weights and performs on the order of $n^2(k+v)$ multiplications for matching and reading. A weight by itself is an incomplete account of influence because the value and other routes matter. In [Attention Is All You Need](https://arxiv.org/abs/1706.03762), inspect how multiple sets of projections let the same input support several different reads.

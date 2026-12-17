---
title: "Inside a tiny Transformer"
module: 19
order: 1
summary: "Follow three tokens through a causal block, from learned positions to a distribution over the next word."
objectives: ["Distinguish an encoder, a decoder and a decoder-only language model.","Trace a normalized residual block numerically.","Audit head dimensions and compare training with generation."]
prerequisites: ["attention"]
quiz:
  - {"question":"A model splits 48 features evenly across six heads. With ten tokens, what is the shape of the concatenated context?","options":["10 × 8","10 × 48","60 × 48"],"answer":1,"hint":"Concatenate along the feature axis.","explanation":"Each head returns ten rows of eight features. Joining six sets of features restores width 48. The number of positions stays ten."}
  - {"question":"Which change must leave the first two logits rows unchanged in this example?","options":["Change only the last input ID","Change the first row of the shared embedding table","Remove the causal mask"],"answer":0,"hint":"Consider the difference between changing an ID and changing the underlying parameters.","explanation":"Later tokens are hidden from earlier queries. Changing the table can affect every output class score, and removing the mask permits future information."}
  - {"question":"Why do repeated copies of 'we' have different input rows?","options":["They have separate vocabulary entries","The second copy has already sampled a new word","They share a token vector but receive different position vectors"],"answer":2,"hint":"Look up the table entry before adding any other feature.","explanation":"Both copies start with the same token ID. Adding a position vector differentiates them before any prediction occurs."}
---
## Process a whole prefix together

To predict the word after “we see”, what information can a model combine? A recurrent network must build the second state after the first. A Transformer can ask each position to read its allowed context directly using [attention](/lessons/attention/). When the whole training sentence is available, those reads can run in parallel.

A block alternates two jobs. Attention exchanges information between positions. A small feedforward network then recomputes features separately at each position. Both add their answers back into a running representation. Stacking blocks lets later reads use the results of earlier computations.

## Decide which positions may communicate

An **encoder** can read all observed tokens in both directions. It is useful for classifying a message or filling a blank when the answer has been removed. A **decoder** for next-word prediction must hide future words. It can read the current word because the desired answer is shifted one place ahead.

In an encoder-decoder translator, a decoder first reads its own generated prefix with a causal mask. Another attention stage takes queries from that decoder and keys and values from the encoder. This cross-attention can read the complete source because it is available during translation. A **decoder-only** model omits the separate source encoder. Its prompt and continuation occupy one sequence.

We will build a small decoder-only example. The original [Transformer paper](https://arxiv.org/abs/1706.03762) describes an encoder-decoder with several heads, residual additions and normalization after each sublayer. The example below uses one head and normalization before each sublayer to keep each operation visible.

## Encode tokens and positions

Take the artificial message **we see we see**. The vocabulary is we, see and now, with IDs 0, 1 and 2. The three inputs are $(0,1,0)$ and the shifted targets are $(1,0,1)$. The table $E$ has one row per word and three features per row. Initialize it as the identity. To form input $X_t$, take row $E_{\mathrm{id}_t}$ and add row $R_t$ from a position table.

| Position | Token vector | Position vector | Input $X_t$ |
|---|---|---|---|
| 1 | (1, 0, 0) | (0, 0, 0) | (1, 0, 0) |
| 2 | (0, 1, 0) | (0.1, 0, 0) | (0.1, 1, 0) |
| 3 | (1, 0, 0) | (0, 0.2, 0) | (1, 0.2, 0) |

Without positional information, an unmasked attention read cannot tell whether two other records exchanged places. It would simply exchange their weights too. A causal mask supplies order constraints. A position vector also allows a record to carry its own location. Learned tables have a fixed number of entries. Alternatives use sine and cosine at different frequencies, or rotate pairs of query and key coordinates by position-dependent angles so their dot product reflects an angle difference.

## Normalize within each row

A large-magnitude token could dominate a match just because of its scale. Layer normalization measures a row against its own mean and spread. For $d$ features $x_j$, use

$$
\mu=\frac1d\sum_j x_j,\qquad
r=\sqrt{\frac1d\sum_j(x_j-\mu)^2+10^{-5}},\qquad
N_j=\gamma_j\frac{x_j-\mu}{r}+\beta_j.
$$

Subtract the mean to center. Square deviations to prevent cancellation, average, then take the square root to return to feature units. A small constant in the root keeps the denominator positive for a flat row. Gain $\gamma$ and bias $\beta$ let training choose the scale and offset. They begin at one and zero respectively.

For row one the mean is $1/3$, the variance is $2/9$, and $r$ is about 0.471415. The normalized row is $(1.414182,-0.707091,-0.707091)$. No later token enters this calculation.

## Read the causal context

Let $N$ contain the normalized rows. All three projections and the attention output projection start as identity matrices. Thus $Q=K=V=N$. Form the score matrix $QK^\top/\sqrt3$, hide positions above the diagonal, then apply row-wise softmax.

$$
P\approx\begin{bmatrix}
1&0&0\\
0.078841&0.921159&0\\
0.464659&0.055955&0.479386
\end{bmatrix}.
$$

The first query reads its own value exactly. The third reads both occurrences of “we” strongly. For instance the first coordinate of its context is $0.464659(1.414182)+0.055955(-0.592985)+0.479386(1.388693)\approx1.289652$.

A **residual connection** adds the previous representation to a branch's proposed change. Let $C=PV$ and $Y=X+CW_O$. Each row keeps three coordinates throughout. With the identity $W_O$ the first and third rows of $Y$ become $(2.414182,-0.707091,-0.707091)$ and $(2.289652,-0.271660,-0.817993)$.

What changes with multiple heads? Each head gets its own projections and attention map. For four positions, two heads and model width six, one head might project $(4,6)$ into three $(4,3)$ matrices, compute a $(4,4)$ map and return $(4,3)$. Concatenate the two contexts horizontally to get $(4,6)$. A learned $(6,6)$ output projection can mix features from both reads. Different parameters permit different behavior without guaranteeing specialization.

## Recompute features and predict

Normalize $Y$ again using a second gain and bias. Call the result $M$. Apply the same two matrices at each position, with a nonlinear transformation between them.

$$
H=\tanh(MA),\qquad Z=Y+HB.
$$

Here $A=0.5I$ and $B=0.25I$. Many practical blocks expand to a wider hidden layer before projecting back down. Without a nonlinearity two linear maps would reduce to a single matrix product. For row one, $M_1\approx(1.414210,-0.707105,-0.707105)$ and $H_1\approx(0.608858,-0.339522,-0.339522)$. Adding a quarter of that row to $Y_1$ gives $(2.566396,-0.791971,-0.791971)$.

Turn these features into vocabulary scores with $ZE^\top$. Reusing the input table is called **weight tying**. The first prediction compares the row with each vocabulary vector. Here the table starts as identity so the scores equal the features. A softmax across words gives probabilities.

| Input prefix | P(we) | P(see) | P(now) | Target | Negative log probability |
|---|---|---|---|---|---|
| we | 0.934943 | 0.032529 | 0.032529 | see | 3.425638 |
| we see | 0.055858 | 0.910636 | 0.033506 | we | 2.884949 |
| we see we | 0.911496 | 0.056960 | 0.031544 | see | 2.865404 |

The mean loss is 3.058664. This initialization tends to repeat the current word. It is deliberately poor for an alternating sequence.

## Keep the dimensions honest

The equal sizes in our example can conceal transposition mistakes. Use distinct symbols for sequence length $T$, model width $d$, inner width $f$, vocabulary size $V_c$ and per-head width $k$.

| Stage | Shape |
|---|---|
| Token and position lookup, sum and first normalization | $(T,d)$ each |
| Queries, keys and values in one equal-width head | $(T,k)$ each |
| Scores, mask and probabilities per head | $(T,T)$ each |
| Context of one head | $(T,k)$ |
| Joined heads, output projection and first residual | $(T,d)$ each when head count times $k$ equals $d$ |
| Second normalization, expanded features, projected features | $(T,d),(T,f),(T,d)$ |
| Final residual | $(T,d)$ |
| Word scores and word probabilities | $(T,V_c)$ each |
| Token losses, then mean | $(T,)$ then scalar |

During generation the next token is unknown. Choose it from the final distribution and append it before computing the following prediction. With causal attention, earlier keys and values at each layer stay unchanged as new tokens arrive at fixed old positions. A key-value cache stores them to avoid recomputation. It grows with sequence length. Each new query still compares against the available keys. A dense full training pass forms $T^2$ scores per head.

**Check causality.** Change only the third input and rerun the pure Python script. The first two output rows must stay identical. Next [differentiate the complete block](/lessons/transformer-gradients/) and inspect the exact weights that would change.

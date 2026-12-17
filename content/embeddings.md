---
title: "Embedding lookup and repeated words"
module: 12
order: 1
summary: "Learn what a lookup table means and trace the gradient into each selected row."
objectives: ["Show that an embedding lookup equals a one-hot matrix product","Accumulate repeated-token gradients","Interpret cosine neighbors cautiously"]
prerequisites: ["tokens","geometry","backprop"]
quiz: [{"question":"IDs 2, 0, 2 receive gradients [1, 3], [2, 1], [−1, 4]. Which gradient reaches row 2?","options":["[−1, 4]","[0, 7]","[2, 8]"],"answer":1,"hint":"Collect positions whose token ID equals 2.","explanation":"The first and last contributions add to [0, 7]. Assignment loses the first contribution, while adding all positions wrongly includes ID 0."},{"question":"A vocabulary has 50 words, width 6, batch size 4 and 9 positions each. What shape does an ordinary batch-first lookup return?","options":["(4, 9, 6)","(4, 50, 6)","(50, 6)"],"answer":0,"hint":"Each individual ID expands to a six-entry row.","explanation":"The table itself is (50, 6). A lookup preserves the two index axes and appends the width. Vocabulary size does not become sequence length."}]
---

## How similar are two shelf labels?

Our vocabulary contains “tea”, “coffee” and “train”. Encoding each ID by a **one-hot vector** puts a single one at its position and zeros elsewhere. Tea becomes $[1,0,0]$ and coffee $[0,1,0]$. Every pair of different words has dot product zero and Euclidean distance $\sqrt2$. A model cannot tell from this encoding alone that tea often appears where coffee does.

The **distributional hypothesis** suggests that words used in similar surroundings tend to share aspects of meaning. Imagine the notes “serve tea warm”, “serve coffee warm” and “board train early”. A useful representation might put the first two drinks close because they help predict similar neighbors. The evidence is limited. Opposites like hot and cold can also occur in similar surroundings.

## A row per word

An **embedding** assigns each vocabulary item a learned dense vector. Take the following illustrative table $E$ with vocabulary size $V=3$ and width $d=2$. We store one word per row and index rows from zero to match the code.

$$
E=\begin{bmatrix}1&0\\0.8&0.6\\0&1\end{bmatrix}
$$

Look up coffee by taking row 1. In matrix language a one-hot row selects exactly the same values.

$$
[0,1,0]E=0[1,0]+1[0.8,0.6]+0[0,1]=[0.8,0.6]
$$

For IDs $[1,0,1]$, stack three one-hot rows into a selection matrix $S$ of shape $(3,V)$. The output $H=SE$ has shape $(3,d)$ and rows coffee, tea, coffee. An actual lookup reads the rows directly. It avoids constructing $3V$ indicators just to select six numbers. With batch-first ID arrays of shape $(B,T)$ the result is $(B,T,d)$.

## Reverse the lookup

Let $L$ be a scalar loss computed from the selected vectors. Suppose its derivative with respect to each selected row is already known. Call this table $G=\partial L/\partial H$.

$$
G=\begin{bmatrix}2&-1\\1&3\\-0.5&4\end{bmatrix}
$$

Each selected coordinate is a copy. Its local derivative with respect to its source is one, and with respect to every other coordinate it is zero. If the source appears twice, changing it affects two paths, so add both incoming derivatives. For row $j$ and coordinate $k$,

$$
\frac{\partial L}{\partial E_{jk}}=\sum_t S_{tj}G_{tk},
\qquad
\frac{\partial L}{\partial E}=S^\top G
=\begin{bmatrix}1&3\\1.5&3\\0&0\end{bmatrix}.
$$

At learning rate 0.1 the coffee row becomes $[0.8,0.6]-0.1[1.5,3]=[0.65,0.3]$. Train receives no gradient through this lookup. A separate use of the same table, such as output scoring, could still update that row. The integer indices themselves are discrete choices. Ordinary derivatives here are with respect to table entries.

In NumPy, `dE[ids] += G` with repeated indices can lose updates because indexed values are buffered. The script uses `np.add.at` to accumulate every occurrence. An easy check is to compare with the explicit selection matrix on three words.

## Interpret a neighborhood

All three illustrated vectors have unit length. Coffee's cosine similarity to tea is 0.8 and to train is 0.6. Its nearest other word by cosine is tea. For unit vectors $a,b$, expanding $(a-b)^\top(a-b)$ gives $2-2a^\top b$, so Euclidean distance produces the same ordering. Without normalization the rankings can diverge.

Real tables often start with small random entries and change under a prediction objective. Coordinates may rotate together without changing dot products. Treat one coordinate's apparent meaning cautiously. Evaluate neighbors on tasks such as retrieval, inspect ambiguous words and check whether groups are associated with stereotypes from the corpus. Analogy arithmetic can suggest structure but a few selected successes tell us little about reliability.

## What a picture can hide

Projecting a high-dimensional table onto two directions loses information. Principal component analysis (PCA) chooses perpendicular directions retaining the most variation after centering. [t-SNE](https://jmlr.org/papers/v9/vandermaaten08a.html) instead aims to preserve local neighborhoods in a low-dimensional display. Large gaps between groups in the picture need not reflect the original distances. Search in the full vectors before drawing conclusions.

A **static embedding** gives “bank” the same row beside “river” and “loan”. A **contextual** representation lets the surrounding tokens change the vector used downstream. First we need a way to learn useful static rows. In the next lesson nearby words provide the training targets.

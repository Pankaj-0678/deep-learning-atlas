---
title: "A tensor autograd engine with broadcasting"
module: 8
order: 3
summary: "Replace scalar edges with functions that send array gradients back to the right shape."
objectives: ["Derive reverse rules for broadcasting, products and reductions","Implement a NumPy graph engine and compare it with explicit derivatives"]
prerequisites: ["autograd"]
quiz: [{"question":"An input shaped (2, 1) is broadcast across three columns. What happens to an upstream table shaped (2, 3)?","options":["Take the first column","Sum over columns and keep a singleton axis","Average over rows"],"answer":1,"hint":"Each original entry was copied into all three columns.","explanation":"Adding copies sends all three contributions back to their source. Selecting one discards paths. An average would add a factor absent from broadcasting."},{"question":"A and B have shapes (2, 4) and (4, 3). For Z = AB, which expression sends upstream G back to B?","options":["G times B transposed","G transposed times A","A transposed times G"],"answer":2,"hint":"The result must have shape (4, 3).","explanation":"A transposed times G has shape (4, 2) times (2, 3). The first option computes the gradient for A and the second returns the transpose of the desired result."},{"question":"Why does this engine reject a multi-element root for backward()?","options":["It would need a supplied seed or a scalar reduction","A tensor has no derivative","A matrix multiplication cannot have a gradient"],"answer":0,"hint":"Which scalar quantity should every parameter improve?","explanation":"A multi-output function has a Jacobian. To propagate a single sensitivity per parameter, choose a scalar objective or provide an upstream vector. This small engine accepts only scalar roots."}]
---

## One operation, many sensitivities

A scalar graph for a thousand-by-thousand matrix would create a huge number of Python objects. We can store a whole array in each node. The difficulty is that an output coordinate may depend on many input coordinates, and each coordinate may participate in many outputs.

For an array operation $Y=f(X)$, imagine flattening its input and output to form a Jacobian $J$. If a scalar loss sends an array $G=\partial L/\partial Y$, the needed quantity is $J^\top G$ in flattened notation, reshaped like $X$. Each edge can store a **function** that maps $G$ to this result directly. This reverse function is often called a pullback. It saves constructing a table with one entry per input-output pair.

## Start with a tiny affine model

Use two examples stored as columns in $X$, a row of weights $W$ and a single bias $b$ broadcast to both columns. For this experiment both targets are zero. Choose a sum of squares so the final node is scalar.

$$
X=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad
W=\begin{bmatrix}2&-1\end{bmatrix},\quad b=[1]
$$

$$
Z=WX+b=[2-3+1,\ 4-4+1]=[0,1],\quad
L=\mathrm{sum}(Z\odot Z)=1
$$

The two-column table $Z$ has shape $(1,2)$. In code we store $b$ as $(1,1)$. We want one accumulated gradient of the same shape for every input, including this shared bias.

## Undo the sum and the square

The root derivative is one. Each element of a sum has a local rate of one, so replicate the scalar seed across the original array. The upstream gradient arriving at $Z\odot Z$ is $[1,1]$.

For $C=A\odot B$, an upstream $G$ sends $G\odot B$ to $A$ and $G\odot A$ to $B$ before any broadcast correction. In a square the same parent receives both. Adding $[0,1]+[0,1]$ gives $D=\partial L/\partial Z=[0,2]$.

## Reverse a broadcast by summing

When NumPy computes $WX+b$, it behaves as if $b$ were copied into each example. Each copy sends its incoming derivative back to the same source. For this example $db=0+2=2$. Taking the mean here would be wrong because the forward loss used a sum.

The script's `unbroadcast` handles two kinds of repetition.

1. Sum away extra leading axes. For example, an input shaped $(3,)$ used in a result shaped $(4,3)$ needs one sum over the four rows.
2. For an original axis of size one, sum over that axis while keeping the dimension. An input shaped $(2,1)$ expanded to $(2,5)$ needs five contributions per row, producing $(2,1)$ again.

The resulting shape must equal the parent's shape. This rule handles a scalar, an ordinary matching operand and a repeated bias.

## Reverse a matrix product

For $Z=WX+b$ use $Z_{ij}=\sum_k W_{ik}X_{kj}+b_i$. Each $W_{ik}$ participates once per example $j$, with local rate $X_{kj}$. Each $X_{kj}$ participates once per output $i$, with rate $W_{ik}$.

$$
dW_{ik}=\sum_j D_{ij}X_{kj},\qquad dX_{kj}=\sum_i W_{ik}D_{ij}
$$

In matrix notation these become

$$
dW=DX^\top=[0,2]\begin{bmatrix}1&3\\2&4\end{bmatrix}=[4,8]
$$

$$
dX=W^\top D=\begin{bmatrix}2\\-1\end{bmatrix}[0,2]
=\begin{bmatrix}0&4\\0&-2\end{bmatrix}
$$

The first example gets zero gradient because it already predicts its target exactly. The second example supplies both weight gradients. The multiplication rules require two-dimensional operands here. Batched matrix products require extra handling of batch axes.

## Read the engine

The Python expression `lambda g: g @ other.data.T` creates a small unnamed function. It remembers the other operand and waits until the reverse pass supplies `g`. Unlike a stored scalar rate, it can mix coordinates by matrix multiplication. For an activation such as tanh, a function instead multiplies each incoming entry by $1-h^2$ using the saved output $h$.

The traversal follows the same order as the scalar engine. Every node has an array of zeros matching its data. The scalar loss gets a unit seed. Each reverse function returns a contribution that we add to its parent. A shape check catches an incorrectly reduced bias before it can broadcast silently during accumulation.

## From a graph to training

Decrease the weights and bias by 0.01 times their gradients. The new values are $[1.96,-1.08]$ and 0.98. Rebuild the graph with those numbers. The predictions become $[-0.30,0.58]$ and loss becomes $0.09+0.3364=0.4264$. The formerly perfect example now has an error because both examples share parameters.

Do not edit the forward arrays while the graph still needs them for its reverse functions. This teaching engine supports array addition, element-wise products, two-dimensional matrix products, tanh and total sums. It has no higher derivatives, automatic mutation checks or GPU execution. Check a new operation using a weighted scalar sum of its outputs and compare every input derivative against central differences.

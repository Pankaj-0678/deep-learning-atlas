---
title: "Why a network needs hidden layers"
module: 7
order: 1
summary: "Build a two-layer network for an alarm that sounds when two switches disagree."
objectives: ["Prove why one straight boundary cannot solve XOR","Construct hidden features and track a forward pass through a dense layer"]
prerequisites: ["softmax"]
quiz: [{"question":"What does the example network return at (1, 1)?","options":["2","1","0"],"answer":2,"hint":"Both differences are zero.","explanation":"The hidden units respond to opposite differences. Both are zero, so their sum is zero. The network adds transformed features, not raw inputs."},{"question":"A dense layer maps 3 inputs to 5 outputs with biases. How many trainable numbers?","options":["15","20","8"],"answer":1,"hint":"Each output receives a row of weights and a bias.","explanation":"Five outputs each use three weights and one bias. Fifteen counts only the weights, while adding input and output counts omits the pairings."}]
---

## When one decision boundary fails

An alarm compares two switches. It should sound if exactly one is on. This rule is called **exclusive OR**, or XOR. We could program it directly. Instead we will use it as the smallest puzzle that exposes a limitation of weighted sums.

| First switch | Second switch | Desired alarm |
| --- | --- | --- |
| 0 | 0 | 0 |
| 1 | 0 | 1 |
| 0 | 1 | 1 |
| 1 | 1 | 0 |

A **perceptron** computes $z=w_1x_1+w_2x_2+b$ and applies a step function, returning 1 for $z>0$ and 0 otherwise. This artificial neuron loosely resembles a cell combining inputs and firing. A real cell's chemical and temporal behavior is far more complex.

At $(0,0)$ we need $b\le0$. At $(1,0)$ we need $w_1>-b$ and at $(0,1)$ we need $w_2>-b$. Adding these last inequalities gives $w_1+w_2+b>-b\ge0$. That forces the alarm on at $(1,1)$, a contradiction. The labels are not **linearly separable**. A sigmoid at threshold 0.5 also draws a straight boundary.

## Invent two useful features

One switch can exceed the other in exactly two ways. Measure the positive part of each difference. The **rectified linear unit**, or ReLU, keeps positive values and sets negative ones to zero. A function applied to the score of a neuron is called an **activation function**.

$$
h_1=\max(0,x_1-x_2),\quad h_2=\max(0,x_2-x_1),
\quad \hat y=h_1+h_2
$$

The intermediate values $h_1,h_2$ form a **hidden layer**. They are hidden because nobody supplied their desired values. We designed them by hand here. Training a network can discover useful features based only on the final target.

| Input | Scores before ReLU | Hidden values | Sum |
| --- | --- | --- | --- |
| $(0,0)$ | $(0,0)$ | $(0,0)$ | 0 |
| $(1,0)$ | $(1,-1)$ | $(1,0)$ | 1 |
| $(0,1)$ | $(-1,1)$ | $(0,1)$ | 1 |
| $(1,1)$ | $(0,0)$ | $(0,0)$ | 0 |

Computing successive values from input to prediction is **forward propagation**. In this particular network the output is the absolute difference. It works for binary inputs but can exceed one for arbitrary inputs. Choose a sigmoid or softmax output when a probability is required.

## Write the same network as layers

Let inputs be columns. The first weight matrix has one row per hidden unit. The second is one row that adds both hidden values. Both biases are zero here.

$$
W_1=\begin{bmatrix}1&-1\\-1&1\end{bmatrix},\qquad
W_2=\begin{bmatrix}1&1\end{bmatrix},
\qquad \hat y=W_2\,\mathrm{ReLU}(W_1x)
$$

These are **dense layers**, where every output has a weight for every input. For $B$ examples, $X$ has shape $(2,B)$, the hidden table shape $(2,B)$ and the final row shape $(1,B)$. An $m$-output dense layer with $n$ inputs needs $mn$ weights and usually $m$ biases. It computes $Bmn$ weight multiplications for a batch. The same weights serve every example.

A stack of dense layers with nonlinear activations is often called a **multilayer perceptron**. Why insert ReLU? If we skipped it, the two layers could be combined.

$$
W_2(W_1x+b_1)+b_2=(W_2W_1)x+(W_2b_1+b_2)
$$

That is one affine rule. For our particular weights the two differences cancel and every output becomes zero. ReLU prevents the negative evidence from cancelling the positive evidence.

## Can we learn the hidden rules?

The step function is flat away from its jump, so a derivative gives no hint of how to move the threshold. ReLU passes a slope of one for positive inputs and zero for negative inputs. At exactly zero it has a corner. The example visits that corner, making it poor for a smooth numerical gradient check. In the next lessons we study alternatives and trace a differentiable path from the loss back to the hidden weights.

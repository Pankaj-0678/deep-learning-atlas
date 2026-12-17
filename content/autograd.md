---
title: "Build automatic differentiation from scalar operations"
module: 8
order: 2
summary: "Record a tiny program as it runs and collect every derivative, including paths through a reused intermediate."
objectives: ["Compare forward and reverse differentiation","Build an ordered graph with local rates","Validate shared-edge accumulation numerically"]
prerequisites: ["backprop","python-objects"]
quiz: [{"question":"At x = 2, let a = x × x and L = a + a. What derivative reaches x?","options":["4","8","16"],"answer":1,"hint":"Both the addition and the multiplication reuse an operand.","explanation":"Two edges give a derivative of 2 at a. Each multiplication edge then contributes 2 × 2 to x. Four loses an edge and sixteen counts one twice."},{"question":"A graph uses a shared intermediate twice. What should be deduplicated?","options":["Its visits in the node ordering","The two local contributions from its consumers","All parents with equal numeric values"],"answer":0,"hint":"One node must receive every contribution before it propagates its total.","explanation":"Process the shared node once after both consumers. Keep both edges. Distinct objects can hold equal numbers but represent unrelated inputs."},{"question":"A program produces one scalar loss from 1,000 weights. Which method obtains every partial derivative in one reverse traversal?","options":["A separate central difference for each weight","One forward-mode direction","Reverse-mode differentiation"],"answer":2,"hint":"Start the return pass with a sensitivity of one at the loss.","explanation":"The reverse traversal reuses local sensitivities. One forward direction gives only one directional derivative and central differences require repeated evaluations."}]
---

## What should a program remember?

Manual backpropagation works well on paper. Now imagine changing the forward model from one use of a hidden value to three. It is easy to forget a new path in the backward code. **Automatic differentiation** records which operations actually ran and composes their local derivatives. We still have to supply a correct derivative for each primitive operation.

Consider this scalar program with one adjustable input $x$.

$$
a=x\cdot x,\qquad b=a+x,\qquad L=a\cdot b
$$

At $x=2$ the intermediate values are $a=4$, $b=6$ and $L=24$. Draw arrows from each operand to the result that reads it. The multiplication making $a$ has two arrows from the same $x$. The value $a$ itself feeds both $b$ and $L$. These two kinds of sharing are useful tests for an engine.

## Move a perturbation forward

Give the input a tiny change. Represent its rate of change along our chosen direction by $\dot x=1$. A dot above a variable denotes a forward sensitivity here. For addition we add the rates. For multiplication the product rule accounts for both operands changing.

| Result | Forward rate | Number |
| --- | --- | --- |
| $a$ | $\dot x x+x\dot x$ | $1(2)+2(1)=4$ |
| $b$ | $\dot a+\dot x$ | $4+1=5$ |
| $L$ | $\dot a b+a\dot b$ | $4(6)+4(5)=44$ |

This is **forward-mode differentiation**. With several inputs the seed rates specify a direction, so one pass computes a Jacobian-vector product. To recover every partial by seeding just one coordinate at a time would take one such pass per input. Reverse mode is attractive when many inputs feed a single loss.

## Send sensitivity backward

Let $\bar v=\partial L/\partial v$ name the derivative accumulated at any node $v$. Start all entries at zero and seed $\bar L=1$ because the loss changes one for one with itself.

1. Reverse $L=ab$. Multiplying by $b$ gives $\bar a=6$. Multiplying by $a$ gives $\bar b=4$.
2. Reverse $b=a+x$. Both local rates are one. Add 4 to $\bar a$ for a total of 10 and 4 to $\bar x$.
3. Reverse $a=x\cdot x$. The first operand receives $10\cdot2=20$ and the second receives another 20. They refer to the same object. The final $\bar x$ is $4+20+20=44$.

Expanding the original loss independently gives $L=x^4+x^3$. Its derivative $4x^3+3x^2$ gives $32+12=44$. The two modes and this algebra agree.

## Build nodes as Python runs

Each `Scalar` object holds a number, a derivative buffer `grad` and an ordered list of incoming edges. An edge stores a reference to the parent object and the local rate with respect to that operand. Python evaluates `x * x` by calling the special method `x.__mul__(x)`. The new object stores two edges. The number on each edge is the other operand's value during the forward pass.

| Operation | Edge to first input | Edge to second input |
| --- | --- | --- |
| $u+v$ | 1 | 1 |
| $uv$ | $v$ | $u$ |
| $\tanh u$ | $1-(\tanh u)^2$ | no second input |

A constant is just a node whose gradient we can ignore. We never need a printed version of the entire derivative formula. If a conditional chooses a branch, this graph describes the chosen computation. At a discontinuous branch boundary a derivative may fail to exist.

## Visit once, add once per edge

A valid **topological order** places parents before their results. In the script, `visit` recursively visits parents, then appends the current node. The `seen` set compares these objects by identity. Two different inputs can both hold 2 without being the same parameter.

For this graph the resulting order is $x,a,b,L$. Reversing gives $L,b,a,x$. This guarantees that when we propagate from $a$, all of its consumers have already added their contributions. Sending only the first 6 backward early would lose the later 4. Sending the accumulated total twice would overcount. The graph is acyclic because each operation creates a new result from existing operands.

The core instruction is `parent.grad += node.grad * local`. Multiplication composes a path. Addition merges paths. The set deduplicates node visits, while the ordered edges preserve both uses of $x$. Clearing buffers at the start makes repeated calls on this engine independent. Other libraries can accumulate gradients across calls, so check their convention before comparing results.

## Verify and extend

Evaluate the loss at $2+h$ and $2-h$ with $h=10^{-5}$. The central difference should be close to 44. It uses only forward values, making it an independent check of our local backward rules. Our engine uses derivatives of the executed arithmetic, with ordinary floating-point rounding. The finite difference is a separate approximation used for testing.

As a challenge, add a method for squaring. Its single edge should carry $2x$. Replace `x * x` and verify the result stays 44. In a larger network storing a separate Python object per number becomes expensive. Grouping an entire array into one node lets us propagate many sensitivities with one matrix operation.

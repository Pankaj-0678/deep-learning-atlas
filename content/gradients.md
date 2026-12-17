---
title: "Gradients, Jacobians and paths"
module: 4
order: 2
summary: "Track how several inputs affect one score, then reverse a calculation with several outputs."
objectives: ["Calculate partial and directional derivatives","Distinguish a Jacobian-vector product from reverse accumulation"]
prerequisites: ["derivatives"]
quiz: [{"question":"At x = 2, y = 3, what is the gradient of xy + y² in x,y order?","options":["[3, 8]","[2, 6]","[3, 6]"],"answer":0,"hint":"Hold y fixed first, then hold x fixed.","explanation":"The x partial is y. The y partial is x + 2y. The product contributes to both coordinates."},{"question":"A function maps 3 inputs to 2 outputs. What shape is its Jacobian and how many components return from one scalar loss?","options":["3 × 2, two","2 × 3, two","2 × 3, three"],"answer":2,"hint":"Rows correspond to outputs. Reverse propagation returns one sensitivity per input.","explanation":"A 2 × 3 Jacobian maps input changes to output changes. Its transpose maps two loss sensitivities back to three."}]
---

## Two knobs, one cost

Suppose a machine cuts rectangles. We want area 8. Adjustable width $x$ and height $y$ yield area $xy$. Choose a loss $L=(xy-8)^2$, so both undershooting and overshooting hurt. At $(2,3)$ the area is 6, the error is −2 and the loss is 4.

Turn the width knob alone. Each extra unit of width adds $y$ units of area. The square's slope at error −2 is −4. The chain rule gives $-4\cdot3=-12$. Holding one variable fixed while differentiating the other gives a **partial derivative**. We write $\partial$ to signal that other inputs exist.

$$
\nabla L=
\begin{bmatrix}\partial L/\partial x\\\partial L/\partial y\end{bmatrix}
=\begin{bmatrix}2(xy-8)y\\2(xy-8)x\end{bmatrix}
=\begin{bmatrix}-12\\-8\end{bmatrix}
$$

This column of rates is the **gradient**. Increasing width by 0.01 alone should lower loss by about 0.12. The actual value is $(-1.97)^2=3.8809$. The negative sign tells us the local direction of improvement.

## Turn both knobs

For small changes $\Delta x,\Delta y$ the area change is $y\Delta x+x\Delta y+\Delta x\Delta y$. Dropping the much smaller product gives a linear estimate. Passing that change through the square gives

$$
\Delta L\approx-12\Delta x-8\Delta y=\nabla L^\top\Delta p,
\qquad \Delta p=[\Delta x,\Delta y]^\top.
$$

A unit direction $v=[0.6,0.8]^\top$ gives the **directional derivative** $\nabla L^\top v=-13.6$. For a fixed short step the dot product is most negative when the step points opposite the gradient. This follows from cosine similarity reaching −1. It motivates decreasing parameters along the negative gradient.

## Several outputs need a table

Let a function return both area and the sum of side lengths. Stack its derivatives by output row and input column. This table is the **Jacobian** $J$. Its entry $J_{ij}$ says how output $i$ changes per unit of input $j$.

$$
F(x,y)=\begin{bmatrix}xy\\x+y\end{bmatrix},
\qquad J=\begin{bmatrix}y&x\\1&1\end{bmatrix}
=\begin{bmatrix}3&2\\1&1\end{bmatrix}
$$

The forward product $Jv=[3.4,1.4]^\top$ carries a proposed input direction into changes of both outputs. This is a Jacobian-vector product, or JVP.

For the reverse question, let a scalar score be twice area minus the sum of side lengths. Its output sensitivities form $g=[2,-1]^\top$. Width affects both terms. Add the two path contributions $2\cdot3+(-1)\cdot1=5$. Height similarly gives $2\cdot2-1=3$.

$$
J^\top g=\begin{bmatrix}3&1\\2&1\end{bmatrix}
\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}5\\3\end{bmatrix}
$$

This is the column form of a vector-Jacobian product, $g^\top J$. The transpose makes each row collect every path from one input. In a large network we often compute this product directly without storing the entire Jacobian.

## Check a derivative independently

The script nudges one coordinate up and down, keeping the others fixed. It compares loss changes with the two partial derivatives. Check more than one point. A missing factor can go unnoticed if it happens to equal one at your test point.

The derivative of the gradient itself is the **Hessian**. For the original loss the width partial $2(xy-8)y$ changes at rate $2y^2=18$ with width at our point. This curvature explains why the local estimate degrades as the step grows.

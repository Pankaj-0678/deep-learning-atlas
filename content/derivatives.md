---
title: "From a slope to a derivative"
module: 4
order: 1
summary: "Estimate how a small change affects an output and derive rules for connected calculations."
objectives: ["Obtain a derivative from shrinking intervals","Apply product, quotient and chain rules and check the result numerically"]
prerequisites: ["geometry"]
quiz: [{"question":"For f(x) = x² at x = 3, what is the forward slope using a step of 0.2?","options":["6","6.2","9.2"],"answer":1,"hint":"Expand (3 + h)² before dividing by h.","explanation":"The change is 1.24, giving 6.2 after division. Six is the limiting slope. Adding 0.2 to the output does not compute a slope."},{"question":"If g(x) = (3x − 1)², what is its derivative at x = 1?","options":["4","6","12"],"answer":2,"hint":"The inner quantity changes three units per input unit.","explanation":"The inner value is 2. The outer slope is twice that, or 4. Multiply by 3 for 12. Four overlooks the inner slope and six misses the inner value."}]
---

## Ask how sensitive an answer is

A square garden has side length $x$ metres. Its area is $f(x)=x^2$, read “x squared”, or $x$ multiplied by itself. A **function** associates each allowed input with one output. On a graph put $x$ on the horizontal axis and $f(x)$ on the vertical axis. At $x=3$ the graph passes through $(3,9)$.

If you widen every side length from 3 to 4, area grows by 7 square metres. From 3 to 3.1 it grows by 0.61. We want to compare these changes fairly. Divide the vertical change by the horizontal change. This is the slope of a **secant**, a straight line through two points on the curve.

## Shrink the interval

Use $h$ for the change in side length. The larger square adds two strips of size $3h$ plus a corner of size $h^2$.

$$
\frac{f(3+h)-f(3)}{h}
=\frac{9+6h+h^2-9}{h}
=6+h
$$

| Step $h$ | Change in area | Slope |
| --- | --- | --- |
| 1 | 7 | 7 |
| 0.1 | 0.61 | 6.1 |
| 0.01 | 0.0601 | 6.01 |
| −0.01 | −0.0599 | 5.99 |

As the step approaches zero from either side, the slope approaches 6. This approaching value is a **limit**. We never divide by zero. The **derivative** $f'(3)$ is this limit, the slope of the tangent line at 3. Its units are square metres per metre. Repeating the expansion with $x$ in place of 3 gives $f'(x)=2x$.

A tangent predicts $f(3+h)\approx9+6h$. At $h=0.1$ we get 9.6, missing the corner by 0.01. This local straight-line estimate is a first-order Taylor approximation. Large steps can make the missing corner important.

## Build derivative rules from small changes

For $x^n$ with positive integer $n$, expand $n$ copies of $(x+h)$. The unchanged term cancels against $x^n$. There are $n$ ways to choose one $h$, giving $nx^{n-1}h$. After dividing by $h$, terms with two or more copies of $h$ vanish in the limit. This gives the **power rule** $nx^{n-1}$.

Adding functions adds their changes. Constant terms contribute zero. Multiplying functions $u$ and $v$ gives two first-order contributions, because either factor can change.

$$
(u+\Delta u)(v+\Delta v)-uv
=v\Delta u+u\Delta v+\Delta u\Delta v
$$

The symbol $\Delta$ means change. For differentiable functions, dividing by the input step and taking the limit removes the final product of small changes. Thus $(uv)'=u'v+uv'$. For a quotient $r=u/v$ with $v\ne0$, differentiate $rv=u$ to get $r'v+rv'=u'$. Substituting $r=u/v$ and solving gives $r'=(u'v-uv')/v^2$.

## Follow a chain

Suppose $u=2x+1$ and $y=u^2$. A tiny change in $x$ gets doubled before the square sees it. At $x=1$, $u=3$, where the square scales the change by 6. The overall rate is $6\cdot2=12$.

$$
\frac{dy}{dx}=\frac{dy}{du}\frac{du}{dx}
=2(2x+1)\cdot2
$$

Read $dy/dx$ as the derivative of $y$ with respect to $x$. Multiplication connects successive rates, the **chain rule**. Neural networks chain many such steps.

The code below uses a central difference, sampling both sides of the point. The samples are $2h$ apart. For this quadratic the equal corner terms cancel exactly in real arithmetic. With an extremely small step, rounding can make both samples identical. Try $h=10^{-18}$ and compare with $10^{-4}$.

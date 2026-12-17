---
title: "When a slope misleads"
module: 4
order: 3
summary: "Use Taylor approximations and a Hessian to predict how a loss bends, then tell a saddle from a minimum."
objectives: ["Build first- and second-order Taylor predictions along a chosen direction.", "Derive a Hessian-vector product and check it with small perturbations.", "Explain why a zero gradient can occur at both a saddle and a global minimum."]
prerequisites: ["gradients"]
quiz:
  - {"question":"At (2, 3) the loss is 4, the slope along a chosen unit vector is −13.6 and the curvature is 19.28. What is the second-order prediction after a step of 0.1?","options":["2.64","2.7364","2.8328"],"answer":1,"hint":"Start with the tangent prediction. Then multiply the curvature by half the squared step.","explanation":"The tangent gives 4 − 1.36 = 2.64. The correction is 19.28 × 0.01 / 2 = 0.0964. Adding the full 0.1928 would make the model bend twice as sharply as the function."}
  - {"question":"For a scalar loss with six parameters, what are the shapes of Hv and vᵀHv when v is a column?","options":["6 × 6 and 6 × 1","Two scalars","6 × 1 and a scalar"],"answer":2,"hint":"The gradient has one entry per parameter. Its rate of change must have the same shape. Then take a dot product.","explanation":"The 6 × 6 Hessian maps a column of six changes to six gradient changes. Projecting along v produces one number. The full matrix is H itself, and taking only Hv leaves six rates."}
  - {"question":"At the origin, changing either gain alone leaves the loss fixed. Which check proves this point is a saddle?","options":["Moving the gains together lowers the loss, while opposite changes raise it, for arbitrarily small steps.","The gradient is zero.","Both diagonal entries of H are zero."],"answer":0,"hint":"Check slopes first. Then look for a nearby improvement and a nearby worsening in two different directions.","explanation":"Both signs of change near this stationary point rule out a minimum and a maximum. A zero gradient also occurs at a minimum, and zero diagonal entries miss interactions between gains."}
  - {"question":"You replace v by 2v without changing t. What happens to the second-order correction?","options":["It doubles.","It quadruples.","It stays fixed."],"answer":1,"hint":"Count how often v appears in the scalar curvature. Check what happened to the length of the step.","explanation":"The product H(2v) doubles, and the dot product with 2v doubles it again. The correction scales by four. It would stay fixed if you also halved t."}
---

## Can a squared error go negative?

One amplifier multiplies a signal by $x$. A second multiplies the result by $y$. Feed in 1 and aim for 8 at the output. Either amplifier can reverse the sign. These two adjustable gains play the role of weights in two successive layers. We have one example, one prediction $xy$ and one scalar loss

$$
L(x,y)=(xy-8)^2.
$$

This is the [previous lesson's area calculation](/lessons/gradients/) with signed parameters. At $p=[2,3]^\top$ the prediction is 6, the error is $-2$ and the loss is 4. Imagine moving both knobs along the unit column $v=[0.6,0.8]^\top$. Write $t$ for the signed distance along that line. At $t=0.5$ the gains become $(2.3,3.4)$.

The gradient $g=[-12,-8]^\top$ gives slope $g^\top v=-12(0.6)-8(0.8)=-13.6$. A straight line predicts $4-13.6(0.5)=-2.8$. But squaring a real error always gives at least zero. In fact $2.3(3.4)=7.82$ and the loss is $0.0324$. The slope at the start was correct. We used it for the whole journey, even as the slope itself changed.

## Bend the prediction to match the slope change

Freeze the starting point $p$ and direction $v$. The function $f(t)=L(p+tv)$ now has just one input. Think of a slice cut through a landscape along a straight walking path. Height is loss. Its slope $f'(t)$ tells us how height changes. The rate at which that slope changes, $f''(t)$, is the **directional curvature** we use here.

A **Taylor approximation** matches derivatives at a chosen point. The first-order version matches the starting height and slope. To match the second derivative too, try the simplest extra power of $t$.

$$
T_2(t)=A+Bt+Ct^2,\quad
T_2'(t)=B+2Ct,\quad
T_2''(t)=2C.
$$

At zero the three values are $A,B,2C$. Matching them to $f(0),f'(0),f''(0)$ explains the factor of one half.

$$
T_1(t)=f(0)+tf'(0),\qquad
T_2(t)=T_1(t)+\tfrac12 t^2 f''(0).
$$

When $f''(0)>0$ the starting slope increases as we move forward. A negative initial slope then becomes less negative for sufficiently small steps. The quadratic term lifts the prediction above the tangent. Negative curvature bends it below.

## Differentiate the gradient

How do we get $f''(0)$ for any proposed direction? Collect how each gradient entry changes with each parameter. Call this matrix the **Hessian** $H$. It is the Jacobian of the gradient. With $d$ parameters the gradient has shape $(d,1)$ and $H$ has shape $(d,d)$. Row $i$ tracks gradient entry $g_i$ and column $j$ varies parameter $p_j$.

$$
H_{ij}=\frac{\partial g_i}{\partial p_j}.
$$

For our two gains let $e=xy-8$. The square sends back $2e$. The product sends that upstream rate to $x$ multiplied by $y$ and to $y$ multiplied by $x$. Thus $g_x=2ey$ and $g_y=2ex$. Differentiate each once more.

$$
\begin{aligned}
\partial_x g_x&=2y\cdot y=2y^2,\\
\partial_y g_x&=2x\cdot y+2e\cdot1=4xy-16,\\
\partial_x g_y&=2y\cdot x+2e\cdot1=4xy-16,\\
\partial_y g_y&=2x\cdot x=2x^2.
\end{aligned}
$$

Here $\partial_y$ means vary $y$ while holding $x$ fixed. In the second line both the error and the multiplier change. Dropping the derivative of either factor loses part of the interaction. For a loss with continuous second partial derivatives the two mixed derivatives agree. Our polynomial satisfies that condition.

$$
H=\begin{bmatrix}2y^2&4xy-16\\4xy-16&2x^2\end{bmatrix},
\qquad H(2,3)=\begin{bmatrix}18&8\\8&8\end{bmatrix}.
$$

## Pull one direction through the matrix

Along the slice each coordinate $p_j+tv_j$ changes at rate $v_j$. The chain rule gives $f'(t)=g(p+tv)^\top v$. Differentiate again. The direction stays fixed and gradient entry $i$ changes at rate $\sum_j H_{ij}v_j$ at the start. Collecting these rates gives the **Hessian-vector product** $Hv$. Project onto the same direction to find the change of the slope.

$$
f''(0)=\sum_i v_i\sum_j H_{ij}v_j=v^\top Hv.
$$

The shapes are $(1,d)(d,d)(d,1)$, ending in one number. Here

$$
Hv=\begin{bmatrix}
18(0.6)+8(0.8)\\8(0.6)+8(0.8)
\end{bmatrix}
=\begin{bmatrix}17.2\\11.2\end{bmatrix},
\quad v^\top Hv=0.6(17.2)+0.8(11.2)=19.28.
$$

We get $T_2(t)=4-13.6t+9.64t^2$. At $t=0.1$ the correction is $0.0964$. How long does this approximation stay useful?

| Distance | First order | Second order | Actual loss |
|---|---|---|---|
| 0.01 | 3.864 | 3.864964 | 3.86496727 |
| 0.1 | 2.64 | 2.7364 | 2.73968704 |
| 0.5 | −2.8 | −0.39 | 0.0324 |
| 1 | −9.6 | 0.04 | 3.5344 |
| 2 | −23.2 | 15.36 | 45.1584 |

The second estimate can still go negative. To see what it misses, expand the prediction along the line. The error becomes $(2+0.6t)(3+0.8t)-8=-2+3.4t+0.48t^2$. Squaring gives

$$
f(t)=T_2(t)+3.264t^3+0.2304t^4.
$$

Halving a small positive step cuts the leading omitted term by a factor of eight. This exact expansion works because our loss is a polynomial. In general we need a smooth neighborhood for a Taylor argument. At a sharp corner even the first derivative may fail to exist.

## Two points with zero gradient

A point where the gradient vanishes is **stationary**. A rule that always subtracts a multiple of the gradient would stay there. Compare two such points.

**Both gains zero.** The error is $-8$, yet each backward path multiplies by the other gain, which is zero. The loss is 64. Moving either gain alone leaves the output exactly zero. The diagonal entries of $H$ are both zero, but the mixed entries are $-16$. For a unit direction $v=[a,b]^\top$,

$$
v^\top Hv=-32ab,\qquad L(ta,tb)=(t^2ab-8)^2.
$$

Move equally in the same direction, $v=[1,1]^\top/\sqrt2$. Then $ab=1/2$ so the curvature is $-16$ and the loss is $64-8t^2+t^4/4$. Reverse the second component. The curvature becomes $16$ and the loss is $64+8t^2+t^4/4$. At distance one the two losses are 56.25 and 72.25. Arbitrarily short moves also give opposite signs of change. This stationary point is a **saddle**.

**Gains 2 and 4.** Now $e=0$. The loss is zero, the smallest possible value anywhere, so this is a **global minimum**. Every point on $xy=8$ achieves it. At $(2,4)$ we have

$$
v^\top Hv=32a^2+32ab+8b^2=2(4a+2b)^2\ge0.
$$

Try $v=[1,-2]^\top/\sqrt5$. The square vanishes. Along this straight line the product is $8-2t^2/5$, so the actual loss is $4t^4/25$. Zero curvature can hide a fourth-order change. Here we proved minimality using the squared loss itself.

**Experiment.** Open the [curvature lab](/labs/24/). At the origin, predict the effect of switching the second component of a diagonal direction from positive to negative. Check the sign of the curvature and compare the curves. Then try the minimum and find the direction in which the quadratic prediction stays flat even as the actual loss rises.

## Check curvature without storing a large matrix

A million parameters would give a trillion Hessian entries. Often all we need is the change of the gradient in one direction. In the NumPy file, vectors are stored as flat arrays of length two. The function named hvp differentiates the factors of $g=2e[y,x]^\top$ directly. Along $[a,b]^\top$ the error changes at rate $ya+xb$ and the swapped coordinates at rates $[b,a]^\top$. The product rule gives

$$
Hv=2(ya+xb)\begin{bmatrix}y\\x\end{bmatrix}
+2e\begin{bmatrix}b\\a\end{bmatrix}.
$$

At our starting point this is $6.8[3,2]^\top-4[0.8,0.6]^\top=[17.2,11.2]^\top$. The script also constructs the tiny full matrix so you can check the two approaches side by side.

**Coding exercise.** Check the product from two nearby gradients. Then check the scalar curvature independently using only loss values. Which denominator belongs to each?

**Hint.** To measure a first derivative, subtract the two samples. To isolate a second derivative, add them so that the opposite linear terms cancel, then remove the constant terms.

**Solution.** For a small positive spacing $h$, the two gradient samples are $2h$ apart. The two loss samples each contribute half of $h^2 f''(0)$, so together they contribute the full amount.

$$
\begin{aligned}
Hv &\approx \frac{g(p+hv)-g(p-hv)}{2h},\\
v^\top Hv &\approx \frac{L(p+hv)-2L(p)+L(p-hv)}{h^2}.
\end{aligned}
$$

The function named differences prints both checks through the example loop. At $h=0.1$ the scalar estimate is $19.284608$. The extra $0.004608$ comes from the two fourth-power terms. Shrink $h$ and watch what happens. Eventually subtracting nearly equal floating-point values destroys precision, and dividing by $h^2$ magnifies that error. Compare several spacings before diagnosing a wrong derivative.

When you reach [optimization](/lessons/optimization/), return to the first table. A direction can begin downhill and still end above the starting loss. The size of a useful update depends on how quickly the slope changes along the way.

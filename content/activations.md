---
title: "How activations pass gradients"
module: 7
order: 2
summary: "Compare hard cutoffs and smooth gates by following one incoming sensitivity through each."
objectives: ["Derive the tanh and softplus slopes","Diagnose saturation and inactive ReLU units"]
prerequisites: ["neural-networks"]
quiz: [{"question":"A tanh unit outputs 0.8. Its upstream loss derivative is 5. What derivative reaches its input?","options":["4","1.8","0.36"],"answer":1,"hint":"Compute the slope from the output, then apply the chain rule.","explanation":"One minus 0.8 squared is 0.36. Multiplying the upstream 5 gives 1.8. Multiplication by the output instead uses the wrong local rate."},{"question":"A unit sees only negative scores. Which activation here passes the same positive slope for all of them?","options":["ReLU","Sigmoid","Leaky ReLU with slope 0.01"],"answer":2,"hint":"Distinguish a constant slope from a slope that varies with the input.","explanation":"The leaky negative branch is linear. ReLU blocks these gradients and a sigmoid varies with the score."}]
---

## A number travels in each direction

Let $z$ be a neuron's score and $h=f(z)$ its output. Suppose the final loss $L$ changes by three units for a small unit change in $h$, so the incoming or **upstream gradient** is $g=\partial L/\partial h=3$. The chain rule tells us what travels backward.

$$
\frac{\partial L}{\partial z}=g f'(z)
$$

For a vector, apply this rule at each coordinate independently when each activation uses just one score. The activation's slope determines how much of the training signal reaches earlier layers.

## Gates with corners

ReLU gives $\max(0,z)$. At $z=2$ the local slope is one and the full 3 passes through. At $z=-2$ it is zero and no signal returns. A unit whose score stays negative for every training example receives no gradient through this branch. At the corner $z=0$ choose a convention such as zero and avoid that point in smooth numerical checks.

**Leaky ReLU** uses $az$ for negative inputs with a small positive $a$. At $a=0.01$ it passes 0.03 of our upstream signal in absolute units. The exponential linear unit, **ELU**, uses $a(e^z-1)$ on the negative side. Its negative slope is $ae^z$, becoming very small far below zero. Both use the identity on the positive side.

## Bounded outputs and saturation

The sigmoid maps scores into $(0,1)$, useful for deciding what fraction to keep. Its slope $\sigma(z)(1-\sigma(z))$ is at most 0.25. With four such local factors and all connecting weights equal to one, a signal of 3 can shrink to at most $3/256$. **Saturation** means a large score change produces little output change because the curve has flattened.

The hyperbolic tangent, **tanh**, gives both signs. Rewrite it with the sigmoid and apply the chain rule. Put $s=\sigma(2z)$.

$$
h=\tanh z=\frac{e^{2z}-1}{e^{2z}+1}=2s-1
$$

$$
h'=2s(1-s)\cdot2=4s(1-s)
=1-(2s-1)^2=1-h^2
$$

Near zero the slope approaches one. At $h=0.9$ only 0.19 remains, giving a backward value of $3\cdot0.19=0.57$. A recurrent network can reuse the saved hidden value to compute this slope.

## Smooth alternatives

**Softplus** replaces the corner by $\ln(1+e^z)$. Differentiating gives $e^z/(1+e^z)=\sigma(z)$. At zero the value is $\ln2$ and the slope is 0.5. Use the stable logarithm trick from logistic regression for large positive values.

**SiLU**, also called Swish with coefficient one, multiplies the score by a sigmoid gate. By the product rule the slope of $z\sigma(z)$ is $\sigma(z)+z\sigma(z)(1-\sigma(z))$. The first term follows the direct path through the score, the second follows its effect on the gate.

**GELU** uses $z\Phi(z)$, where $\Phi(z)$ is the probability that a standard Gaussian draw is at most $z$. The slope of that cumulative probability is the density $\phi(z)=e^{-z^2/2}/\sqrt{2\pi}$. The product rule gives $\Phi(z)+z\phi(z)$. At zero both SiLU and GELU pass half of the upstream gradient. The [original GELU paper](https://arxiv.org/abs/1606.08415) describes this probabilistic weighting.

The script uses Python's `erf` function to compute the Gaussian cumulative probability, via $\Phi(z)=(1+\mathrm{erf}(z/\sqrt2))/2$. Each pair printed is the forward value and local slope. Multiply the second by 3 to reproduce the backward example. Compare scores −2, 0 and 2 before choosing an activation for a layer.

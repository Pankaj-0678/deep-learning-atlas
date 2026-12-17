---
title: "Turn a score into a probability"
module: 6
order: 2
summary: "Predict whether a delivery is late and derive the binary classification gradient."
objectives: ["Connect log odds to the sigmoid and its decision boundary","Derive binary cross-entropy gradients and implement a stable loss"]
prerequisites: ["regression"]
quiz: [{"question":"With score z = 2x − 6 and threshold 0.5, where is the decision boundary?","options":["x = 0.5","x = 3","x = 6"],"answer":1,"hint":"Find where the score equals zero.","explanation":"The sigmoid equals one half at score zero. Solving 2x − 6 = 0 gives 3. The probability threshold differs from the input boundary."},{"question":"At score 0 and label 1, which is the derivative of the loss with respect to the score?","options":["−0.5","0.25","0.5"],"answer":0,"hint":"Compute the predicted probability and subtract the label.","explanation":"One half minus one equals −0.5. The sigmoid alone has slope 0.25. A positive loss derivative would lower the score under descent."}]
---

## A line can leave the probability range

The shop calls a trip late if it misses the promised time. Label late trips 1 and the others 0. Predicting a probability of lateness allows the dispatcher to weigh the cost of sending help. A line can predict −0.3 or 1.4. How can we keep its useful weighted sum while guaranteeing a valid probability?

For a probability $p$ strictly between zero and one, the **odds** of lateness are $p/(1-p)$. At $p=0.75$ the odds are 3 to 1. Odds are positive, and their logarithm ranges over the whole number line. **Logistic regression** models these log odds by a score, or **logit**, $z=wx+b$.

$$
\ln\frac{p}{1-p}=z
\Rightarrow p=e^z(1-p)
\Rightarrow p(1+e^z)=e^z
\Rightarrow p=\frac{1}{1+e^{-z}}=\sigma(z)
$$

This S-shaped function is the **sigmoid**. At $z=0$ it gives 0.5. With a 0.5 threshold the **decision boundary** is the line $w^\top x+b=0$ for two input features. Different costs can justify changing the threshold after validation.

## Differentiate the curve

Write $p=(1+e^{-z})^{-1}$. The reciprocal rule contributes a minus sign and a squared denominator. The derivative of $e^{-z}$ contributes a second minus sign.

$$
\frac{dp}{dz}=\frac{e^{-z}}{(1+e^{-z})^2}
=\frac{1}{1+e^{-z}}\frac{e^{-z}}{1+e^{-z}}=p(1-p)
$$

The last equality uses $1-p=e^{-z}/(1+e^{-z})$. The slope is largest at the uncertain middle and small near either extreme.

## Score the observed class

The probability of the actual label is $p$ when $y=1$ and $1-p$ when $y=0$. Using the two possible labels as switches gives the binary cross-entropy for a single example.

$$
L=-y\ln p-(1-y)\ln(1-p)
$$

The derivative of the second log has a minus sign from differentiating $1-p$. Multiply the resulting upstream rate by the sigmoid slope.

$$
\frac{\partial L}{\partial z}
=\left(-\frac{y}{p}+\frac{1-y}{1-p}\right)p(1-p)
=-y(1-p)+(1-y)p=p-y
$$

The slope gradient is $(p-y)x$ and the bias gradient is $p-y$. For a batch mean, average each gradient over the examples.

Take $x=2,y=1,w=0,b=0$. We have $p=0.5$, $L=\ln2\approx0.693$, and gradients $-1,-0.5$. At rate 0.1 the new weights are $0.1,0.05$, giving logit $0.25$ and probability about 0.562. The update raised the probability of the observed class.

## Preserve a large mistake

At $z=1000$, the computed sigmoid may round to exactly one. If $y=0$, computing $\ln(1-p)$ then fails. Substitute the sigmoid into the loss first to obtain $\ln(1+e^z)-yz$. For positive $z$, factor $e^z$ out of the logarithm. This yields a formula that works for both signs.

$$
L=\max(z,0)-yz+\ln(1+e^{-|z|})
$$

The exponential now receives a nonpositive argument. Python's `log1p(t)` accurately computes $\ln(1+t)$ for small $t$. In the script we also switch sigmoid formulas by sign. Try forcing the intercept to −1000 and checking that a late example still has a gradient close to −1 with respect to the score.

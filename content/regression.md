---
title: "Fit a line by gradient descent"
module: 6
order: 1
summary: "Learn a slope and an intercept by tracing a complete update on two examples."
objectives: ["Derive both mean squared error gradients","Implement simultaneous updates and check a held-out prediction"]
prerequisites: ["information"]
quiz: [{"question":"Two errors are −2 and +2. Which gradients must cancel?","options":["Both slope and intercept","Intercept only","Neither"],"answer":1,"hint":"The slope derivative also includes the input.","explanation":"The intercept derivative averages twice the errors, giving zero. When inputs differ the weighted errors need not cancel, so only the intercept is guaranteed."},{"question":"If the gradient of a weight is −3, the current weight is 2 and the rate is 0.1, what is the next weight?","options":["2.3","1.7","−0.3"],"answer":0,"hint":"Subtract the learning rate times the gradient from the current weight.","explanation":"Subtracting −0.3 adds 0.3. The second option follows the gradient uphill and the third records a scaled gradient without updating."}]
---

## Let the starting fee move

A courier needs time to pack a parcel even when the destination is next door. Model minutes as $\hat y=wx+b$. The **slope** $w$ controls minutes per kilometre. The **intercept**, also called bias $b$, adds the same packing time to every trip. Fitting a linear combination of features and a bias to numerical targets is **linear regression**.

Start with two invented training pairs, $(1,3)$ and $(2,5)$. We could draw the line through both by hand. Thousands of noisy records and hundreds of features would make that difficult. We need a repeatable way to change many weights.

## Score a guess

The signed error on trip $i$ is $e_i=wx_i+b-y_i$. Squaring prevents cancellation and makes large misses count more heavily. A four-minute gap costs sixteen units, four times the cost of a two-minute gap. Averaging lets us compare batches of different sizes. With $n$ trips our scalar **mean squared error** is

$$
L=\frac1n\sum_{i=1}^{n}e_i^2.
$$

At $w=1,b=0$, guesses are 1 and 2. Errors are −2 and −3. The loss is $(4+9)/2=6.5$ squared minutes. Taking its square root would restore minutes for reporting.

## Ask each parameter for its contribution

Start at the loss and follow the chain rule. Each square contributes $1/n$ of its value. Differentiating the square multiplies by $2e_i$. For the intercept each error changes one for one with $b$. For the slope the local rate is the distance $x_i$. Both parameters participate in every prediction, so add all paths.

$$
\frac{\partial L}{\partial b}=\frac2n\sum_i e_i,\qquad
\frac{\partial L}{\partial w}=\frac2n\sum_i e_i x_i
$$

| Trip | Error | Contribution to bias gradient | Contribution to slope gradient |
| --- | --- | --- | --- |
| 1 | −2 | −2 | −2 |
| 2 | −3 | −3 | −6 |
| Total | | −5 | −8 |

The longer ride exerts more leverage on the slope. Our two gradients used the same original predictions.

## Take a step and measure it

**Gradient descent** subtracts the gradient multiplied by a positive step size, the **learning rate** $\eta$. Locally, moving opposite the gradient decreases the loss. A step that is too long can overshoot.

$$
w_{\rm new}=1-0.1(-8)=1.8,\qquad b_{\rm new}=0-0.1(-5)=0.5
$$

The predictions become 2.3 and 4.1. The errors are −0.7 and −0.9. The new loss is $(0.49+0.81)/2=0.65$. Repeating this process approaches $w=2,b=1$. Try $\eta=1$ for one step and check the loss. You get parameters 9 and 5, errors 11 and 18, and loss 222.5. Correct derivatives do not guarantee a useful step size.

## From a loop to a matrix

In the vectorized version use examples as rows. The design matrix $X$ has one column of distances and a second column of ones to multiply the bias. The parameter column $\theta=[w,b]^\top$ has shape $(2,1)$. Then $e=X\theta-y$ has shape $(n,1)$ and $2X^\top e/n$ has shape $(2,1)$. Transposing makes each parameter collect its contribution from every example.

Check `predict(3)` conceptually by evaluating the fitted line at 3 km. The synthetic rule would give 7 minutes. This extrapolates beyond the training range. Even a near-perfect answer here says little about real courier trips. Inspect a plot of errors against distance for curvature before trusting a straight line.

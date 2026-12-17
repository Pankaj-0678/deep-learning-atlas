---
title: "Backpropagation through a small network"
module: 8
order: 1
summary: "Trace a prediction error through two layers, then check each gradient by perturbing a single weight."
objectives: ["Read a computational graph in both directions.","Derive weight, bias and input gradients for a batch.","Detect a wrong gradient before it spoils training."]
prerequisites: ["neural-networks"]
quiz:
  - {"question":"At the starting point we increase w by 0.001, holding everything else fixed. How much does loss change to first order?","options":["About +0.001","About +0.006","About −0.006"],"answer":1,"hint":"The derivative is the local rate per unit of w.","explanation":"Multiply 6 by 0.001. The first choice ignores both multipliers on the path. A negative sign would describe decreasing w."}
  - {"question":"A shared bias reaches the loss along two paths with contributions +3 and −5. What gradient should the optimizer receive?","options":["−15","−5","−2"],"answer":2,"hint":"Imagine a tiny increase in the bias happening on both paths simultaneously.","explanation":"The total first-order change is 3δ − 5δ. Multiplication composes successive edges and assignment would discard the first path."}
  - {"question":"With 4 output features, 3 input features and 7 examples as columns, which expression gives the weight gradient?","options":["X times D transposed","D times X transposed","D transposed times X"],"answer":1,"hint":"The answer needs 4 rows and 3 columns. The batch index must disappear.","explanation":"D is 4 by 7. Multiplying by X transposed, 7 by 3, sums over all examples. The first option swaps the axes and the last has incompatible inner sizes."}
  - {"question":"At w = b = 0 and x = 2, a centered check of dL/dw disagrees with the chosen backward value of zero. What should you inspect first?","options":["Whether the two trials activate different ReLU branches","Whether the optimizer has a large learning rate","Whether the output bias should be removed"],"answer":0,"hint":"Compute z at positive and negative perturbations of w.","explanation":"Positive w makes z positive and negative w closes the gate. A centered difference mixes those branches. An optimizer step plays no role in this test. Removing the output bias would change the model and leave the corner in place."}
  - {"question":"The two readings contribute +1 and −2 to the output bias gradient before averaging. What happens to c under gradient descent with rate 0.01?","options":["It decreases by 0.005","It increases by 0.005","It increases by 0.01"],"answer":1,"hint":"First average the signed contributions. Then subtract the result times the learning rate.","explanation":"The gradient is (1 − 2) / 2 = −0.5. Subtracting a negative increases c. An increase of 0.01 would use the sum loss."}
---
## A prediction has several causes

A meter gives a reading of 2. A calibrated reference says the corrected value should be 1. Your network says 2. Which of its four adjustable numbers should move, and by how much?

Trying each dial in turn works for four dials. A million dials would require a million new predictions just to guess which way to turn. Instead, record how each little operation responds to a change. Work backward from **one number** measuring the mistake. A single reverse traversal gives a sensitivity for every dial. An optimizer can then use those sensitivities to change the model.

The network has one hidden unit and one output. A hidden unit computes an intermediate feature. Here it passes positive values through unchanged and blocks negative ones, the rectified linear unit or ReLU. The output stays linear so that it can represent negative readings as well.

## Record the forward pass

Draw one box per calculation. A directed edge points from a value to an operation that reads it. This is a **computational graph**. Keep the intermediate values beside the boxes. They will supply local rates on the return trip.

| Box | Calculation | Value |
|---|---|---|
| Input | meter $x$, target $t$ | $2, 1$ |
| First score | $z=wx+b$ | $0.5(2)+0=1$ |
| Hidden unit | $h=\max(0,z)$ | $1$ |
| Prediction | $\hat y=uh+c$ | $3(1)-1=2$ |
| Error | $e=\hat y-t$ | $2-1=1$ |
| Loss | $L=e^2/2$ | $0.5$ |

The square treats overshoots and undershoots symmetrically. The half cancels the 2 when differentiating. All quantities here are scalars. The four dials are $w,b,u,c$. The input and target stay fixed.

## Why rates multiply and add

Write $\bar v=\partial L/\partial v$. This bar means how quickly the final loss changes when we nudge a particular value. It has the same shape as that value. Start with $\bar L=1$ because increasing the loss itself by one increases it by one.

Suppose $h$ changes by a small amount $\delta$. The prediction moves by $u\delta$. The loss moves by roughly $\bar{\hat y}$ times that prediction change. Dividing by $\delta$ gives $\bar h=u\bar{\hat y}$. The incoming rate is often called the **upstream gradient**. The multiplier $u$ is the **local derivative**. Multiplying rates cancels the intermediate unit, just like converting kilometres per hour to metres per hour.

If the same value feeds two boxes, nudging it changes both outputs at once. Each change contributes to the same loss. For example, $L(v)=v^2+3v$ changes by $(2v+3)\delta+\delta^2$. The squared perturbation vanishes relative to $\delta$ in the limit. At $v=2$, the two paths contribute 4 and 3, so the gradient is 7. Even the expression $v^2=v\cdot v$ has two edges, each contributing $v$.

## Walk the graph backward

1. **Square.** Expanding $(e+\delta)^2/2$ gives $e^2/2+e\delta+\delta^2/2$. The local rate is $e$, hence $\bar e=1$.
2. **Subtract.** A unit change to the prediction passes straight into the error. Thus $\bar{\hat y}=\bar e=1$. A target change would enter with opposite sign.
3. **Second affine map.** Holding the other inputs constant gives $\bar u=\bar{\hat y}h=1$, $\bar c=\bar{\hat y}=1$ and $\bar h=u\bar{\hat y}=3$. The forward value $h$ determines the weight sensitivity. The old weight determines the signal sent to the hidden unit.
4. **ReLU.** At a positive score the graph has slope 1. At a negative score it has slope 0. At zero the derivative does not exist and the examples choose a backward value of 0. Here $\bar z=3(1)=3$.
5. **First affine map.** We get $\bar w=\bar z x=6$, $\bar b=\bar z=3$ and $\bar x=w\bar z=1.5$. We keep the meter fixed. Its gradient would matter if an earlier trainable layer supplied the reading.

Use the original parameters until every gradient has been computed. Updating $u$ before calculating $\bar h$ would differentiate a different model part way through the pass.

## Make one update and test it

Gradient descent subtracts a fraction $\eta$ of each derivative. The minus sign follows from the local approximation $\Delta L\approx\sum_i\bar w_i\Delta w_i$. Substituting $\Delta w_i=-\eta\bar w_i$ gives a nonpositive predicted change for $\eta>0$.

With $\eta=0.01$, the parameters become $(0.44,-0.03,2.99,-1.01)$. Now $z=0.85$, the prediction is $2.99(0.85)-1.01=1.5315$, and the loss is about $0.14125$. There is no guarantee for a large step. Try a rate of 1 on paper. The hidden unit switches off and its incoming weights stop learning from this example.

For an independent check, restore the starting values. Change only $w$ by $s=\pm0.001$. The error becomes $1+6s$. Therefore

$$
\frac{L(w+0.001)-L(w-0.001)}{0.002}
=\frac{0.506018-0.494018}{0.002}=6.
$$

This centered difference estimates the tangent using a chord. A very large step can cross a ReLU corner. An extremely small one subtracts nearly identical floating-point numbers. In double precision, try several steps around $10^{-5}$ and check stability.

## Compare three controlled experiments

In the [backpropagation lab](/labs/5/), reset before each trial. Keep the reading at 2. The **learning rate** controls how far training moves. The **perturbation** changes a parameter temporarily to measure a slope.

1. **Freeze three parameters.** Choose **Only w** and apply the update. The same $w=0.44$ now gives $3(0.44\cdot 2)-1=1.64$, so $L=0.64^2/2=0.2048$. The difference from $0.141246$ comes from keeping the other three parameters fixed. Freezing a parameter can leave its gradient nonzero.
2. **Overshoot.** Update all four at rate 1. The values become $(-5.5,-3,2,-2)$. The hidden score is $-14$, so the prediction is just $c=-2$. Loss jumps to $4.5$. The next gradient is $(0,0,0,-3)$. The output bias still has a path to the loss even though the hidden unit is silent.
3. **Probe a corner.** Set $w=0$ and keep $b=0$. Increase $w$ by $\epsilon>0$ and the error becomes $6\epsilon-2$. Decrease it by the same amount and the error stays $-2$. The centered estimate is $[(6\epsilon-2)^2-4]/(4\epsilon)=9\epsilon-6$. As $\epsilon$ shrinks it tends to $-6$, halfway between the left slope $0$ and right slope $-12$. A smaller step cannot create a unique derivative here. Move $w$ away from zero before checking again.

## From one example to a matrix

Stack $B$ examples as columns of $X$ with $n$ features each. Let $W$ have $m$ output rows and $n$ input columns. A bias column $b$ is copied across the batch. Each output entry is

$$
Z_{ik}=\sum_{j=1}^n W_{ij}X_{jk}+b_i.
$$

Let $D_{ik}=\partial L/\partial Z_{ik}$ include any averaging from the loss. A single weight $W_{ij}$ affects row $i$ in **every** example $k$ with local slope $X_{jk}$. An input $X_{jk}$ affects **every** output $i$ in just example $k$. Thus

$$
\bar W_{ij}=\sum_k D_{ik} X_{jk},\qquad
\bar X_{jk}=\sum_i W_{ij}D_{ik},\qquad
\bar b_i=\sum_k D_{ik}.
$$

| Result | Product | Shape |
|---|---|---|
| $\bar W$ | $DX^\top$ | $(m,B)(B,n)\to(m,n)$ |
| $\bar X$ | $W^\top D$ | $(n,m)(m,B)\to(n,B)$ |
| $\bar b$ | sum columns of $D$ | $(m,1)$ |

Transposing places the index being summed on the two touching axes. It also explains the geometry. Forward multiplication combines input directions into outputs. The transpose distributes a sensitivity in output space back along the input directions. It works even for a rectangular map that cannot be inverted.

For one example $D=(2,-1)^\top$ and $X=(3,4)^\top$. Every output rate pairs with every input feature. This **outer product** is $[[6,8],[-3,-4]]$. A dot product would collapse the pairs to a single number and lose which weight to update.

## Read and modify the implementations

Start with the scalar Python version. Each line beginning with a name like `dh` computes a bar quantity above. Then compare NumPy, where `@` contracts matching axes, `*` acts entry by entry and `keepdims=True` preserves the bias column. A mean loss divides the initial gradient by the number of prediction entries exactly once.

The framework versions store the same weights as trainable tensors. PyTorch records operations during the forward pass and adds derivatives into `.grad` when `backward()` runs. Clear them before the next independent step. TensorFlow records the operations inside a gradient tape and returns derivatives in the requested variable order. Both examples explicitly choose plain gradient descent and double precision. Their final measurements reuse a single training example, so they cannot establish generalization.

**Experiment.** Add a second column with $x=-2$ and $t=1$. Before executing, predict which gradients change. Its hidden output is zero and prediction is $-1$. Its contribution to $\bar c$ before averaging is $-2$ and all its weight derivatives vanish. The batch gradients in parameter order are $(3,1.5,0.5,-0.5)$. If your bias gradient has two columns, you forgot to undo the copying.

To see the accumulation, reset the lab and add the second reading. The two losses are $0.5$ and $2$. Their mean is $1.25$. The first path contributes $(3,1.5,0.5,0.5)$ after dividing by two, and the second contributes $(0,0,0,-1)$. Adding the rows recovers the batch gradient. The new example has reversed the sign of the update for $c$. Trace each reading to see why only the output bias receives competing signals.

For a historical account read [Rumelhart, Hinton and Williams, Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0). Look for how the error signal of a hidden unit depends on the units that use it.

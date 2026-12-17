---
title: "Overfitting, dropout and an honest stopping rule"
module: 9
order: 2
summary: "Distinguish a model that has memorized its data from one that has barely learned."
objectives: ["Diagnose training and validation curves","Derive inverted dropout and its backward mask"]
prerequisites: ["optimization"]
quiz: [{"question":"A feature has value 6 and keep probability 0.75. What values can inverted dropout produce during training?","options":["0 or 4.5","0 or 8","Always 6"],"answer":1,"hint":"Divide a surviving feature by its chance to survive.","explanation":"A retained value becomes 6 / 0.75 = 8. Multiplying would reduce the average. Evaluation normally leaves this feature at 6."},{"question":"Training error keeps dropping while validation error rises repeatedly. What is a useful first response?","options":["Choose a checkpoint by test performance","Always train longer","Inspect the split and restore the best validation checkpoint"],"answer":2,"hint":"Which set is reserved for model selection?","explanation":"A widening gap can indicate overfitting or distribution shift. Check the split and use validation to select a model. Tuning on the test set corrupts the final estimate."}]
---

## Read two curves together

A courier model has enough adjustable values to memorize individual receipts. Imagine these illustrative errors measured with identical evaluation settings after each pass through the training records, called an **epoch**.

| Epoch | Training MAE | Validation MAE |
| --- | --- | --- |
| 1 | 9 | 10 |
| 2 | 5 | 6 |
| 3 | 3 | 5 |
| 4 | 1 | 7 |
| 5 | 0.1 | 8 |

The widening gap after epoch 3 suggests **overfitting**, learning details that do not transfer to fresh rides. Check whether later validation trips came from another town before blaming the model. If both errors remain high, **underfitting** is possible. First check that a tiny sample can be memorized. Failure there suggests a code, label or optimization issue.

A rigid rule can miss real structure consistently, giving high **bias**. A flexible rule may vary greatly when trained on slightly different samples, giving high **variance**. In this usage bias describes systematic prediction error, distinct from the additive bias parameter.

## Constrain the fit

**Regularization** changes training to discourage fragile solutions. An L2 penalty $\lambda\sum_j w_j^2/2$ adds $\lambda w_j$ to each gradient. Larger weights receive stronger pressure. An L1 penalty $\lambda\sum_j|w_j|$ adds $+\lambda$ for positive weights and $-\lambda$ for negative ones. At zero a slope convention such as zero is needed. L1 can favor sparse solutions with many weights at zero.

**Early stopping** limits how long we fit. Save a copy of the parameters whenever validation error improves. With patience of two evaluations in the table, stop after epoch 5 and restore epoch 3. Recording only a reference to an array that is updated in place can silently lose the earlier model.

## Randomly hide a feature

Suppose two signals predict a delay but one is occasionally missing. A network may rely heavily on the easier one. **Dropout** temporarily removes random activations during training, encouraging the remaining pathways to be useful. Use an independent mask $m_i$ equal to one with keep probability $q$ and zero otherwise. For $0<q\le1$, inverted dropout computes

$$
y_i=\frac{m_i x_i}{q},\qquad E[y_i\mid x_i]=q\frac{x_i}{q}+(1-q)0=x_i.
$$

For $x=[2,-4,6]^\top$, $q=0.5$ and mask $[1,0,1]^\top$, we see $[4,0,12]^\top$. The expected activation is preserved even though any one sample can change significantly. A nonlinear function applied afterwards need not preserve its expected output.

## Reuse the same mask backward

During a given training step the mask is fixed. Each coordinate multiplies by a constant $m_i/q$. No other coordinate depends on $x_i$. For scalar loss $L$ and upstream $g_i=\partial L/\partial y_i$,

$$
\frac{\partial L}{\partial x_i}=g_i\frac{m_i}{q}.
$$

Incoming values $[3,1,-2]^\top$ give $[6,0,-4]^\top$. Resampling during the reverse pass would differentiate a different network. At ordinary evaluation, inverted dropout is the identity. Repeated predictions should agree if all other operations are deterministic.

For a controlled comparison, keep the data split fixed and record the random seed, keep probability, optimizer and best validation epoch. Repeat with several seeds before interpreting a small difference. The [original dropout paper](https://jmlr.org/papers/v15/srivastava14a.html) provides the motivation. This example uses training-time scaling.

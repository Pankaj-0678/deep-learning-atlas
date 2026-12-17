---
title: "Softmax and the cross-entropy gradient"
module: 6
order: 3
summary: "Normalize competing scores, handle large logits and derive the full probability Jacobian."
objectives: ["Compute a stable softmax and log loss","Derive both the general backward pass and predictions minus targets"]
prerequisites: ["logistic"]
quiz: [{"question":"All three logits increase by 100. What happens to the probabilities?","options":["They become uniform","They stay unchanged","The largest becomes one"],"answer":1,"hint":"Factor the same exponential out of numerator and denominator.","explanation":"A common shift cancels. Scaling the logits would change the gaps. Shifting them preserves every ratio."},{"question":"The probabilities are (0.2, 0.5, 0.3). The last class is correct. What gradient reaches the three logits?","options":["(0.2, 0.5, −0.7)","(0, 0, −0.7)","(−0.2, −0.5, 0.7)"],"answer":0,"hint":"Subtract a target vector whose last entry is one.","explanation":"All logits participate through the denominator. Subtracting one only at the target gives a zero-sum gradient. Reversing its sign would train against the target."},{"question":"Two examples use a mean loss. Each has first-class probability 0.4 and label in the second class. What is each first-logit derivative?","options":["0.8","0.4","0.2"],"answer":2,"hint":"Trace the mean operation before the individual losses.","explanation":"Each per-example derivative 0.4 receives a factor of one half. Summing contributions for a shared bias would then give 0.4."}]
---

## One outcome among several

A sorter must send one parcel to exactly one of three depots. Three independent sigmoids could all report 0.9. Instead, let each depot have a real score $z_i$. Exponentiating makes every score positive. Dividing by their sum allocates a total probability of one, preserving the ordering.

$$
S=\sum_{j=1}^C e^{z_j},\qquad p_i=\frac{e^{z_i}}{S}
$$

Here $C$ counts classes. Both $z$ and $p$ are columns of shape $(C,1)$. This operation is **softmax**. It treats a score difference as a log probability ratio, because $p_i/p_j=e^{z_i-z_j}$. For labels that can co-occur, such as fragile and urgent, separate sigmoids may be more appropriate.

## Normalize without overflow

Consider $z=[1000,1000+\ln2,1000]^\top$. Computing $e^{1000}$ directly can overflow. Subtracting a common value $m$ multiplies all exponentials by $e^{-m}$, a factor that cancels. Choose $m$ as the largest logit. Then all shifted logits are nonpositive, and at least one exponential is one.

| Class | Shifted score | Exponential | Probability |
| --- | --- | --- | --- |
| A | $-\ln2$ | 0.5 | 0.25 |
| B | 0 | 1 | 0.5 |
| C | $-\ln2$ | 0.5 | 0.25 |

Suppose B is correct. The loss is $-\ln 0.5=\ln2$. For a rare class the computed probability might round to zero. Work with the shifted scores $s_i=z_i-m$ directly. Rearranging the log of the probability gives the **log-sum-exp** calculation for a target index $t$.

$$
L=-\ln p_t=-s_t+\ln\sum_j e^{s_j}
$$

For shifted scores $[0,-1000]$ and the second class, this still yields a loss close to 1000. For a table of examples, normalize over classes independently for each example.

## A change affects every probability

Differentiate $p_i$ with respect to score $z_j$. The numerator changes only when $i=j$. Define $\delta_{ij}$ to be one for matching indices and zero otherwise. The denominator always changes by $e^{z_j}$. The quotient rule gives

$$
J_{ij}=\frac{\partial p_i}{\partial z_j}
=\frac{\delta_{ij}e^{z_i}S-e^{z_i}e^{z_j}}{S^2}
=p_i(\delta_{ij}-p_j).
$$

This is a $C\times C$ Jacobian. The diagonal $p_i(1-p_i)$ is positive, while the other entries $-p_ip_j$ are negative. Increasing B's score takes probability away from both competitors.

$$
J=\begin{bmatrix}
0.1875&-0.125&-0.0625\\
-0.125&0.25&-0.125\\
-0.0625&-0.125&0.1875
\end{bmatrix}
$$

Each column sums to zero. A score change can redistribute mass but cannot create it.

## Reverse the calculation efficiently

For any scalar objective, let $g_i=\partial L/\partial p_i$ be the upstream gradient. Collect all the paths from one score to the loss.

$$
\frac{\partial L}{\partial z_j}
=\sum_i g_i p_i(\delta_{ij}-p_j)
=p_j\left(g_j-\sum_i g_i p_i\right)
$$

Form a dot product once, subtract that scalar from each upstream entry, then multiply element-wise by $p$. This takes work proportional to $C$ and avoids storing $C^2$ entries. Attention layers need this general version.

For cross-entropy $L=-\sum_i y_i\ln p_i$ with target probabilities summing to one, $g_i=-y_i/p_i$. Their weighted sum is $-\sum_i y_i=-1$. Substitution gives

$$
\frac{\partial L}{\partial z_j}=p_j(-y_j/p_j+1)=p_j-y_j.
$$

For B, the target column $y=[0,1,0]^\top$ has a single one. The upstream gradient is $[0,-2,0]^\top$ and the score gradient is $[0.25,-0.5,0.25]^\top$. Subtracting a small multiple of that gradient raises B and lowers the alternatives. The script copies the probabilities before subtracting one so later inspection still shows a valid distribution.

## Debug the reduction

If you average over $B$ examples, divide each score gradient by $B$ exactly once. A common mistake is passing probabilities into a loss that internally normalizes scores. That applies softmax twice. Another is normalizing across the batch. Duplicate a sample and check that its probability vector stays the same. In a language model the competing classes are vocabulary entries at one prediction position.

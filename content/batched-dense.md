---
title: "When two outputs disagree about a hidden weight"
module: 8
order: 4
summary: "Backpropagate through three hidden units and two outputs, then reproduce the same update with unequal pieces of a batch."
objectives: ["Distinguish cancellation across outputs from a closed ReLU gate","Compute every parameter and input gradient with column batches","Reconcile framework layouts and accumulate unequal batches correctly"]
prerequisites: ["backprop","arrays"]
quiz:
  - {"question":"For example 1 both output errors are +1. Why is the first hidden score's gradient zero?","options":["The score is negative","The two outgoing weights have opposite signs and equal magnitude","A mean loss removes the first example"],"answer":1,"hint":"Check the sign of the score, then read down the first column of U.","explanation":"The score is +1.5, so ReLU passes the signal. The two terms +1/6 and −1/6 cancel before the gate. The mean scales both terms equally and includes all examples."}
  - {"question":"With 7 inputs, 4 hidden units, 2 outputs and 5 examples as columns, what is the shape of U transposed times D?","options":["4 by 5","4 by 2","2 by 5"],"answer":0,"hint":"Keep one entry per hidden unit per example. Which index is summed away?","explanation":"U transposed is 4 by 2 and D is 2 by 5. Multiplication eliminates the output index. The other two options give the operands' shapes."}
  - {"question":"A programmer computes dy = error / error.size and then dc = dy.mean(axis=1, keepdims=True). What happens to the first output bias gradient here?","options":["It remains 1/6","It becomes 1/2","It becomes 1/18"],"answer":2,"hint":"Write the three values in the first row of dy. Compare adding them with averaging them.","explanation":"The sum is (1 − 1 + 1)/6 = 1/6. Averaging again divides by three, giving 1/18. A value of 1/2 would omit the batch divisor entirely."}
  - {"question":"A second run splits five examples into groups of four and one. The local mean gradients for one weight are −2 and +3. What is the full gradient at the same weights?","options":["+0.5","−1","+1"],"answer":1,"hint":"Undo each local average, add the totals and divide by five.","explanation":"Four examples contribute a total of −8. The fifth adds 3, yielding −5/5 = −1. The simple mean +0.5 overweights the small group. Adding the means gives +1 and can even reverse the direction."}
---

## An active neuron with no signal

Two sensors on a drawing tablet report voltages. A calibration rig tells us the true horizontal and vertical position of the pen. We want a single model to predict both coordinates. A feature that helps locate the pen horizontally might also help locate it vertically, so we let both outputs read the same hidden units.

Suppose the model places the pen one unit too far right and one unit too high. A hidden unit is active, both predictions use it, yet its incoming weights get **zero** gradient from this example. Is the program broken?

Keep two kinds of sharing separate. Within one observation a hidden value feeds both outputs. Across observations one weight serves every column. We will follow both sums, starting with an illustrative batch of three measurements. The targets use the same units on both axes.

## Build the prediction table

Use $B$ examples as columns. Let $n$ be the number of input features, $m$ the hidden width and $q$ the number of outputs. The first dense layer forms scores $Z=WX+b$. The next step keeps positive scores, $H=\max(0,Z)$ entry by entry. The second dense layer gives predictions $Y=UH+c$. We leave this last layer linear because either coordinate can be negative.

| Quantity | Shape | In this batch |
|---|---|---|
| Inputs $X$ | $n\times B$ | $2\times3$ |
| Hidden weights $W$, bias $b$ | $m\times n$, $m\times1$ | $3\times2$, $3\times1$ |
| Scores $Z$, activations $H$ | $m\times B$ | $3\times3$ |
| Output weights $U$, bias $c$ | $q\times m$, $q\times1$ | $2\times3$, $2\times1$ |
| Predictions $Y$, targets $T$ | $q\times B$ | $2\times3$ |

Each bias column is copied across the batch by [broadcasting](/lessons/arrays/). Start with these inputs, targets and fixed initial parameters.

$$
X=\begin{bmatrix}1&0&2\\0&1&1\end{bmatrix},\qquad
T=\begin{bmatrix}1&4.5&3\\-1&2&6\end{bmatrix}.
$$

$$
W=\begin{bmatrix}1&-1\\-1&2\\1&1\end{bmatrix},\quad
b=\begin{bmatrix}0.5\\-0.5\\-0.5\end{bmatrix},\quad
U=\begin{bmatrix}1&2&1\\-1&1&2\end{bmatrix},\quad
c=\begin{bmatrix}0\\0.5\end{bmatrix}.
$$

Try column three. Its first score is $1(2)-1(1)+0.5=1.5$. The next two are $-2+2-0.5=-0.5$ and $2+1-0.5=2.5$. Only the middle unit closes. Repeating the row-by-column products gives

$$
Z=\begin{bmatrix}1.5&-0.5&1.5\\-1.5&1.5&-0.5\\0.5&0.5&2.5\end{bmatrix},\quad
H=\begin{bmatrix}1.5&0&1.5\\0&1.5&0\\0.5&0.5&2.5\end{bmatrix}.
$$

The third prediction is $(1.5+0+2.5,-1.5+0+5+0.5)^\top=(4,4)^\top$. Subtract each target to get the signed errors $E$.

$$
Y=\begin{bmatrix}2&3.5&4\\0&3&4\end{bmatrix},\quad
E=Y-T=\begin{bmatrix}1&-1&1\\1&1&-2\end{bmatrix}.
$$

## Start at one scalar

Choose half the mean squared error over **all** $qB$ coordinates. Use $i$ for output, $j$ for hidden unit, $r$ for input feature and $k$ for example, counting from one.

$$
L=\frac{1}{2qB}\sum_{k=1}^{B}\sum_{i=1}^{q} E_{ik}^2
=\frac{1+1+1+1+1+4}{12}=0.75.
$$

Write $\bar A$ for the array of derivatives of $L$ with respect to entries of $A$. A change in $Y_{ik}$ changes only $E_{ik}$, with slope one. The local derivative of the square is $2E_{ik}$. The factor two cancels the half. Thus $D=\bar Y=E/(qB)=E/6$.

In the arithmetic below we display **six times** each gradient to keep the entries readable. Divide the displayed tables by six before applying an update. The scripts carry the true gradients throughout.

## Send two requests to each hidden unit

An output is $Y_{ik}=\sum_j U_{ij}H_{jk}+c_i$. Changing $U_{ij}$ affects output $i$ in every column with slope $H_{jk}$. Its bias has slope one in each column. The chain rule therefore gives

$$
\bar U_{ij}=\sum_k D_{ik}H_{jk},\qquad \bar c_i=\sum_k D_{ik}.
$$

The transpose in $DH^\top$ puts the example axes together so the product sums over $k$. For example $6\bar U_{13}=1(0.5)-1(0.5)+1(2.5)=2.5$. The full output gradients are

$$
6\bar U=EH^\top=\begin{bmatrix}3&-1.5&2.5\\-1.5&1.5&-4\end{bmatrix},\qquad
6\bar c=\begin{bmatrix}1\\0\end{bmatrix}.
$$

Now perturb a single hidden value $H_{jk}$. Only column $k$ changes, but every output $i$ in that column moves by $U_{ij}$ times the perturbation. The effect on the loss adds across those outputs.

$$
\bar H_{jk}=\sum_i U_{ij}D_{ik},\qquad
6\bar H=U^\top E=\begin{bmatrix}0&-2&3\\3&-1&0\\3&1&-3\end{bmatrix}.
$$

Here $U^\top$ is $m\times q$ and $D$ is $q\times B$. Transposing lets one hidden unit collect its full column of outgoing weights. For the first unit in the first example the contributions are $1(1)/6$ and $(-1)(1)/6$. Increasing its activation would improve the vertical coordinate as much as it harms the horizontal one to first order. This answers the opening puzzle.

## Separate cancellation from a closed gate

ReLU has local slope one at a positive score and zero at a negative score. We choose zero at the corner, which this batch avoids. Write $[Z>0]$ for the table of ones and zeros that records open gates. Multiplying matching entries, denoted by $\odot$, gives $G=\bar Z=\bar H\odot[Z>0]$.

$$
6G=
\begin{bmatrix}0&-2&3\\3&-1&0\\3&1&-3\end{bmatrix}
\odot
\begin{bmatrix}1&0&1\\0&1&0\\1&1&1\end{bmatrix}
=\begin{bmatrix}0&0&3\\0&-1&0\\3&1&-3\end{bmatrix}.
$$

Look along the first row. Column one has cancellation before the gate. Column two has a signal of $-2/6$ that the gate blocks. Column three passes $3/6$. Looking at the final zeros alone would hide the difference.

The scalar equation $Z_{jk}=\sum_r W_{jr}X_{rk}+b_j$ now gives all three remaining derivatives. Use slope $X_{rk}$ for a weight, one for a bias and $W_{jr}$ for an input.

$$
\bar W_{jr}=\sum_k G_{jk}X_{rk},\qquad
\bar b_j=\sum_k G_{jk},\qquad
\bar X_{rk}=\sum_j W_{jr}G_{jk}.
$$

For one example every hidden score gradient pairs with every feature. That makes an $m\times n$ outer product. Adding those tables over columns is exactly $GX^\top$. An input stays in its own example and receives contributions from all hidden units via $W^\top G$.

$$
6\bar W=\begin{bmatrix}6&3\\0&-1\\-3&-2\end{bmatrix},\quad
6\bar b=\begin{bmatrix}3\\-1\\1\end{bmatrix},\quad
6\bar X=\begin{bmatrix}3&2&0\\3&-1&-6\end{bmatrix}.
$$

For example, $6\bar W_{11}=0(1)+0(0)+3(2)=6$. Meanwhile $6\bar X_{13}=1(3)+(-1)(0)+1(-3)=0$. These are different questions. A change to a shared weight affects every use of that weight. A change to the first reading of example three reaches multiple units in that example. We keep the measured inputs fixed. In a deeper model $\bar X$ would be the incoming gradient for another layer.

## Check a weight independently

Add a small $s$ to $W_{11}$ alone. The first score row changes by $(s,0,2s)$. For $|s|<0.5$ the gates stay fixed. The first output error row becomes $(1+s,-1,1+2s)$ and the second becomes $(1-s,1,-2-2s)$ because the outgoing weights are $+1$ and $-1$.

The squared errors of column one add to $2+2s^2$, so their linear terms cancel. Column two still contributes 2. Column three contributes $(1+2s)^2+(-2-2s)^2=5+12s+8s^2$. Consequently

$$
L(s)=\frac{9+12s+10s^2}{12},\qquad
\frac{L(0.001)-L(-0.001)}{0.002}=1.
$$

That matches $\bar W_{11}$. For a training step, restore the original model and subtract $0.06$ times **each** parameter gradient simultaneously. The first hidden row becomes $(0.94,-1.03)$ and its bias becomes $0.47$. With all parameters updated the third prediction is approximately $(3.77615,4.4426)^\top$ and the batch loss is about $0.594008$. Some individual coordinates can get worse even as the average improves.

## Fit a large batch into small pieces

Suppose memory allows only two observations at a time. A **microbatch** is a piece of the batch processed before the optimizer takes a step. Split the three columns into groups of two and one. Let $L_A$ and $L_B$ be the local means using the same half-square convention. Group A contains four prediction entries and group B has two. Undo each mean to recover its total, add, then divide by six.

$$
L=\frac{4 L_A+2 L_B}{6},\qquad
\bar W=\frac{4}{6}\bar W_A+\frac{2}{6}\bar W_B.
$$

Here $\bar W_A$ and $\bar W_B$ are derivatives of the local objectives at the same weights. For $W_{11}$, group A gives zero. Group B gives $3(2)/2=3$ because its local divisor is two. The weighted result is $0(4/6)+3(2/6)=1$. Averaging the two means equally gives $1.5$, a 50% error.

This works because the loss separates into independent examples. Updating after the first group changes the function evaluated by the second. An operation that computes statistics across examples, such as [batch normalization](/lessons/normalization/) in training, can also change the forward values when you split the batch.

**Try the [batch gradient lab](/labs/23/).** Pick $W_{11}$ at the initial settings and locate the cancellation, the closed gate and the surviving contribution. Then select $W_{31}$. Predict the signs of its three contributions before reading them. Which way does an equal average of the two group means distort the result?

Check your reasoning against $6G_{3,:}=(3,1,-3)$ and the first input row $(1,0,2)$. Their entrywise products are $(3,0,-6)$. The middle term vanishes because the feature is zero even though its gate is open. Group means are $3/4$ and $-6/2$. Averaging them equally yields $-1.125$, more than twice the magnitude of the correct $-3/6=-0.5$.

## Reproduce and debug the update

1. In Pure Python, follow the loop over examples. `dh` starts at zero in every column. The parameter gradients survive across columns. Move the initialization of `dh` outside that loop as a debugging exercise and find the first incorrect hidden gradient.
2. In NumPy, compare `evaluate` with `accumulate`. Set `chunk_size` to 1, 2 and 3. Each should give a loss near 0.594008 after one step. Replace `fraction` with 0.5 for the two unequal pieces to reproduce the error above. Restore it before training.
3. Both framework scripts put examples in rows. PyTorch's `Linear` stores $W$ and computes $X^\top W^\top$ before adding a flat bias. The Keras `Dense` kernel **stores** $W^\top$. Transpose its kernel gradient back for comparison. Reshape each flat bias gradient to a column. The same rules apply to $U$ and $c$.
4. PyTorch resets accumulated gradients at each optimizer step. TensorFlow records each forward pass inside a fresh gradient tape. Both request the input derivative separately from the optimizer and check predictions after saving and reloading weights. They use double precision for the model. Small differences in stored learning rates can affect the last digits.

**Worked debugging exercise.** In the first column the hidden gradient is $(0,3,3)^\top/6$. If this leaks into column two, the correct $(-2,-1,1)^\top/6$ becomes $(-2,2,4)^\top/6$. Its second entry reverses sign and passes an open gate. The resulting weight update can point the wrong way even though all array shapes still match.

All four scripts use fixed initial weights and twenty gradient steps. The resulting training loss is about $0.08057$. The new input $(1,1)^\top$ produces approximately $(3.061,4.210)^\top$. We have no target for that input, so the prediction gives no evidence of accuracy on new positions. Next, study [how the choice of update changes training](/lessons/optimization/) while the derivatives stay the same.

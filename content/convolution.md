---
module: 10
order: 1
title: "A filter that moves across an image"
summary: "Find a vertical edge, count the work and send a loss back through overlapping windows."
prerequisites: ["backprop","matrices"]
objectives: ["Predict output size from the window geometry","Derive input, kernel and bias gradients","Route gradients through pooling"]
quiz: [{"question":"Two adjacent windows on [1, 3, 2] use weights [−1, 1]. Their output gradients are 2 and 5. What reaches the middle pixel?","options":["7","−3","3"],"answer":1,"hint":"The middle pixel is on opposite sides of the two windows.","explanation":"The first window contributes 2 × 1. The second gives 5 × (−1). Add both paths before updating anything."},{"question":"An 8 × 8 input has three channels. Four 3 × 3 filters each have one bias. How many parameters?","options":["112","36","108"],"answer":0,"hint":"A filter must cover every input channel.","explanation":"Each filter has 27 weights and a bias. Multiply by four. The same weights apply at every location."}]
---

## A test you can move

Suppose a scanner must find the margin of a printed page. In a grayscale image each pixel records brightness. A dark pixel alone tells us very little. A dark pixel **beside a bright one** tells us there may be an edge. On a row of brightnesses $x=[1,3,2]$, subtract left from right to get $[2,-1]$. The sign tells us which side was brighter.

A dense layer could learn that subtraction separately at every location. But if the paper shifts by one pixel, the test should move too. Reuse one small array of weights called a **kernel**. Its responses across the image form a **feature map**. Sliding without reversing the kernel is cross-correlation. Neural network libraries commonly call it convolution. Mathematical convolution flips the kernel first, which would reverse this edge detector's sign.

## From a strip to a picture

Take this two by three input and a two by two filter. Set its single offset $b$ to zero.

$$
X=\begin{bmatrix}1&3&2\\0&2&4\end{bmatrix},\quad
K=\begin{bmatrix}-1&1\\-1&1\end{bmatrix}
$$

At the first position multiply matching entries and sum. We get $-1+3-0+2=4$. Slide one column to get $-3+2-2+4=1$. The output has shape $1\times2$. A brightening in one row can cancel a darkening in another. This detector ignores some edges.

For an input width $W$, padding $P$ adds zeros on each side. A kernel of width $k$ sampled every $d$ pixels spans $r=1+d(k-1)$ pixels, counting the first pixel and then $k-1$ gaps. This spacing is **dilation**. We can move the left edge by at most $W+2P-r$ places. With **stride** $s$ we move in jumps of $s$. Count whole jumps and include the start.

$$
W_{\rm out}=1+\left\lfloor\frac{W+2P-r}{s}\right\rfloor
$$

Apply the same rule to height. The filter must fit and $s,d$ must be positive integers. Repeating a width-three layer twice at stride one lets an output depend on five original positions. This footprint is its receptive field.

For a color image, a filter has one slice per input channel. Add responses across those slices before adding the bias. With $C$ channels and $F$ square filters, store $F(Ck^2+1)$ numbers. Each output location costs about $FCk^2$ multiplications. PyTorch commonly puts channels before height and width, Keras commonly puts them last.

## Trace each route backward

Let the target be zero and use half the sum of squared outputs. The loss is $(4^2+1^2)/2=8.5$. Its two upstream derivatives are $4,1$. Each output added the same bias once, so its gradient is $4+1=5$.

A weight multiplies one input in each window. Its local derivative is that input. Multiply each patch by its upstream number and **add**, because changing one weight changes both outputs.

$$
\nabla_K L=4\begin{bmatrix}1&3\\0&2\end{bmatrix}
+1\begin{bmatrix}3&2\\2&4\end{bmatrix}
=\begin{bmatrix}7&14\\2&12\end{bmatrix}
$$

For an input pixel the local derivative is the weight. Place $4K$ over the first window and $1K$ over the second. The middle column receives $4-1=3$ in each row. The full input derivative is

$$
\nabla_X L=\begin{bmatrix}-4&3&1\\-4&3&1\end{bmatrix}.
$$

This scatter-and-add operation is the transpose of the linear map that extracted responses. A transposed convolution uses that idea. It cannot generally recover lost information.

## Keep the strongest response?

Max pooling takes a region and keeps only its maximum. On $[4,1]$ it returns 4. With arriving derivative 6, send $[6,0]$ back because changing the smaller value a little does nothing. At a tie the derivative is ambiguous, so record which position won. Average pooling returns 2.5 and sends $[3,3]$ back. Overlapping regions again require addition.

Change the middle pixel and check the result below. Replacing accumulation with assignment silently erases one contribution. Next compare a fixed local window with [attention](/lessons/attention/), which can form input-dependent connections between distant positions.

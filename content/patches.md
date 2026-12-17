---
module: 26
order: 1
title: "When an image becomes a sequence"
summary: "Reshape a picture into patches and trace an image classifier’s gradient back to pixels."
prerequisites: ["attention","convolution"]
objectives: ["Count patch tokens and parameters","Reverse the patch embedding map"]
quiz: [{"question":"Halving patch width and height on a fixed image changes the number of pairwise patch scores by what factor?","options":["4","8","16"],"answer":2,"hint":"Count tokens on both axes, then square their number.","explanation":"Twice as many patches in each direction gives four times the tokens. Every query compares to four times as many keys. Ignore extra special tokens."}]
---

## How can an attention model see pixels?

A text model works on a sequence of feature vectors. We can make each image pixel a vector, but comparing every pixel with every other pixel is expensive. Instead cut the image into equal, non-overlapping squares. A patch is one such square. Flatten its entries in a fixed order. Use the same learned map on every patch, just as a convolution uses the same filter at every location.

For a height $H$, width $W$, $C$ channels and square side $P$, assume both spatial dimensions divide exactly by $P$. The number of patches is $N=(H/P)(W/P)$. Each is a row of length $D=P^2 C$. Stack them into $X$ of shape $N\times D$. Multiply by $E$ of shape $D\times d$ to choose an embedding width $d$. Add one bias row $b$ and a table $S$ of $N$ position vectors.

$$
Z=XE+b+S.
$$

## Trace the top-left square

Use a four by four grayscale image containing integers 0 through 15 in row order. With $P=2$, the first patch is $[0,1,4,5]$. Simply taking four consecutive values would cross the wrong boundary. Use the first embedding column $[1,1,1,1]^T/4$ to measure the mean and the second $[-1,1,-1,1]^T$ to detect horizontal changes. Before adding positions and bias the first token is $[2.5,2]$. Four patches share eight weights and two biases.

Each attention head forms a four by four score table here. With side one we would have 16 tokens and 256 entries. Large patches save computation but can obscure small structures. Position information matters because without it, simply rearranging tokens rearranges attention outputs in the same way. Averaging those rows could then miss a spatial rearrangement entirely.

## Send a classification loss back

One classifier averages the contextual token rows and maps that mean to class logits. The derivative of a mean sends one fourth of its incoming signal to each of four rows. Follow [attention backward](/lessons/attention/) to get the matrix $G$ arriving at $Z$. The dense map gives

$$
\nabla_E L=X^TG,\qquad \nabla_X L=GE^T,\qquad \nabla_S L=G.
$$

The bias receives the row sum of $G$. For a first-row derivative $[4,1]$, the four pixel derivatives are $[1,1,1,1]+[-1,1,-1,1]=[0,2,0,2]$. Undo the original patch order to return them to their spatial positions. Overlapping extraction would require accumulating repeated contributions.

Compare the shared patch projection with a convolution of kernel size and stride $P$. They perform the same local linear operation after matching layouts. The subsequent global communication differs. Read the [Vision Transformer paper](https://arxiv.org/abs/2010.11929) with the number of pretraining examples in mind.

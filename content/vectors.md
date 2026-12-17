---
title: "Vectors, dot products and outer products"
module: 3
order: 1
summary: "Distinguish three multiplications by asking which pieces of information should survive."
objectives: ["Interpret scalar, vector and tensor shapes","Compute a dot product and explain why an outer product keeps every pair"]
prerequisites: ["arrays"]
quiz: [{"question":"Two column vectors have lengths 3 and 4. Which product can be formed directly?","options":["A scalar dot product","An outer product with 12 entries","An element-wise product with four entries"],"answer":1,"hint":"Pair every entry of the first with every entry of the second.","explanation":"A dot product and ordinary element-wise product require matching lengths. An outer product keeps three rows of four pairs."},{"question":"The price vector is [2, 1]. Which change leaves its dot product with a trip unchanged?","options":["[1, −1]","[−2, 1]","[1, −2]"],"answer":2,"hint":"The change in time is twice the distance change plus the stop change.","explanation":"Adding one kilometre costs two minutes and removing two stops saves two. The other changes cost one or save three minutes."}]
---

## What should the result remember?

A single number such as 4 minutes is a **scalar**. We often need several numbers in a fixed order. A **vector** can represent these as coordinates. For a trip with 3 kilometres and 2 stops, use the column $x$ below. The matching price column $w$ records 2 minutes per kilometre and 1 minute per stop.

$$
x=\begin{bmatrix}3\\2\end{bmatrix},\qquad
w=\begin{bmatrix}2\\1\end{bmatrix}
$$

Both columns have shape $2\times 1$. A **matrix** is a rectangular table. In deep learning we also speak of a **tensor**, an array with any number of axes. A batch of 5 photographs with 20 rows, 30 columns and 3 colour channels can occupy a tensor shaped $(5,20,30,3)$. The order of the axes is part of its meaning.

Adding another trip $[1,4]^\top$ gives $[4,6]^\top$. We add distances to distances and stops to stops. The symbol $\top$ transposes the displayed row into a column. Multiplying $x$ by the scalar 2 doubles every entry, giving two copies of the journey combined.

## Keep positions, add positions or pair everything

**Element-wise multiplication** preserves individual contributions. For this trip it shows where time goes.

$$
w\odot x=\begin{bmatrix}2\cdot3\\1\cdot2\end{bmatrix}
=\begin{bmatrix}6\\2\end{bmatrix}
$$

**Dot product** adds those contributions. This is a useful score when different features influence one answer. We write the first column as a row so that matching positions meet in a row-times-column product.

$$
w^\top x=\sum_{j=1}^2 w_j x_j=2\cdot3+1\cdot2=8
$$

The index $j$ selects a coordinate. The sum removes the feature index, a simple **contraction**. For two column arrays in NumPy the result of `w.T @ x` has shape $(1,1)$ and holds one scalar.

**Outer product** preserves every combination. Imagine two departments charge rates 2 and 1 per identical item and two customers order 3 and 2 items. We want four separate bills. In this new setting every pairing makes sense.

$$
wx^\top=
\begin{bmatrix}2\cdot3&2\cdot2\\1\cdot3&1\cdot2\end{bmatrix}
=\begin{bmatrix}6&4\\3&2\end{bmatrix}
$$

A column of length $m$ times a row of length $n$ makes an $m\times n$ table. Later a network will need one change for every combination of output and input. Keeping both indices makes an outer product exactly the right shape.

## Read the loop

The accompanying function checks lengths before pairing the entries. Python's `zip` supplies matching pairs but normally stops when the shorter input ends. Without the check, one missing price might silently drop the last feature. The nested comprehension for the outer product builds one row per rate and one entry per customer.

Test the dot product after swapping the two trip entries. You get $2\cdot2+1\cdot3=7$. Correct shapes cannot detect a mislabeled column. Store the feature order beside the learned prices.

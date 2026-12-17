---
title: "A matrix is a collection of rules"
module: 3
order: 2
summary: "Predict two quantities for three trips and explain every dimension of the calculation."
objectives: ["Calculate a matrix product and its transpose","Recognize a linear transformation and the information it discards"]
prerequisites: ["vectors"]
quiz: [{"question":"A 4 × 3 matrix acts on five examples stored as columns of length 3. What is the output shape?","options":["5 × 4","4 × 5","3 × 3"],"answer":1,"hint":"Each rule produces one answer per example.","explanation":"Four rows of rules by five columns of examples gives 4 × 5. The three matching features are summed away."},{"question":"What happens to the output if both columns of W are identical and input [1, 0] becomes [0, 1]?","options":["The output stays the same","The output doubles","It becomes zero"],"answer":0,"hint":"Evaluate the transformation on the two basis vectors.","explanation":"Each input picks out a single column. Identical columns produce identical outputs. There is no way to tell the inputs apart from that output."}]
---

## Two predictions from the same trip

Time and price can both depend on kilometres and stops. Stack one set of weights per prediction. Let the first row measure minutes and the second measure coin cost. Column 1 always refers to distance and column 2 to stops.

$$
W=\begin{bmatrix}2&1\\3&2\end{bmatrix},\quad
Wx=\begin{bmatrix}2\cdot3+1\cdot2\\3\cdot3+2\cdot2\end{bmatrix}
=\begin{bmatrix}8\\13\end{bmatrix}
$$

A matrix-vector product takes a dot product with each row. There is another reading. For each kilometre we get the first column of $W$, for each stop the second. Three copies of $[2,3]^\top$ plus two copies of $[1,2]^\top$ also give $[8,13]^\top$.

## Change the input, predict the change

The unit inputs $e_1=[1,0]^\top$ and $e_2=[0,1]^\top$ are **basis vectors**. Any pair of coordinates can be built uniquely by scaling and adding them. The set of real pairs with these operations forms a **vector space**. We allow negative coordinates here to describe changes as well as trips.

The action of $W$ on the basis tells us what it does to every input. Because each output is a sum of weighted entries, doubling the input doubles the result and combining two inputs adds their outputs. A rule preserving scalar multiplication and addition is a **linear transformation**. Adding a fixed fee $b$ gives the **affine** rule $Wx+b$. It moves the zero input to $b$.

## Batch the work

Arrange three trips as columns in $X$. Each result has one rule index and one trip index.

$$
WX=
\begin{bmatrix}2&1\\3&2\end{bmatrix}
\begin{bmatrix}3&1&4\\2&0&1\end{bmatrix}
=\begin{bmatrix}8&2&9\\13&3&14\end{bmatrix}
$$

To find entry $(2,3)$, take row 2 and column 3. Their dot product is $3\cdot4+2\cdot1=14$. Generally $W$ has shape $(m,n)$, $X$ has shape $(n,B)$ and $WX$ has shape $(m,B)$. Here $m$ counts outputs, $n$ features and $B$ examples. The $n$ entries pair and sum.

Some code stores examples in rows. Transposing the answer gives $(WX)^\top=X^\top W^\top$. Reading the same dot products with inputs first reverses the order. In NumPy, `@` computes a matrix product while `*` multiplies corresponding entries using broadcasting. Testing on square arrays alone can hide a mix-up.

## Can the input be recovered?

The **identity matrix** has ones down its main diagonal and zeros elsewhere. Multiplication by it preserves every coordinate. An **inverse** $W^{-1}$ undoes $W$, so $W^{-1}W=I$. For our example, subtracting the price from twice the time recovers distance. Taking twice the price minus three times the time recovers stops.

$$
W^{-1}=\begin{bmatrix}2&-1\\-3&2\end{bmatrix},\qquad
W^{-1}\begin{bmatrix}8\\13\end{bmatrix}=\begin{bmatrix}3\\2\end{bmatrix}
$$

Replace the second row of $W$ by $[4,2]$. Price is now twice time. The two rows are **linearly dependent**, meaning one is a combination of the others. The number of independent rows, the **rank**, drops from two to one. The inputs $[1,0]^\top$ and $[0,2]^\top$ both map to $[2,4]^\top$. No inverse can recover which one we used.

For a two-by-two matrix with rows $[a,b]$ and $[c,d]$, the **determinant** $ad-bc$ measures signed area scaling. Our original sends a unit square to a parallelogram of area $2\cdot2-1\cdot3=1$. The revised rule gives zero, collapsing the square onto a line. To recover an input in code, `np.linalg.solve` solves the equations directly.

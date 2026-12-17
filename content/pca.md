---
title: "Find a useful axis with PCA"
module: 3
order: 4
summary: "Choose a one-number description of two measurements and reconstruct the patterns it preserves."
objectives: ["Explain eigenvectors and singular values geometrically","Derive a principal direction by maximizing retained squared length","Check a low-rank reconstruction"]
prerequisites: ["geometry"]
quiz: [{"question":"A centered table has singular values 6 and 2. What fraction of squared variation lies along the first principal direction?","options":["75%","90%","One third"],"answer":1,"hint":"Square the singular values before forming the ratio.","explanation":"The first axis retains 36 of 40 squared units. Dividing 6 by 8 forgets the square, while 2 over 6 compares values directly."},{"question":"A library returns the negative of your first principal direction. What changes if you recompute the scores and reconstruct?","options":["The reconstruction flips","The reconstruction doubles","The scores change sign but the reconstruction agrees"],"answer":2,"hint":"Use the direction twice, once for projection and once for decoding.","explanation":"Negating the axis negates each score. Multiplying the negated score by the negated axis cancels both signs. This leaves the reconstructed point unchanged."}]
---

## Compress two readings into one

A sensor package records two measurements each minute. Storage allows just one number per minute. We could keep the first measurement and discard the second. But if both rise and fall together, a single well-chosen direction can retain most of the structure.

Use four invented readings $[7,7]$, $[3,3]$, $[6,4]$ and $[4,6]$. The average of each column is 5. Save that pair once, then subtract it from each reading. The centered data table $A$ has four example rows and two feature columns.

$$
A=\begin{bmatrix}2&2\\-2&-2\\1&-1\\-1&1\end{bmatrix}
$$

Centering lets us spend our one number on deviations around the typical reading. Otherwise a large common offset might dominate our choice of direction.

## Measure what a projection saves

Choose a unit vector $v$ of shape $(2,1)$. A centered reading represented as a column $a$ gets a scalar score $v^\top a$. The reconstruction is $v(v^\top a)$. Its residual is perpendicular to $v$. The Pythagorean theorem splits the original squared length into retained squared length and squared error.

$$
\|a\|^2=(v^\top a)^2+\|a-v(v^\top a)\|^2
$$

The left side is fixed. Maximizing retained squared length minimizes the reconstruction error. Stacking all scores in a single column gives $Av$. The total retained squared length is

$$
(Av)^\top(Av)=v^\top A^\top A v,\qquad
A^\top A=\begin{bmatrix}10&6\\6&10\end{bmatrix}.
$$

Each diagonal entry adds the squares of one column, $4+4+1+1=10$. The off-diagonal adds matching products, $4+4-1-1=6$. Keeping the first coordinate alone would retain 10 of the 20 squared units.

## Look for directions that survive the transformation

An **eigenvector** of a square matrix $M$ is a nonzero vector $v$ satisfying $Mv=\lambda v$. The scalar $\lambda$ is its **eigenvalue**. The output stays on the same line or becomes zero. Try the common direction and the difference direction for $M=A^\top A$.

$$
v_1=\frac{1}{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix},\qquad
v_2=\frac{1}{\sqrt2}\begin{bmatrix}1\\-1\end{bmatrix}
$$

Multiplying gives $Mv_1=16v_1$ because $10+6=16$. The second gives $Mv_2=4v_2$ because $10-6=4$. These perpendicular vectors have unit length. Every unit direction here can be written as $v=s v_1+t v_2$ with $s^2+t^2=1$. Substituting into the retained length and using orthogonality eliminates both cross terms.

$$
v^\top M v=16s^2+4t^2=16-12t^2
$$

The best value, 16, occurs at $t=0$. The first direction retains $16/20=80$ percent of the squared variation. **Principal component analysis**, or PCA, uses this idea to choose perpendicular directions in order of decreasing retained variation.

## Reconstruct a minute

The four scores on $v_1$ are $2\sqrt2,-2\sqrt2,0,0$. Multiplying the first score by $v_1$ returns $[2,2]^\top$ exactly. Add back the saved mean to recover $[7,7]^\top$. Both final readings reconstruct as $[5,5]^\top$. The lost squared lengths are 2 and 2. We lost precisely the sensor disagreements, which could be what an anomaly detector needs most.

## Compute the axes without building a square matrix

The **singular value decomposition** (SVD) factors a real $n\times d$ data table as $A=U\Sigma V^\top$. In the reduced form, $k=\min(n,d)$, $U$ has shape $(n,k)$, $\Sigma$ has shape $(k,k)$ and $V$ has shape $(d,k)$. The columns of $U$ and $V$ are perpendicular unit directions. The diagonal of $\Sigma$ lists nonnegative stretching factors called singular values.

Multiplying $A^\top A$ cancels $U^\top U=I$, leaving $V\Sigma^2V^\top$. Thus the columns of $V$ supply principal directions and the squared singular values give their retained squared lengths. In this example the singular values are 4 and 2. [NumPy's SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) returns the singular values as a list and the final factor already transposed.

Fit the mean and axes on training data only. A new reading must use those same quantities. If one feature uses much larger units, consider rescaling it before fitting. With tied singular values, many different choices of axes can preserve the same variation. Compare reconstructions as well as directions.

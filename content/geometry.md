---
title: "Distance, direction and projection"
module: 3
order: 3
summary: "Choose a measure of similarity and recover the part of a vector pointing along another."
objectives: ["Compute length, Euclidean distance and cosine similarity","Derive a projection by requiring a perpendicular residual"]
prerequisites: ["matrices"]
quiz: [{"question":"Which point lies in the same direction as (3, 4) but is five units away?","options":["(6, 8)","(−3, −4)","(4, 3)"],"answer":0,"hint":"Subtract (3, 4) and measure the length of the difference.","explanation":"Doubling preserves direction. The difference (3, 4) has length five. Negating reverses direction, while swapping changes the angle."},{"question":"Project (4, 2) onto the line through (1, 1). What is the projection?","options":["(6, 6)","(3, 3)","(1, −1)"],"answer":1,"hint":"Divide the dot product by the squared length of the direction.","explanation":"The coefficient is 6 divided by 2. The residual (1, −1) is perpendicular. Using (6, 6) skips division by the squared length."}]
---

## Similar according to which question?

Three readers borrow books in two categories. A borrows $[3,4]$, B borrows $[6,8]$, and C borrows $[4,3]$. For stocking shelves, C resembles A in absolute demand. For recommending a category, B shares A's exact proportions. A search system needs a definition of “close” that fits its job.

## Measure length and separation

Draw A as an arrow from the origin, moving three units right and four up. The two movements are perpendicular. By the Pythagorean theorem the squared diagonal length is the sum of their squares. Taking the positive square root recovers length, called the **Euclidean norm**.

$$
\|a\|_2=\sqrt{a^\top a}=\sqrt{3^2+4^2}=5
$$

Subtracting two positions gives the arrow between them. Its length is their **Euclidean distance**. From A to B the difference is $[3,4]$ with length 5. From A to C the difference is $[1,-1]$ with length $\sqrt 2$, about 1.41. C wins this test.

## Remove the effect of length

Divide each nonzero vector by its norm to give it length one. The dot product of these **unit vectors** is cosine similarity. It measures directional agreement on a scale from −1 for opposites to 1 for matching directions. Zero means perpendicular, also called **orthogonal**.

$$
\cos(a,b)=\frac{a^\top b}{\|a\|_2\|b\|_2}
=\frac{3\cdot6+4\cdot8}{5\cdot10}=1
$$

For A and C, $24/25=0.96$. The order reverses. A reader with no loans has no direction. Return “insufficient data” or choose a fallback explicitly before dividing by zero. Raw features measured in very different units can distort both scores.

## Find the closest point on a line

Imagine storing just one number per reader. Keep the part along a chosen nonzero direction $u$. A point on that line has the form $ku$, where $k$ is an unknown scalar. At the closest point the remaining arrow $a-ku$ must be perpendicular to the line. Otherwise moving along the line could remove some of the remaining length.

$$
u^\top(a-ku)=0
\quad\Rightarrow\quad u^\top a=k(u^\top u)
\quad\Rightarrow\quad k=\frac{u^\top a}{u^\top u}
$$

Take $u=[1,1]^\top$. Then $k=(3+4)/2=3.5$. The **projection** is $[3.5,3.5]^\top$ and the discarded residual is $[-0.5,0.5]^\top$. Its dot product with $u$ is zero. The projection has preserved the average count and lost which category won.

When visualizing learned word vectors on a page, we choose only two directions to retain. Two points that coincide in the picture may still differ strongly along a discarded direction. Check neighbors in the original space before drawing conclusions.

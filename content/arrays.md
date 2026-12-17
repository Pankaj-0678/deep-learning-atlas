---
title: "Reading shapes and broadcasting"
module: 2
order: 2
summary: "Give every axis a meaning and catch a silent all-pairs calculation."
objectives: ["Index a batch and preserve its axes","Predict broadcasting results and handle limited precision"]
prerequisites: ["python"]
quiz: [{"question":"Adding arrays shaped (3, 1) and (2,) produces which shape?","options":["(3, 2)","(3,)","(2, 3)"],"answer":0,"hint":"Align axes at their right ends.","explanation":"The second array behaves like (1, 2). The first axis grows to 3 and the last to 2. Neither axis is summed or swapped."},{"question":"A prediction has shape (5, 1) and labels have shape (5,). Which subtraction keeps one error per sample in a column?","options":["prediction - labels","prediction - labels.reshape(5, 1)","prediction - labels.reshape(1, 5)"],"answer":1,"hint":"Draw the last axis of both operands.","explanation":"A trailing 5 pairs each prediction with all labels in the first and third cases. Two matching columns give (5, 1)."}]
---

## From rides to rectangular tables

For each trip, record distance and the number of stops. Take three trips together as a **batch**. An array is a collection with numbered directions called axes. In our table, moving down axis 0 changes the trip. Moving across axis 1 changes the feature. Its **shape** is `(3, 2)`, counting the entries along those axes in order.

| Trip index | Kilometres | Stops |
| --- | --- | --- |
| 0 | 1 | 2 |
| 1 | 3 | 0 |
| 2 | 4 | 1 |

NumPy is a library for calculations on arrays. Install it locally with `python -m pip install numpy`. The instruction `import numpy as np` makes its operations available under the short name `np`. In the example, `np.array` turns nested lists into a rectangular array. A decimal point requests floating-point values.

`x[1, 0]` selects 3. The colon in `x[:, 0]` takes all rows and selects the first column as a one-dimensional array shaped `(3,)`. A slice such as `0:1` keeps positions starting at 0 and ending before 1. Thus `x[:, 0:1]` preserves the feature axis and gives `(3, 1)`.

## Apply one rule to every row

Suppose each kilometre costs two minutes and each stop one. We want to multiply each column by a different price. In `x * prices`, NumPy compares dimensions from the right. Two sizes must match or one must be 1. Missing leading dimensions count as 1. The smaller array behaves as if repeated along the expanding directions. This is **broadcasting**.

$$
\begin{bmatrix}1&2\\3&0\\4&1\end{bmatrix}
\odot
\begin{bmatrix}2&1\\2&1\\2&1\end{bmatrix}
=
\begin{bmatrix}2&2\\6&0\\8&1\end{bmatrix}
$$

The circled dot multiplies corresponding positions. Calling `sum(axis=1)` collapses the feature direction, giving trip totals 4, 6 and 9. With `keepdims=True` the result is still a column. Expressing many calculations in one array operation is **vectorization**. NumPy handles the repetition internally.

## A bug that produces nine answers

Subtract a flat target array `[4, 7, 8]` from that column. The shapes `(3, 1)` and `(3,)` expand to `(3, 3)`. The first row becomes $[4-4,4-7,4-8]=[0,-3,-4]$. We compared the first prediction with every trip. Reshape the targets to `(3, 1)` before subtracting. The true differences are 0, −1 and 1.

Reshaping keeps the element count. A transpose, written `x.T`, exchanges rows and columns of a table. Both `x.reshape(2, 3)` and `x.T` have shape `(2, 3)`. The first starts with $[1,2,3]$, the second with $[1,3,4]$. Check a known value as well as the shape.

## Why decimal tests can fail

Computers commonly store fractions as a finite sequence of binary digits. Even 0.1 requires an infinite expansion in base two. A check like `0.1 + 0.2 == 0.3` can therefore fail. Use a tolerance appropriate to the problem, for example `np.isclose` for these two numbers. Large unexpected errors deserve investigation even if the code runs.

Read [NumPy's broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html) and [Python's account of floating point](https://docs.python.org/3/tutorial/floatingpoint.html) for further examples.

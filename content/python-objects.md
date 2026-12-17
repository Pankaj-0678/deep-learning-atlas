---
title: "Objects, iterators and recursion"
module: 2
order: 3
summary: "Design a reusable measuring instrument for a stream of batches, then use a recursive function to walk a tree."
objectives: ["Keep separate state in Python objects","Handle uneven batches and exhausted iterators","Identify the stopping case in recursion"]
prerequisites: ["arrays"]
quiz: [{"question":"A batch of four records has mean error 1. A final batch of one has error 6. What is the mean across all records?","options":["3.5","2","1.4"],"answer":1,"hint":"Reconstruct totals before combining averages.","explanation":"Four errors averaging one contribute four. The last adds six. Divide ten by five. Averaging the two means would give the small batch too much weight."},{"question":"An iterator over three batches has already supplied one batch. How many batches does a loop over the same iterator receive?","options":["Three","Zero","Two"],"answer":2,"hint":"An iterator remembers its current place.","explanation":"The first batch is already consumed. A new call to the generator function would start a fresh three-batch pass."},{"question":"Why does a recursive tree walk need a leaf case?","options":["To return an answer without making more recursive calls","To reorder the leaves","To update the training weights"],"answer":0,"hint":"Imagine the smallest possible input.","explanation":"A single number needs no further traversal. Recursive calls on the same input could continue until Python exceeds its recursion limit. Ordering and weight updates are unrelated."}]
---

## A running measurement that remembers

Our courier program now receives batches throughout the day. We want to know the average absolute error so far. Keeping every receipt is unnecessary. Each new measurement changes only two quantities, the total error and the count.

A **class** is a recipe for making objects that group state with operations. In the example below `RunningMean` is the class. Calling `RunningMean()` creates an **instance**, one particular running measurement. Python runs the special function `__init__` to set up that instance. The name `self` refers to the instance being used.

Read `self.total = 0.0` as “store a number named total on this object.” The dot selects a value or operation belonging to the object. An operation attached to an object is called a **method**. When we call `train.add(3)`, Python supplies `train` as `self` and 3 as `value`. The method increases the total by three and the count by one.

Make a second object `validation = RunningMean()`. It has its own total and count. If we used `validation = train` instead, both names would refer to the same object. Adding a validation error would then contaminate the training statistic. The same problem occurs when storing a model checkpoint without copying its weights.

## Handle an incomplete batch

Take five absolute errors, $[1,0,2,1,6]$. Split them into groups of two. A list slice `errors[2:4]` takes indices 2 and 3, giving $[2,1]$. Slicing beyond the end stops at the final item. The last batch contains just 6.

| Batch | New errors | Running total | Count | Running mean |
| --- | --- | --- | --- | --- |
| First | 1, 0 | 1 | 2 | 0.5 |
| Second | 2, 1 | 4 | 4 | 1 |
| Last | 6 | 10 | 5 | 2 |

Averaging the batch means gives $(0.5+1.5+6)/3=2.67$ approximately. This lets the last record count twice as much as each earlier one. Add individual errors or weight each batch mean by the batch size. The script raises a `ValueError`, a message reporting an invalid value, when someone requests an average before adding any data.

## Produce batches on demand

The `range(0, len(rows), width)` operation supplies starting positions from zero, moving by the batch width and stopping before the length. For five records and width two the starts are 0, 2 and 4.

A function containing `yield` creates a **generator** when called. Each `yield` hands one item to its caller and pauses the function. On the next request it resumes just after the pause. A generator is an **iterator**, an object that remembers which item to supply next. Calling `next(stream)` retrieves the first batch. A loop over `stream` then retrieves only the remaining batches.

This matters during training. One pass over all examples is called an epoch. If the next epoch sees zero examples, check whether the code reused an exhausted iterator. Create a fresh generator inside the epoch loop. The underlying list can be reused.

## Follow a tree of calculations

Suppose a report contains nested groups of errors, `[[1, 0], [2, [1, 6]]]`. We can sum a group by summing each smaller part. A function calling itself on smaller inputs is **recursion**.

1. If a part is a number, return that number immediately. This **base case** ends the descent.
2. If a part is a list, call the function on every item and add the results.

The inner group $[1,6]$ gives 7. The group $[2,[1,6]]$ gives 9. The first group gives 1, so the root gives 10. Python's `isinstance(part, list)` asks whether the value is a list. An empty list sums to zero.

This works for a finite tree. A list containing itself would never reach a smaller problem along that path. Very deep trees can also exceed Python's recursion limit. When we build a graph of neural-network operations, several operations can share one input. We will remember which objects have already been visited so that we process a shared calculation just once.

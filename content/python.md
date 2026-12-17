---
title: "Your first prediction in Python"
module: 2
order: 1
summary: "Turn a handwritten delivery rule into a program, one instruction at a time."
objectives: ["Trace values through a loop and a function","Debug data types, indexing and a misplaced return"]
prerequisites: ["generalization"]
quiz: [{"question":"What does [2, 4, 7][1] select?","options":["2","4","7"],"answer":1,"hint":"Index 0 is the first entry.","explanation":"The three positions have indices 0, 1 and 2. The [1] selects the middle value."},{"question":"Moving return total inside the loop yields 1 for gaps [1, 0, 0, 1]. Why?","options":["The loop skips zeros","The list is sorted","The function exits after its first addition"],"answer":2,"hint":"Trace just the first trip.","explanation":"Returning ends a function. Sorting would preserve the total and even skipping zeros would still count both ones."}]
---

## A name for a value

Python reads instructions from top to bottom. Enter `distance = 3` in a Python session. The equals sign assigns the value on the right to the name on the left. We call this name a **variable** because we can give it another value later. Next try `minutes = 2 * distance`. The star multiplies. Run `print(minutes)` to display 6. Changing `distance` afterwards leaves `minutes` at 6 until you run the multiplication again.

A value has a **type** that determines what operations mean. The integer `3` counts whole units, the floating-point number `3.5` allows a fraction, the string `"3"` stores text, and a Boolean is either `True` or `False`. Try `2 * "3"`. Multiplying text repeats it, giving `"33"`. When reading text from a file, `float("3")` converts it to a number.

## One instruction for many rides

Square brackets enclose an ordered **list**. For `rides = [1, 2, 3, 4]`, `rides[0]` gives 1 and `rides[-1]` gives 4. Index 4 would be beyond the end. A **dictionary** uses names or other keys. In `ride = {"km": 1, "minutes": 3}`, `ride["km"]` retrieves 1.

Open the code below. A line beginning with `def` defines a reusable **function**. Parentheses list its inputs. The indented lines are the instructions Python runs when we call it. The first function packs a multiplication into a single operation. Its `return` hands the resulting number to the caller.

In `error` we start with a running total of zero. A `for` loop takes one pair of numbers from the list each time. The two names before `in` unpack that pair in order. The first pair supplies distance 1 and actual time 3.

| Distance | Prediction at rate 2 | Absolute gap | Total after adding |
| --- | --- | --- | --- |
| 1 | 2 | 1 | 1 |
| 2 | 4 | 0 | 1 |
| 3 | 6 | 0 | 1 |
| 4 | 8 | 1 | 2 |

The expression `abs(guess - actual)` gives the size of the gap. The update `total += gap` means `total = total + gap`. Moving the initialization inside the loop would forget earlier rides. The final return aligns with the loop header, so it runs once after all four additions.

## Make a decision

The comparison `score < best` produces a Boolean. An `if` runs its indented block only when that Boolean is true. The program begins with rate 1 and total error 10. Rate 2 lowers the total to 2, so we remember it. Rate 3 scores 10 and we keep rate 2. Using `<=` would change the tie rule.

The last list uses a **comprehension**. Read it as “make one prediction for each distance in this list.” To debug a different answer, print the current pair, guess and running total inside the loop. Look for the first row that disagrees with the table. This often tells you more than the final error.

Try adding a fifth ride of 5 km in 5 minutes. Recompute the scores by adding 0, 5 and 10 respectively. The winning rate still scores lowest, with total error 7. For more practice, see [Python's control flow tutorial](https://docs.python.org/3/tutorial/controlflow.html).

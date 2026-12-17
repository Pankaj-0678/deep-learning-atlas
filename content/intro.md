---
title: "How machines learn from examples"
module: 1
order: 1
summary: "Teach a bike courier to predict delivery times, starting with a pencil and four receipts."
objectives: ["Identify features, labels and parameters","Choose a prediction task and decide what feedback a learner could receive"]
prerequisites: []
quiz: [{"question":"Which input could a courier use to predict arrival before leaving?","options":["Actual journey duration","Distance on the planned route","Number of delays observed during delivery"],"answer":1,"hint":"Imagine filling in the form before the ride.","explanation":"The planned distance is available. Duration is the answer itself and observed delays are future information."},{"question":"For the four rides, how many predictions miss by any amount under the two-minute rule?","options":["Two","Three","Four"],"answer":0,"hint":"Multiply each distance by two. Count mismatches, regardless of size.","explanation":"The predictions are 2, 4, 6 and 8. The first and last miss by one minute each. Counting only late arrivals would miss the early one."}]
---

## Could you write down the rule?

A courier shop wants to tell customers when their parcels will arrive. If every bike moved exactly one kilometre every three minutes and never stopped, you could write down the instructions yourself. Multiply the distance by three. Add the result to the departure time. A **program** is a sequence of instructions a computer can follow.

Now add hills, rain and traffic. You might write exceptions for each street. How much time should you add for a hill in the rain? Even the shop's most experienced rider hesitates. Start by asking a different question. Which of several simple rules would have worked best on the shop's old receipts?

Here are four invented deliveries. Each row is one **example**.

| Distance in kilometres | Actual minutes |
| --- | --- |
| 1 | 3 |
| 2 | 4 |
| 3 | 6 |
| 4 | 7 |

Distance is a **feature**, a piece of information available for making a prediction. The recorded duration is a **label**, the answer we want to predict. This small collection of examples is our **dataset**.

## Fit a rule by hand

Our **model** is a rule with an adjustable number. Call that number $w$, the minutes per kilometre. Call the distance $x$. Writing the two letters together means multiplication.

$$
\hat y = wx
$$

Read $\hat y$ as “y hat”, our guess for the actual time $y$. At two minutes per kilometre the three-kilometre prediction is $2\times 3=6$. To judge the whole rule, find the distance in minutes between each guess and its answer. Count a minute early and a minute late equally. Add these gaps to make a **loss**, a score we want to make small.

| Choice of $w$ | Guesses | Gaps | Total loss |
| --- | --- | --- | --- |
| 1 | 1, 2, 3, 4 | 2, 2, 3, 3 | 10 |
| 2 | 2, 4, 6, 8 | 1, 0, 0, 1 | 2 |
| 3 | 3, 6, 9, 12 | 0, 2, 3, 5 | 10 |

Two wins this comparison. We chose the form of the rule and how to score it. The examples determined which adjustable value, or **parameter**, to use. That selection process is **training**. Using the chosen rule to estimate ten minutes for a new five-kilometre ride is **inference**.

What did we leave out? A rider may spend time finding a parcel before setting off. Our rule predicts zero minutes at zero distance. A future model could learn a separate starting time.

## What counts as intelligence?

In computing we often define intelligence through a capability we can test, such as planning a route, recognizing a street name or predicting an arrival. **Artificial intelligence** is the broad field of building systems with such capabilities. A route planner might follow rules people wrote. **Machine learning** covers systems that improve a task using experience, as our receipt comparison did.

What if we had a street photograph instead of a measured distance? One set of adjustable calculations could detect edges, another could combine edges into signs, and another could read the signs. A **neural network** connects many adjustable calculations. **Deep learning** trains networks with multiple stages, called layers, that can learn useful intermediate descriptions. We will build these stages from simple arithmetic.

## Choose the question and the feedback

Predict a number of minutes and you have **regression**. Choose a category such as “on time” or “late” and you have **classification**. Both can use **supervised learning**, where examples come with desired answers.

Other types of feedback change what the computer can learn.

- **Unsupervised learning** looks for structure without supplied answers. Grouping destinations by proximity is **clustering**. The resulting groups might ignore a river that keeps two streets far apart by road.
- **Self-supervised learning** makes targets from the data itself. Hide the final stop in each route and try to predict it from earlier stops.
- **Reinforcement learning** lets decisions influence what happens next. A dispatch policy chooses a rider and receives a reward for on-time delivery. A choice now may leave no rider available for a later order.
- **Generative modeling** aims to produce new examples with patterns like those in the data. A system might generate plausible sets of orders for a practice shift. This describes the goal. Self-supervised prediction can help achieve it.

## Put your rule at risk

Imagine tomorrow's four-kilometre trip takes fifteen minutes. Our chosen rule misses by seven minutes. One bad trip could be unusual, or we might have used only quiet morning rides to predict rush hour. To distinguish these possibilities we need evidence we kept out of training.

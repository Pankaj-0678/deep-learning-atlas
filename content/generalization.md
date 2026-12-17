---
title: "How to test a prediction fairly"
module: 1
order: 2
summary: "Separate the examples used to fit a rule from the examples that judge it."
objectives: ["Design training, validation and test splits","Calculate mean absolute error and recognize leakage"]
prerequisites: ["intro"]
quiz: [{"question":"A rider uploads three copies of each receipt. How should you split them?","options":["Assign each copy at random","Keep all copies of a ride together, ideally deduplicating first","Put one copy in each split"],"answer":1,"hint":"What counts as a genuinely new delivery?","explanation":"Random assignment can leak a duplicate into testing. Triplicating it guarantees overlap. Identify independent rides before allocating them."},{"question":"Two validation rides have errors of −4 and +2 minutes. What is the mean absolute error?","options":["−1 minute","6 minutes","3 minutes"],"answer":2,"hint":"Take magnitudes before averaging.","explanation":"Four plus two gives six minutes in total. Divide by two rides to get three. Signed errors can cancel."}]
---

## Memorizing the receipts

A lookup table that stores every receipt could score perfectly on the four old rides. Give it a distance of 2.5 kilometres and it has no entry. **Generalization** means performing well on new examples drawn from the situation we care about.

Start by describing a future decision. If we predict next week's deliveries at this shop, use earlier rides to learn and later rides to judge. If we want to serve a new town, reserve entire towns. A split is an experiment about a particular kind of novelty.

## Give each ride one job

1. Use the **training set** to fit parameters, such as minutes per kilometre.
2. Use the **validation set** to choose between designs, such as allowing a fixed packing time or forcing the line through zero. Choices made outside the fitting procedure, including the range of rates to try, are **hyperparameters**.
3. Use the **test set** after freezing those decisions. Repeatedly redesigning the model based on its test score turns that set into another validation set.

Suppose the training rides gave us two candidates. Rule A doubles the distance. Rule B adds one minute to 1.5 times the distance. A new pair of validation rides takes 5 minutes for 2 km and 11 minutes for 6 km.

| Rule | Guesses | Absolute errors |
| --- | --- | --- |
| A | 4, 12 | 1, 1 |
| B | 4, 10 | 1, 1 |

Both miss by two minutes in total. We want a score comparable across different numbers of rides. Divide by the number of rides, giving **mean absolute error**.

$$
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat y_i-y_i|=\frac{1+1}{2}=1
$$

Here $n$ counts rides. The small $i$ indexes one ride, and the large $\sum$ asks us to add the expression that follows for every index from 1 through $n$. The vertical bars remove a minus sign. That prevents opposite errors from cancelling. The units remain minutes.

## Decide what a tie means

A and B tie under this measure. If late arrivals are costly, count how often the actual time exceeds the quoted time. A underestimates once and B twice. Choose this criterion before looking at the test set. The answer can change when customers care about something the original loss ignored.

Choose A, then open a sealed test receipt for 5 km and 14 minutes. The prediction is 10 and the test error is 4. A single test ride tells us very little about typical performance. Report the sample size, collect more rides and inspect errors by distance and shift. A large overall sample can still contain very few evening rides.

## Find information from the future

Suppose a feature is the average speed measured over the completed trip. A model could divide distance by speed to recover duration. It would look extraordinary on old receipts and be unusable at dispatch. This is **data leakage**.

A subtler leak arises if a missing distance is filled with the average distance of the entire dataset. Future trips have influenced the input supplied during training. Split first, measure the average on training data alone and save it for future use. The [scikit-learn guide to common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) illustrates this issue in code.

## Design a small audit

Write down the time of prediction beside each candidate feature. Keep the planned route, flag the final fee if it depends on delays, and check when any weather reports were recorded. Compare against a **baseline**, a simple rule such as always quoting the training median, the middle duration after sorting. If the complicated model cannot beat a useful baseline on new examples, investigate its features before adding layers.

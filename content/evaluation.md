---
module: 27
order: 1
title: "When accuracy hides the mistakes"
summary: "Choose an evaluation rule for a rare event, diagnose leakage and test a decision threshold."
prerequisites: ["generalization","logistic"]
objectives: ["Calculate precision, recall and F1","Design a split that simulates use"]
quiz: [{"question":"Out of 40 alerts, 10 are real. There are 20 real incidents in total. What are precision and recall?","options":["50% and 25%","25% and 50%","25% and 75%"],"answer":1,"hint":"Which denominator counts alerts?","explanation":"Precision uses 10/40. Recall uses 10/20. The 30 false alarms do not count as missed incidents."},{"question":"A scaler used the mean of every example before splitting. Which repair works?","options":["Change the random seed","Fit the scaler to training only","Drop the training labels"],"answer":1,"hint":"Which measurements should be unknown when preparing a model?","explanation":"Even unsupervised preprocessing can leak the distribution of future data. Save training statistics and apply them unchanged."}]
---

## The model that never raises an alarm

An invented factory log contains 100 shifts. Four include a machine fault. Always saying “normal” gives 96 correct answers. This is **accuracy**, the fraction of all decisions that are correct. It hides the fact that the system has missed every fault. Before tuning a network, ask which mistake matters.

A classifier scores each shift. Trigger an alert at or above a chosen threshold. Suppose we raise six alerts, three of them on shifts with faults. Count the four possible outcomes in a confusion matrix.

| Decision | Fault | Normal |
| --- | ---: | ---: |
| Alert | 3 | 3 |
| Quiet | 1 | 93 |

## Start from a question, then choose a denominator

The repair team asks how often a trip is worthwhile. Restrict attention to alerts. Three of six are useful. This is precision. The manager asks how many faults we caught. Restrict attention to actual faults. Three of four were caught. This is recall.

Let $TP$ be correct alerts, $FP$ false alerts and $FN$ missed faults. Write precision $P$ and recall $R$. To reward methods that keep both high, average their reciprocals and invert. This gives the harmonic mean called F1.

$$
P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad
F_1=\frac{2PR}{P+R}=\frac{2TP}{2TP+FP+FN}.
$$

Substitution gives $P=0.5$, $R=0.75$ and $F_1=6/10=0.6$. Accuracy is still 96%. When no alerts fire, precision has a zero denominator. Report it as undefined or state the convention used. F1 gives no weight to correct quiet shifts. It also knows nothing about repair costs.

## Select a decision without using the test set

If a missed fault costs ten visits and a false alert costs one, this model costs $10(1)+3=13$ visit units against 40 for silence. Try several thresholds on validation data. Each produces another precision and recall pair. Lowering the threshold cannot remove a detected fault on fixed scores, though precision can move either way. Plot the pairs to see the tradeoff. Freeze the selected threshold before evaluating on untouched data.

Keep shifts in chronological order when predicting future breakdowns. Do not compute a training feature from the final repair invoice. Fit any scaling on the training interval alone. When the goal is to generalize to new machines, also hold out machine identities. Save the split, random seed, learned weights, preprocessing and threshold together. Reload them and compare predictions for a known input. A changed input column order can ruin an otherwise identical model.

## Diagnose failures by slice

Break down the four counts by machine type and time period. Inspect individual false alarms. A new sensor might shift scores without a change in the underlying fault rate. Repeatedly inspecting the final test set turns it into a validation set. Reserve a later interval for confirmation after making changes. The next lesson uses the same discipline to test research claims.

---
module: 28
order: 1
title: "Turn a paper into a testable claim"
summary: "Separate a proposed mechanism from the evidence that it helped."
prerequisites: ["evaluation","backprop"]
objectives: ["Write a falsifiable prediction","Design an ablation with a matched baseline"]
quiz: [{"question":"An improved network trains twice as long and adds a shortcut. Which control isolates the shortcut at the longer budget?","options":["A larger dataset","The old network at the same longer budget","A different optimizer"],"answer":1,"hint":"Hold the training duration fixed.","explanation":"Both data and optimizer changes introduce additional causes. A matched budget helps separate extra training from the shortcut."}]
---

## Read a result as a question

Suppose a paper claims that adding an input back to a layer helps deep networks train. Write down a narrower prediction before reading the tables. On a fixed dataset with the same optimization budget, will a network with these shortcuts have lower **training** error? This concerns optimization. A claim about unseen examples would require another measurement.

Open [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). Use the abstract to locate the problem. Then find the diagram where a curved path bypasses a stack of layers. Label the shapes at its two ends. If they differ, look for a projection and include its parameters in your comparison.

## Rebuild the smallest mechanism

Write $y=x+F(x)$ with $F$ the learned change. A zero change already copies $x$. Let $x=2$ and $F(x)=wx$ with $w=-0.1$. The output is $2-0.2=1.8$. A gradient of 3 arriving at $y$ returns $3+3w=2.7$ at $x$. Without the shortcut it would return $3w=-0.3$. This shows a possible route for gradients. It proves nothing about measured error in a trained classifier. At $w=-1$ both routes cancel.

## Plan an ablation

An ablation removes a component and keeps the other choices fixed. Compare a plain stack and a stack with identity shortcuts. Match widths, number of trainable layers, data order, preprocessing, update count and tuning budget. If one network needs extra projections, report the difference. Pair trials by seed so a lucky ordering affects both conditions.

For each pair subtract the plain error from the shortcut error. Suppose an **invented** exercise gives differences of −2, +1 and −2 percentage points. The mean difference is $(-2+1-2)/3=-1$ point. One trial favors the baseline. Three trials with this spread are weak evidence for a universal claim. Display individual differences, sample sizes and uncertainty. Do not silently discard failed runs.

## Write a reproduction note

1. Cite the exact paper version, target table and metric. State whether larger or smaller is better.
2. Record data provenance and splits. Distinguish the original training recipe from any smaller replication.
3. Check a single forward pass and a numerical derivative before a full run. Record seeds, software versions and hardware.
4. Plot training and validation error against both updates and elapsed time. Describe failures as well as successes.
5. Explain which observations support the proposed mechanism and one rival explanation that remains.

Try applying the same process to an optimizer. If two optimizers saw different learning-rate searches, a comparison of their best results may measure the search budget. Design a new test that gives each method the same number of trials.

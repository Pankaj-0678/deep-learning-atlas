---
title: "Reasoning with uncertain outcomes"
module: 5
order: 1
summary: "Use a small table to reason about rain and late deliveries, then turn odds into expected costs."
objectives: ["Distinguish joint and conditional probabilities","Reverse a condition with Bayes' rule and compute expectation and variance"]
prerequisites: ["gradients"]
quiz: [{"question":"Among the 100 trips below, which fraction estimates rain given an on-time trip?","options":["8/20","8/80","12/20"],"answer":1,"hint":"Restrict attention to the on-time column.","explanation":"Eight of the eighty on-time trips were rainy. The other fractions condition on rain."},{"question":"A late delivery costs 5 coins and occurs with probability 0.2. What is the expected penalty per trip?","options":["0.2 coins","4 coins","1 coin"],"answer":2,"hint":"Include on-time deliveries with zero penalty.","explanation":"Multiply 5 by 0.2 and add 0 times 0.8. Four would use the on-time probability and 0.2 alone is a probability."}]
---

## Define the population first

We cannot know tomorrow's traffic exactly. We can count how often similar trips were late and use that fraction as an estimate. These invented records describe one shop over a particular period.

| Weather | Late | On time | Total |
| --- | --- | --- | --- |
| Rain | 12 | 8 | 20 |
| Dry | 8 | 72 | 80 |
| Total | 20 | 80 | 100 |

Choose one record uniformly, meaning every record has the same chance. An **event** is a set of outcomes, for example the rainy records $R$. Its probability $P(R)$ is $20/100=0.2$. Zero corresponds to impossibility here and one to certainty. To apply this to tomorrow we must assume the old rides represent future conditions.

## Which denominator belongs in the answer?

The **joint probability** of rain and lateness $L$ is $P(R,L)=12/100$. If we know it is raining, keep only the 20 rainy records. The **conditional probability** of lateness given rain is

$$
P(L\mid R)=\frac{P(R,L)}{P(R)}=\frac{12/100}{20/100}=0.6.
$$

Knowing the weather changes the estimate from 0.2 to 0.6. Events are **independent** if knowing one leaves the probability of the other unchanged, equivalently $P(R,L)=P(R)P(L)$. Here the product is 0.04 and the joint is 0.12. Association alone does not prove a cause.

We can run the conditioning in reverse. Both directions must count the same joint event. Equating the two products and dividing gives **Bayes' rule** for positive conditioning probabilities.

$$
P(R\mid L)=\frac{P(L\mid R)P(R)}{P(L)}
=\frac{0.6\cdot0.2}{0.2}=0.6
$$

The initial estimate $P(R)$ is the **prior** and the updated estimate after observing lateness is the **posterior**. These two conditional probabilities happen to agree because the column and row totals match. For dry weather, $P(L\mid\mathrm{dry})=8/80$ while $P(\mathrm{dry}\mid L)=8/20$.

## Summarize the spread

A **random variable** assigns a number to each outcome. Let $X=1$ for late and $X=0$ for on time. Its **distribution** lists each possible value with its probability. A zero-or-one distribution is **Bernoulli**. Choosing one of several categories, such as early, on time or late, gives a **categorical** distribution.

The **expectation** is the probability-weighted average. The **variance** measures the expected squared distance from that average.

$$
\mu=E[X]=1(0.2)+0(0.8)=0.2
$$

$$
\mathrm{Var}(X)=0.2(1-0.2)^2+0.8(0-0.2)^2=0.16
$$

The **standard deviation** is the square root of variance, here 0.4. For two variables, **covariance** averages the product of their deviations. With $Y$ equal to one for rain and zero otherwise, $E[XY]-E[X]E[Y]=0.12-0.04=0.08$. Positive covariance means these indicators tend to rise together.

## Generate outcomes

A **sample** is one draw. The code uses a fixed seed to make the sequence reproducible. Each call to `random()` supplies a number between zero inclusive and one exclusive. Counting the fraction below 0.2 simulates a Bernoulli average. Approximating an expectation with repeated samples is called **Monte Carlo estimation**. Changing the seed changes the estimate. More draws reduce typical sampling error, but cannot repair a biased choice of records.

For continuous measurements such as minutes of delay, a distribution may instead assign probabilities to intervals. A Gaussian, or normal distribution, spreads values symmetrically around a mean. Starting with standard Gaussian noise $\epsilon$ of mean zero and variance one, $X=\mu+\sigma\epsilon$ shifts the mean to $\mu$ and scales the standard deviation to $\sigma$ for $\sigma>0$. This separates the random draw from the adjustable shift and scale, a useful trick when training generative models.

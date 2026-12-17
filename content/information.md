---
title: "Why a confident mistake costs more"
module: 5
order: 2
summary: "Turn assigned probabilities into a score that adds across observations."
objectives: ["Use logarithms to derive negative log likelihood","Separate entropy, cross-entropy and KL divergence"]
prerequisites: ["probability"]
quiz: [{"question":"Four independent outcomes each receive probability 0.5. What is their joint probability?","options":["2","1/16","1/4"],"answer":1,"hint":"Multiply one factor per observation.","explanation":"Four factors of one half multiply to one sixteenth. Two is their sum and one quarter accounts for only two observations."},{"question":"The true distribution is (0.75, 0.25). Which forecast minimizes expected log loss?","options":["(1, 0)","(0.5, 0.5)","(0.75, 0.25)"],"answer":2,"hint":"An outcome with positive frequency must receive positive probability.","explanation":"Matching the distribution gives zero KL divergence. Always predicting the majority gives infinite loss on the minority and equal probabilities ignore the skew."}]
---

## Two forecasts with the same winning class

Two forecasters estimate a 60% and a 99% chance of rain. Both say “rain” if forced to choose. The day turns out dry. The second forecaster assigned only 1% probability to what happened. We need a score that remembers this difference.

## Why logarithms appear

Suppose a model assigns probability $q_i$ to the observed outcome of trial $i$. Under an independence assumption, multiply these probabilities to find how much probability the model assigned to the whole record. Viewed as a function of the model parameters for fixed observations, this product is the **likelihood**.

Products become tiny over long records. A **logarithm** asks which exponent produces a number. For example $2^3=8$ means $\log_2 8=3$. Because multiplying powers of the same base adds their exponents, $\log(ab)=\log a+\log b$ for positive inputs.

We use the **natural logarithm**, written $\ln$, whose base is $e\approx2.71828$. This base makes the slope of the exponential $e^x$ equal to its own value. To see why the base matters, factor $a^x$ out of the slope formula for $a^x$. The remaining limit is $(a^h-1)/h$ as $h$ tends to zero. The base $e$ makes this limit one. Differentiating $e^{\ln x}=x$ with the chain rule gives $x(\ln x)'=1$, so the log slope is $1/x$.

## Reward probability on the actual answer

Taking the logarithm preserves which positive value is largest. Negating makes a high likelihood a low loss. Dividing by the number of observations gives a comparable average.

$$
L=-\frac{1}{n}\ln\prod_{i=1}^n q_i
=-\frac{1}{n}\sum_{i=1}^n\ln q_i
$$

Here $\prod$ means multiply across indices. For our dry day, the assigned probabilities are 0.40 and 0.01. Their losses are $-\ln(0.40)\approx0.916$ and $-\ln(0.01)\approx4.605$. Assigning zero to an observed event makes the limiting loss infinite.

If three wet days and one dry day share a single forecast $q$ for rain, the average loss is $-0.75\ln q-0.25\ln(1-q)$. Its slope is $-0.75/q+0.25/(1-q)$. At zero slope we have $0.25q=0.75(1-q)$, giving $q=0.75$. Below that value the slope is negative and above it positive. Choosing this best-fitting value is **maximum likelihood estimation**.

## Separate uncertainty and mismatch

Let $p_j$ be the true frequency of outcome $j$ and $q_j$ the forecast. Collecting repeated answers into one term per outcome gives **cross-entropy**. When the forecast matches the true distribution we get **entropy**, the average surprise inherent in the outcomes. Their difference is the **Kullback–Leibler divergence**.

$$
H(p,q)=-\sum_j p_j\ln q_j,\qquad H(p)=-\sum_j p_j\ln p_j
$$

$$
D_{\mathrm{KL}}(p\|q)=H(p,q)-H(p)=\sum_j p_j\ln\frac{p_j}{q_j}
$$

Skip outcomes of zero true probability. For $p=(0.75,0.25)$, entropy is about 0.562 in natural-log units called nats. Forecasting $q=(0.5,0.5)$ costs about 0.693, an excess of 0.131. Reversing the distributions generally changes the result.

To see why this excess cannot be negative, note that $\ln t\le t-1$ for $t>0$. The difference $t-1-\ln t$ decreases up to 1 and increases thereafter, with minimum zero. Apply the bound to $t=q_j/p_j$. Then $-p_j\ln(q_j/p_j)\ge p_j-q_j$. Summing over positive $p_j$ gives at least zero because their probabilities sum to one and the matching forecasts sum to at most one.

Language models assign probabilities to the next token given earlier ones. The joint probability then factors into **conditional** probabilities. The same log trick adds their losses even though neighboring words are dependent.

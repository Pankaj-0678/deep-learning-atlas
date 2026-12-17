---
module: 21
order: 1
title: "From a next-token score to a sentence"
summary: "Shift the labels, measure surprise and change generation without changing a model’s weights."
prerequisites: ["attention","softmax","tokens"]
objectives: ["Distinguish training from autoregressive sampling","Compute perplexity and temperature effects"]
quiz: [{"question":"A model assigns the two correct tokens probabilities 1/2 and 1/8. What is perplexity?","options":["3.2","4","8"],"answer":1,"hint":"Invert the geometric mean, not the arithmetic mean.","explanation":"The product is 1/16. Its square root is 1/4, so perplexity is 4."},{"question":"Why mask the upper triangle while training on a complete sentence?","options":["To block future tokens","To discard small logits","To remove rare words"],"answer":0,"hint":"Consider where the target appears in the input.","explanation":"The next answer is present one position ahead. Vocabulary frequency and score magnitude have no role in the causal mask."}]
---

## Create a teaching signal from plain text

Take “rain fills ponds”. Insert a start symbol and an end symbol. The input rows are start, rain, fills, ponds. The targets are rain, fills, ponds, end. This one-position shift turns a document into four prediction tasks. A decoder-only language model uses only the available prefix. During training the whole input is present, so an attention mask must hide later positions. During generation the future has yet to be written.

An encoder trained on masked tokens sees both sides of a missing word. That is useful for understanding a complete passage. It changes the conditional question. A model predicting “fills” after seeing “ponds” has an advantage the next-token model cannot use. An encoder-decoder instead reads a separate source and generates a target one token at a time.

## Score one prefix

Suppose three possible continuations have raw scores $z=[\log4,\log2,0]$. Exponentiation produces $[4,2,1]$. Divide by their sum to obtain probabilities $[4/7,2/7,1/7]$. If the middle token was observed, the loss is $-\log(2/7)$, about 1.253. The derivative with respect to the three scores is $[4/7,-5/7,1/7]$. Lower the incorrect scores and raise the correct one.

For a sequence with $n$ scored tokens, ignore padding. Add the losses, divide by $n$ and undo the natural logarithm using an exponential. This gives perplexity.

$$
\mathrm{PPL}=\exp\left(-\frac1n\sum_{t=1}^n\log p_t\right).
$$

Here $p_t$ is the probability assigned to the observed token. If every answer had probability one fourth, perplexity would be four. Compare only on matching text, tokenization and scoring conventions.

## Decode the same logits three ways

Greedy decoding always selects the first entry of this example. Sampling draws an index with the listed probabilities. For temperature $T>0$, divide every logit by $T$ before softmax. At $T=0.5$ the relative weights become $[16,4,1]$ and the largest probability grows to $16/21$. This changes sampling behavior without updating weights.

Top-k sampling keeps a fixed number of leading entries. Top-p sampling sorts by probability and takes the smallest prefix reaching a chosen total mass. With the original distribution and threshold 0.8 we need two entries. Renormalize them to $[2/3,1/3]$. Repeat after appending the selected token. Stop at the end symbol or a length limit. Different truncation and temperature orders can change a result, so record both.

## Where a fluent answer can fail

During training the model sees correct prefixes. At inference it conditions on its own mistakes. A likely continuation can contain an unsupported claim. For a factual question, retrieve relevant passages first, give them to the model and check whether the answer follows from them. Test questions for which the collection has no evidence and allow abstention. Low token loss alone cannot certify truth.

To reuse work, a causal decoder can cache keys and values for earlier positions at each layer. A new query still attends to the stored history, so memory grows with sequence length. Change a prefix and the affected cache must be recomputed. Try the sampling lab with one score far larger than the others. Which controls still change the outcome?

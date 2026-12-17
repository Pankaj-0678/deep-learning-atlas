---
title: "Learn embeddings by predicting context"
module: 12
order: 2
summary: "Build Skip-gram and CBOW examples from a miniature corpus and derive negative sampling."
objectives: ["Create training windows without crossing sentence boundaries","Compute gradients for both input and output tables","Distinguish full softmax from negative sampling"]
prerequisites: ["embeddings","softmax"]
quiz: [{"question":"For CBOW with context [tea, hot, tea], gradient [3, 6] reaches the mean. What is the input gradient for tea?","options":["[3, 6]","[1, 2]","[2, 4]"],"answer":2,"hint":"Every occurrence gets one third of the mean's gradient.","explanation":"Each occurrence receives [1, 2]. Tea appears twice and collects both. Sending the whole gradient to tea ignores the hot token."},{"question":"A negative sample has dot product zero. What is its derivative with respect to that score?","options":["−0.5","+0.5","0"],"answer":1,"hint":"Use sigmoid minus a binary target of zero.","explanation":"The sigmoid at zero is 0.5. A descent step lowers this score. A positive pair would receive −0.5."},{"question":"A full softmax predicts one neighbor from one center. Which independent input-table rows receive lookup gradients?","options":["Only the center row","All vocabulary rows","Only the neighbor row"],"answer":0,"hint":"The output scorer uses a separate table.","explanation":"The center alone is read from the input table. All output rows can affect the normalization. The target is an index in the output distribution."}]
---

## Turn reading into supervision

Start with four original sentences, “serve tea warm”, “serve coffee warm”, “pour tea slowly” and “pour coffee slowly”. This collection is a **corpus**. We have supplied no list of synonyms. Could predicting nearby words cause tea and coffee to develop similar representations?

Choose a **context window** of one position on either side. In “serve tea warm”, the center tea has neighbors serve and warm. The center serve has just one neighbor, tea. Stop at sentence boundaries. A larger window can capture broad topics while a narrow one emphasizes local patterns.

Two Word2Vec training arrangements use the same window.

| Arrangement | Input | Desired answer |
| --- | --- | --- |
| Skip-gram | tea | serve |
| Skip-gram | tea | warm |
| Continuous bag of words (CBOW) | serve and warm | tea |

Our Skip-gram script creates four directed pairs per three-word sentence, sixteen in total. Our CBOW version creates three examples per sentence including edge positions, twelve total. The labels come from the text itself.

## Keep two tables separate

Use $E$ for input embeddings and $U$ for output vectors, both shaped $(V,d)$ with one row per word. Skip-gram turns the selected center row into a column $h=E_c^\top$ of shape $(d,1)$. Each output row $U_j$ asks how compatible that representation is with candidate neighbor $j$.

$$
z=Uh,\qquad p=\mathrm{softmax}(z),\qquad L=-\ln p_t
$$

Scores $z$ and probabilities $p$ are $(V,1)$ and $t$ is the target word index. Use different small random initial entries. Starting both tables at zero gives zero gradients to both tables in this bilinear model because each gradient depends on the other table.

## Work one pair by hand

For transparent arithmetic, temporarily use just three output words. Take $h=[1,0]^\top$, target index 1 and

$$
U=\begin{bmatrix}0&1\\\ln2&0\\0&-1\end{bmatrix}.
$$

The scores are $[0,\ln2,0]^\top$, exponentials $[1,2,1]^\top$ and probabilities $[0.25,0.5,0.25]^\top$. Loss is $\ln2$. The softmax cross-entropy derivative subtracts one at the target, giving $a=[0.25,-0.5,0.25]^\top$.

Each score $z_j=\sum_k U_{jk}h_k$ changes by $h_k$ per unit change to $U_{jk}$. Each $h_k$ influences every score, so we add the paths back.

$$
\frac{\partial L}{\partial U}=ah^\top
=\begin{bmatrix}0.25&0\\-0.5&0\\0.25&0\end{bmatrix},
\qquad
\frac{\partial L}{\partial h}=U^\top a
=\begin{bmatrix}-0.5\ln2\\0\end{bmatrix}
$$

The outer product forms one gradient per output coordinate. The two opposite entries in the second column cancel in the input derivative. Add the transpose of that derivative to the center row of $E$. No other input row participates in this pair. At rate 0.1 the center's first coordinate increases by about 0.03466. Compute both gradients before updating either table.

## Average a context for CBOW

For context IDs $c_1,\ldots,c_m$, replace $h$ with the average of the corresponding input columns. The same output equations now predict the center word.

$$
h=\frac1m\sum_{i=1}^m E_{c_i}^\top,\qquad
\frac{\partial L}{\partial E_j}=\frac{\#\{i:c_i=j\}}{m}(U^\top a)^\top
$$

The symbol $\#$ counts occurrences. Each local derivative through the mean contributes $1/m$. If serve and warm have rows $[1,1]$ and $[1,-1]$, the mean is our earlier $[1,0]^\top$. With the same output table and target, each input receives $[-0.25\ln2,0]$. A repeated context word collects each occurrence. CBOW loses the order of these neighbors because addition is commutative.

## Replace the vocabulary-wide competition

A full softmax scores all $V$ rows for every pair. With **negative sampling** we instead learn a binary discrimination task. Label the observed pair 1 and several pairs made with random noise words 0. A common noise distribution gives word $j$ probability proportional to its count raised to $0.75$, softening the dominance of frequent words. A sampled negative can still be a plausible neighbor.

For each sampled row index $j_s$ and binary label $y_s$, set $z_s=U_{j_s}h$. Sum binary cross-entropies over the sampled positions $s$.

$$
L=\sum_s \left[\ln(1+e^{z_s})-y_s z_s\right],\qquad a_s=\sigma(z_s)-y_s
$$

The derivative follows by differentiating softplus and the linear target term. Each sampled output row receives $a_s h^\top$, accumulated if repeated. The hidden derivative is $\sum_s a_s U_{j_s}^\top$. Route that back to the selected input rows as before.

With the same $h$ and $U$, take positive row 1 and negative row 0. Their scores are $\ln2$ and 0. The probabilities are $2/3$ and $1/2$, so $a=[-1/3,1/2]^\top$. The input derivative becomes $[-(\ln2)/3,1/2]^\top$. Row 2 receives nothing. This differs from full softmax. The binary scores do not form a normalized distribution over neighbors.

## Choose the training objective deliberately

A **hierarchical softmax** places words at leaves of a binary tree. Predict each branch along the target's path and multiply the conditional probabilities to obtain a normalized word probability. A balanced tree needs roughly $\log_2 V$ branch decisions. Negative sampling instead uses one positive plus a chosen number of negatives.

[Word2Vec](https://arxiv.org/abs/1301.3781) and [negative sampling](https://arxiv.org/abs/1310.4546) are predictive approaches. [GloVe](https://aclanthology.org/D14-1162/) builds a table of word-pair co-occurrence counts and fits scores to logarithms of positive counts with weighting. [FastText](https://aclanthology.org/Q17-1010/) combines character pieces, allowing familiar pieces to inform unseen words.

Run the script and inspect the closest words to tea under each objective. The negative example implementation allocates dense gradient arrays for clarity, so it does not realize the full memory advantage of sparse updates. Changing the seed or window can change the ranking substantially on four sentences. For a meaningful comparison, collect independent sentences, agree on a retrieval or prediction metric and separate model selection from final evaluation.

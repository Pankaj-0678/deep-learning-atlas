---
title: "Learn to reverse a message"
module: 17
order: 1
summary: "Pass the last state of one recurrent network to another and compare reading the answers with generating them."
objectives: ["Separate source length from output length.","Trace gradients across the boundary between two recurrent networks.","Identify what a low teacher-forced loss can hide."]
prerequisites: ["bptt"]
quiz:
  - {"question":"What does the decoder receive at its second step when training on source AB and target BA?","options":["The encoder's first token A","The true first output B","The stop symbol"],"answer":1,"hint":"Shift the target one position to the right, placing start at the front.","explanation":"Teacher forcing feeds start, B, A and asks for B, A, stop. Feeding A first would give away the second target. Stop marks completion."}
  - {"question":"The decoder trains well but none of the encoder weights change. Which bug could explain this?","options":["The decoder and source lengths differ","The decoder starts from the encoder state but its gradient was discarded","The target includes a stop label"],"answer":1,"hint":"Look at the derivative entering the final encoder state.","explanation":"Cutting that boundary blocks all encoder credit in this design. Unequal lengths are supported and an explicit stop label is useful."}
---
## Two clocks

A translator can read three words and produce five. Predicting one output per input step forces an alignment that may not exist. To isolate that issue, begin with a smaller task. Read **A B**, then generate **B A** and a stop signal. The two inputs need three output decisions.

An **encoder** reads the source into a context vector. A **decoder** uses that context to generate its own sequence. Give them separate parameters. The reader needs to store information and the writer needs to choose the next symbol.

## Build the bridge

Let $s_0$ be a zero column of width 5. Encode tokens A, B, stop and start as four-entry columns with 1 at their own index and 0 elsewhere. The input $x_t$ is one such column. The bracket below stacks entries.

$$
s_t=\tanh(E[s_{t-1};x_t]),\qquad h_0=s_T.
$$

$E$ has 5 rows and 9 columns. It maps five memory entries and four features back to five entries. The final encoder state after $T$ inputs becomes the initial decoder state. No extra parameters are needed for that assignment because the widths agree.

$$
h_j=\tanh(D[h_{j-1};u_j]),\qquad p_j=\operatorname{softmax}(Rh_j).
$$

$D$ is another 5 by 9 matrix. $R$ has shape $(3,5)$ because the writer can emit A, B or stop. Start is an input only. The code uses flat NumPy arrays for the columns and `np.outer` for their outer products.

| Decoder step | Training input $u_j$ | Desired output |
|---|---|---|
| 1 | start | B |
| 2 | B | A |
| 3 | A | stop |

If the probabilities of those desired outputs were 0.6, 0.5 and 0.8, their joint probability would be $0.6(0.5)(0.8)=0.24$. The summed negative log loss would be about 1.427. These illustrative numbers explain why one wrong decision can dominate a sequence.

## Train both halves

Begin at the last decoder step and work backward. For each score column subtract one at the target index from the probabilities to get $d_j$. Accumulate $d_j h_j^\top$ into the readout gradient. With $f$ the signal from the next state, calculate

$$
a=(R^\top d_j+f)\odot(1-h_j^2).
$$

Accumulate $a[h_{j-1};u_j]^\top$ into the decoder weights. Take the first five entries of $D^\top a$ as the new $f$. After the first decoder step this is the gradient of $h_0$. Because $h_0=s_T$, the encoder receives **that exact column**.

Reverse the encoder in the same way with $a=f\odot(1-s_t^2)$. It has no direct output losses. Add $a[s_{t-1};x_t]^\top$ to the encoder gradient and pass the first five entries of $E^\top a$ back one more step. Zeroing $f$ at the bridge would leave every encoder parameter unchanged.

## Generate without hints

During inference there is no answer sheet. The script begins with start, emits the highest-scoring class, feeds it back, and ends on stop or a length limit. The cap prevents an untrained decoder from looping forever.

**Greedy** generation can miss the best whole message. Suppose A has probability 0.6 and B has 0.4. If their best continuations have conditional probabilities 0.5 and 0.9, then the best two-step scores are 0.30 and 0.36. **Beam search** retains several partial strings ranked by cumulative log probability. A width of two keeps both initial alternatives here. Pruning can still lose the best answer and comparing different lengths requires care.

In the fixed-seed example, after 100 updates both teacher forcing and free generation on AB produce B, A, stop. When the source changes to BA, this model still emits B, A, stop. It memorized the demonstration. It has no evidence that the desired rule is reversal rather than constant output.

**Challenge.** Train on all binary strings of length two and reserve length three for evaluation. Report the proportion of exactly correct free-running sequences including stop. Also measure token accuracy with correct prefixes. The discrepancy reveals sensitivity to earlier mistakes, one effect of training only on true prefixes, known as exposure bias.

Long messages challenge the single fixed context. The writer might need to inspect different source positions on different steps. [Learned attention](/lessons/attention/) lets the writer ask for a new mixture of encoder states. Compare the fixed-vector design in [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) with [the alignment model of Bahdanau, Cho and Bengio](https://arxiv.org/abs/1409.0473).

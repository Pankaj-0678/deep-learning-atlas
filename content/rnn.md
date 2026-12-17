---
title: "A recurrent network, one step at a time"
module: 13
order: 1
summary: "Turn three weather observations into three forecasts and see exactly how one number carries information forward."
objectives: ["Unroll a sequence into copies of the same function.","Track each matrix shape and intermediate value.","Distinguish training on observed prefixes from generating new sequences."]
prerequisites: ["backprop","softmax"]
quiz:
  - {"question":"Replace the first sun by rain. Which hidden states can change?","options":["Only the first","All three","Only the final state"],"answer":1,"hint":"Follow outgoing arrows from the first hidden state.","explanation":"The first state depends on the changed input and feeds both later states in succession. Reading the last prediction alone does not isolate its causes."}
  - {"question":"Keep the same model but double the sequence length. What happens to the count of trainable scalars?","options":["It remains 7","It becomes 14","It becomes 8"],"answer":0,"hint":"Separate stored activations from trainable weights.","explanation":"There is one input weight, one recurrent weight, one hidden bias and two each for output weights and biases. The initial zero is fixed. Longer sequences reuse all seven."}
  - {"question":"Why keep the maximum subtraction in softmax?","options":["To clip negative probabilities","To change the winning class","To keep the largest exponential at 1"],"answer":2,"hint":"Multiply all masses by one common positive factor.","explanation":"Shifting every score by minus the maximum preserves the ratios and the ordering. Exponentials are already positive and large unshifted scores can overflow."}
---
## What could a weather station remember?

A station receives a daily symbol, sun or rain. Predict tomorrow's symbol. The log begins **sun, rain, sun, rain**. That is just enough data for three teaching examples. It cannot establish a real weather pattern.

If a rule looks only at today, it must give identical forecasts on the two sunny days. If it takes exactly seven observations as a long vector, how should it handle day two? A recurrent neural network (RNN) offers another design. Keep a running summary, update it with each observation, then predict from that summary. The summary is called the **hidden state**. Its meaning comes from training.

Imagine keeping a single line in a notebook. Each day you read the old line and today's report, write a replacement line, and base a forecast on it. There is no separate page for every possible past. Two histories could leave exactly the same note. This compression is useful and lossy.

## Build a single step

Use column vectors. $D$ counts input features, $H$ counts memory coordinates and $C$ counts possible next classes. The subscript $t$ is a time index starting at 1. Write the observation as $x_t$ of shape $(D,1)$ and start with $h_0$ of shape $(H,1)$ filled with zeros.

A matrix with $H$ rows can turn the input into $H$ proposed contributions. A second matrix can mix the old memory into the same space. A bias allows an offset even with zero input and zero memory. The result before applying a nonlinear function is called a preactivation.

$$
a_t=W_{xh}x_t+W_{hh}h_{t-1}+b_h,\qquad
h_t=\tanh(a_t).
$$

| Quantity | Shape | Purpose |
|---|---|---|
| $W_{xh}$ | $(H,D)$ | Read the current features |
| $W_{hh}$ | $(H,H)$ | Mix past coordinates |
| $b_h,a_t,h_t$ | $(H,1)$ each | Offset, combined signal and stored signal |
| $W_{hy}$ | $(C,H)$ | Give each class its own reading of memory |
| $b_y,o_t,p_t$ | $(C,1)$ each | Class offsets, scores and probabilities |

The hyperbolic tangent acts separately on each number. It preserves sign, is nearly linear around zero and flattens near $-1$ and $1$. That bounds the stored numbers even when a score is large. It can also make the memory insensitive to new evidence.

$$
o_t=W_{hy}h_t+b_y,\qquad
p_{t,j}=\frac{\exp(o_{t,j})}{\sum_{k=1}^C \exp(o_{t,k})}.
$$

Here $j$ selects a class and $k$ visits all classes. The [softmax](/lessons/softmax/) turns arbitrary scores into positive shares of one total. With observed next class $y_t$, charge $L_t=-\log p_{t,y_t}$ using natural logs. The sequence loss $L=\sum_{t=1}^T L_t$ adds the charges. An autoregressive model assigns a sequence probability by multiplying the conditional probabilities given earlier symbols. Logging that product explains the sum.

## Unroll three days

Unrolling means drawing the same calculation three times. Each copy has a fresh input and state but reads the same seven numbers. Choose scalar features $+1$ for sun and $-1$ for rain, with class IDs 0 and 1 respectively. Features describe observations. IDs locate entries in a prediction.

Use $D=H=1$, $C=2$, $W_{xh}=[0.5]$, $W_{hh}=[0.8]$, $b_h=[0]$, $W_{hy}=(1,-1)^\top$ and $b_y=(0,0)^\top$. These handpicked values deliberately make poor forecasts.

| Day | $x_t$ | $h_{t-1}$ | $0.5x_t$ | $0.8h_{t-1}$ | $a_t$ | $h_t$ |
|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 0.5 | 0 | 0.5 | 0.462117 |
| 2 | −1 | 0.462117 | −0.5 | 0.369694 | −0.130306 | −0.129574 |
| 3 | 1 | −0.129574 | 0.5 | −0.103659 | 0.396341 | 0.376814 |

For day one, $\tanh(0.5)=(e^1-1)/(e^1+1)=0.462117$. Read the state twice with opposite signs. The scores are $(0.462117,-0.462117)^\top$. Subtract the larger from both to obtain $(0,-0.924234)^\top$. Exponentiating gives approximately $(1,0.396835)^\top$. Divide by their sum, then look up rain. Its loss is $-\log(0.284096)=1.258443$.

| Day | Scores (sun, rain) | Probabilities (sun, rain) | Target | Loss |
|---|---|---|---|---|
| 1 | (0.462117, −0.462117) | (0.715904, 0.284096) | rain | 1.258443 |
| 2 | (−0.129574, 0.129574) | (0.435573, 0.564427) | sun | 0.831092 |
| 3 | (0.376814, −0.376814) | (0.679969, 0.320031) | rain | 1.139336 |

The total is $3.228872$ before rounding. Compare the two sunny days. Rain on day two has lowered the third state enough to change the forecast despite identical current observations. Set the recurrent weight to zero and both sunny days become indistinguishable.

## Predictions during training and generation

The code stores a **cache**, a record of earlier values. In `zip(xs, ys, strict=True)` the input and target advance together. Day two receives the true rain observation even though the model favored sun. This is **teacher forcing**. We can make a training pair for every prefix by shifting a recorded sequence one place.

To generate from a seed instead, pass the chosen next symbol back as input. Greedy decoding picks the largest probability and can become repetitive. Sampling draws a uniform number between 0 and 1 and finds the interval containing it. On day one the sun interval ends at 0.715904. A draw of 0.8 produces rain. Mistakes can now affect subsequent inputs.

For a character language model, replace weather symbols by characters. A vocabulary is a list of possible characters. Give each a column with a 1 at its own position and zeros elsewhere. Multiplication by $W_{xh}$ selects a single column. The same loop now predicts a character distribution after each prefix. Hold out whole independent texts to check whether it can predict unseen material.

## Choose how to use the states

- **Many to one.** Read only the final state to classify a whole message. Earlier states still influence that final prediction.
- **One to many.** Initialize a state from a single description and generate a sequence one symbol at a time.
- **Many to many.** Read a prediction at each step, as in the weather example.
- **Stacked.** Feed each state sequence into another recurrent layer. The higher layer has its own weights.
- **Bidirectional.** Run separate forward and reverse readers and join their states. This suits labeling an already available sentence. Using the reverse reader for tomorrow's weather would give away the future.

Each step needs roughly $HD+H^2+CH$ scalar multiplications in its matrix products. During generation only the current state is needed between steps. Training ordinarily retains states for the backward pass. That distinction matters for long sequences.

**Debugging task.** If every day looks like a fresh start, check whether the zero state was initialized inside the loop. If separate records affect each other, reset the state at the boundary between independent sequences. Next, [backpropagation through time](/lessons/bptt/) traces how a bad forecast changes the earlier memory updates.

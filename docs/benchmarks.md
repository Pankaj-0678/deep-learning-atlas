# Benchmark lessons and numerical verification

All examples run on CPU. Use Python 3.11. Standard-library files have no extra dependencies. For NumPy scripts install NumPy. To compare automatic differentiation across frameworks, install PyTorch and TensorFlow in the same environment as pytest and NumPy. A framework check skips when that framework is missing, so inspect the skip count.

The verification environment used Python 3.11.9, NumPy 2.2.1, TensorFlow 2.20.0 and PyTorch 2.16.0+cpu. PyTorch was installed into the repository-local ignored `.venv-bench` with system site packages enabled. The example commands below assume the desired environment is active.

```powershell
python -m pytest tests/test_benchmarks.py tests/test_language_projects.py -q -rs
python implementations/pure-python/backprop.py
python implementations/numpy/bptt.py
python implementations/pytorch/attention.py
python implementations/keras/transformer-gradients.py
python implementations/projects/mini-gpt.py
```

## Coverage

| Lesson | Numerical fixture | Files and limitations |
|---|---|---|
| backprop | One ReLU and a linear readout, half mean squared error | Scalar Python, NumPy batch derivation, PyTorch, Keras. Finite differences use inputs away from the ReLU corner. |
| rnn | Three observed symbols and three next-symbol forecasts | Four forward examples. The reverse loop appears separately under bptt. |
| bptt | Sum of three two-class cross-entropies, hidden width one | Python and NumPy cache all steps. PyTorch and TensorFlow use the same unrolled operations. Full sequence derivatives only. |
| lstm | One cell and final half squared error | Manual NumPy gradients include both return paths. Python prints forward internals and one finite difference. Frameworks use explicit packed equations with one bias per gate. |
| gru | Reset before multiplication, one bias per gate | Same verification strategy as LSTM. A built-in reset-after layer cannot serve as an exact reference without changing the recurrence. |
| seq2seq | Two recurrent networks joined by an encoder state | Standalone NumPy example with manual gradients and greedy decoding. Memorizes one sequence by design. |
| attention | Three input rows, identity initial projections | Four versions. The derivative probe is one coordinate. Training uses half its square. The framework gradient of the probe is checked separately from the training gradient. |
| transformer | One causal head, pre-normalization and tied vocabulary weights | Standard Python forward trace. Other implementations are attached to the linked backward lesson. |
| transformer-gradients | Three inputs including a repeated token and three shifted targets | NumPy backward, PyTorch and TensorFlow automatic differentiation through all twelve trainable tensors. No dropout. The small tanh inner layer keeps the trace readable. |

Each script is self-contained. The RNN and BPTT forward functions are intentionally included in both downloads to avoid external imports. The submission uses Python lists for scalar examples, NumPy arrays for manual gradients, and explicit framework operations for parity. PyTorch and TensorFlow examples train in double precision. TensorFlow's optimizer may store the learning rate at a different precision, so final iterates can differ slightly. The tests compare derivatives before updating.

BPTT, backprop and attention include PyTorch and Keras checkpoint round trips in temporary directories. The low-level gated-cell and Transformer scripts focus on numerical equivalence. They omit checkpointing and GPU optimization. No example claims production-scale performance.

## How the checks fail

The centered difference checker perturbs each trainable entry by plus and minus 0.00001. It uses absolute tolerance 2e-8, restores the entry and moves to the next coordinate. This is deliberately expensive for a large model. Tiny fixtures keep it practical. Framework checks use absolute tolerance 1e-9 and relative tolerance 1e-8 for gradients.

- Backprop tests compare batches of 1, 2 and 5, including blocked hidden activations.
- The RNN cache is compared to the scalar example and checked for finite loss with output weights scaled by 10,000.
- BPTT perturbs each shared weight once for the whole sequence. A local derivative from just the last use cannot pass.
- LSTM and GRU checks include input perturbations and additional hidden-width-two tests. This exercises off-diagonal paths hidden by a single-coordinate example.
- Attention checks all three projection matrices and input coordinates with and without a causal mask. The causal probe reads the first position only.
- The Transformer test perturbs all twelve tensors, checks the full forward distribution and verifies that modifying token three cannot change predictions one and two.
- Project checks cover permutation invariance, normalized encoder attention, causal prefix invariance, record separation and masked-context ablation.

## Project runs

The five projects use generated datasets with no external files. The following observations came from deterministic default scripts in the verification environment. They are small diagnostics. A single seed and tiny holdout cannot support architecture rankings.

| Project | Observed result |
|---|---|
| align | Held-out half mean squared error 0.003799, with the same prediction after permuting keys and values together. |
| encoder | Three of four unseen endpoint pairs classified correctly. The summary row placed almost all its weight on one token for several records. |
| decoder | Greedy held-out melody 4, 1, 3, 0, 2, 4, 1 matched all seven symbols. |
| mini-gpt | Default held-out mean loss 0.648036 and 10 of 10 exact copies. Larger configuration gave loss 1.267751 and 9 of 10 exact copies. |
| masked-lm | 64 of 64 on held-out distractors. Accuracy fell to 0.25 after removing the right neighbor. |

To run the larger copy model from a notebook, evaluate the project source then call `main(full=True)`. This increases width, depth and update count. More compute did not improve this particular holdout. Compare several seeds and splits before drawing conclusions.

## Reading and implementation references

- [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) connects hidden-unit sensitivities to the weighted contribution of downstream errors.
- [Dive into Deep Learning, Backpropagation Through Time](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html) discusses temporal credit and truncation.
- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html), [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) and [TensorFlow GRU](https://www.tensorflow.org/api_docs/python/tf/keras/layers/GRU) document parameter ordering and variant conventions.
- [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078) and [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) give context for learned fixed-length representations.
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473), [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [Layer Normalization](https://arxiv.org/abs/1607.06450) support the alignment, Transformer and normalization lessons.

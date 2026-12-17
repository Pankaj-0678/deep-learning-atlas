# Curriculum guide

The [original brief](docs/brief.txt) defines the syllabus. The [machine-readable manifest](curriculum.json) is generated from that syllabus, lesson front matter, assessment data and project links. In the reader, expand **Full syllabus** to compare the planned topics with the published lessons. A topic in that list does not imply a dedicated lesson exists.

The current 48 lessons cover parts of all 28 modules. The sequence below follows the prerequisite paths. Module numbers remain stable even when a learning path takes a different route.

| Modules | Available starting points | Important gaps |
| --- | --- | --- |
| 1–2 | Model selection and generalization, Python, arrays, objects | Learning paradigms and history, iterators, plotting and deeper debugging |
| 3–5 | Vectors, matrices, projections, PCA, derivatives, direction and curvature, probability, information | Inverses and determinants, full SVD, Gaussian conditioning, Jensen and Monte Carlo |
| 6–7 | Regression, logistic loss, stable softmax, multilayer networks and activations | Decision boundaries, expressivity and systematic activation comparisons |
| 8–9 | Scalar and tensor autograd, batch gradients, optimizers, regularization, normalization and initialization | Deep stacks, training diagnostics, schedules, broader implementation parity |
| 10 | Convolution and pooling | Multi-channel worked examples, residual models, transfer, detection and segmentation |
| 11–12 | Tokenization, embedding lookup and Word2Vec | Additional subword algorithms, GloVe, FastText, bias and evaluation |
| 13–17 | Recurrent forward and reverse passes, LSTM, GRU, sequence reversal | Stacked and bidirectional examples, masking, truncated training and beam search |
| 18–21 | Scaled attention, tiny Transformer forward and backward, language modeling | Dedicated block lessons and training, inference, caching and modern adaptation |
| 22–25 | Autoencoders, VAEs, GANs, forward diffusion and reverse sampling | ELBO depth, comparisons, U-Net gradients, conditioning and latent models |
| 26–28 | Image patches, evaluation and research practice | Multimodal and graph models, deployment, reproducibility and paper guides |

## Routes through the worked examples

- From the slope of one function, follow `derivatives → gradients → curvature`. In Lab 24 compare both saddle directions, then inspect a minimum whose tangent has zero quadratic correction.
- For the first training example follow `neural-networks → backprop → batched-dense`. Compare the all-parameter update in Lab 5 with two output paths and three columns in Lab 23. The `autograd → tensor-autograd` branch explains how an engine accumulates these derivatives.
- Continue with `rnn → bptt` in Labs 9 and 10. Compare a sum of losses across time with a mean over a batch. Keep each reduction consistent when checking derivatives.
- From `softmax` and `backprop`, use `attention → transformer → transformer-gradients`. In Lab 14 compare the derivative of a single output coordinate with the derivative of half its square. Watch a masked position and then repeat a token.

The ten paths in `lib/library.ts` expand direct prerequisites automatically. Current assessments include 113 lesson questions and 11 separate practice questions across modules 4, 8, 14 and 18. Practice answers are editable and the counts describe the current attempt. They do not certify mastery or automatically complete lessons.

## Adding material

Choose an unused order within the module, preserve existing IDs, identify each direct prerequisite and use [the content standards](CONTENT_STANDARDS.md). Keep examples deterministic. Include actual inputs, numeric substitutions, gradient checks where applicable, debugging exercises and limitations. Link labs, project scripts and tests before recording execution evidence. Update progress and next tasks after verification.

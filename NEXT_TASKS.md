# Next development tasks

Read the brief, [implementation record](IMPLEMENTATION_STATUS.md), [architecture](ARCHITECTURE.md) and [curriculum](CURRICULUM.md) before editing. The implementation record distinguishes runtime checks from editorial review.

## First task

Finish the bridge between Lab 10's truncated BPTT experiment and the standalone NumPy training loop. Keep the existing full-sequence default and source-linked walkthrough. Add a concrete longer example with a configurable chunk length, carrying the previous hidden state across boundaries while stopping its gradient. Accumulate shared gradients at the same parameters before one optimizer update. Document the distinction from updating after every chunk.

1. Reuse the equations in `components/labs/math.ts` and `implementations/numpy/bptt.py`. Retain the current three-step trace as a regression case. Explain the scalar reduction and shapes at a cut.
2. Check the new derivative by freezing original entering states on both sides of each centered perturbation. Include one-step chunks, full history, an uneven final chunk and a masked padding case. Compare against explicit detach or stop-gradient in the two frameworks. Keep the three-step pedagogical scripts readable.
3. Rebuild, exercise the code reader and verify that the downloadable file remains synchronized. Extend the benchmark evidence and leave the lesson at its justified status.

## Following priorities

- Review the four benchmark experiences against sections 7–11 of the brief. Extend guided code to the other pure-Python and framework variants. Add a real comparison of temporal input gradients and work through attention padding masks, including the undefined all-masked case.
- Continue foundations in prerequisite order. Separate the learning paradigms, expand Python debugging and plotting, then cover matrix inverses and determinants, SVD, Gaussian conditioning and Monte Carlo. Add rigorous gradient checks and exercises before broadening optimizer and initialization topics.
- Expand the remaining sequence and Transformer chapters. Keep the current small examples, then add stacked and bidirectional recurrence, beam decoding, projection layouts, residual paths, individual block derivations, generation and caching. Build the vision and generative material in roadmap order. The full scope is in `docs/brief.txt`.
- Extend practice beyond four modules, add in-context glossary help and expand project walkthroughs. Exercise notebooks in fresh environments as well as a shared kernel. Revisit all source attributions and paper cards using primary material when authorized.
- Complete keyboard, screen reader, contrast, print and cross-browser review. Recheck the segment path workaround on Next upgrades. Inspect Keras warnings when updating the local dependency stack. Keep future builds local unless publication is explicitly requested.

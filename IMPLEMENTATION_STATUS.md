# Implementation status

Snapshot on 17 December 2026. The original working tree had no Git commit, 46 lessons, 30 projects and 22 lab registrations. The previous status, next-task list, curriculum guide and architecture record were absent. The starting priorities came from the brief, roadmap and inspection of the actual code. The starting Python suite passed 89 tests.

## Public release

The owner authorized publication to [Pankaj-0678/deep-learning-atlas](https://github.com/Pankaj-0678/deep-learning-atlas). GitHub Pages serves [the live textbook](https://pankaj-0678.github.io/deep-learning-atlas/) over HTTPS from the root of `gh-pages`. The [initial deployment](https://github.com/Pankaj-0678/deep-learning-atlas/actions/runs/50048843456) succeeded. The 119-page local audit passed with the project prefix. An unauthenticated Chromium session opened the homepage and intro lesson, searched for BPTT, executed the NumPy example and displayed three captured states. It also changed a weight in Lab 23, downloaded the fit-line notebook and Python script, and checked mobile layout and lesson links at 390 pixels. There were no HTTP or page errors during this session.

See [release instructions](README.md#github-pages) for subsequent authorized updates. Keep the normal development build at the domain root. Rebuild with the project base path for the deployment branch.

## Current scope

- 48 published lessons across 28 partially covered modules. All lesson records remain **Implemented**. There is no blanket review or completion claim. The reader's personal completion buttons only track a learner's choices.
- 72 lesson scripts across 45 lessons. These include 26 standard-library examples, 30 NumPy scripts, eight PyTorch scripts and eight Keras scripts. Intro, generalization and research have no standalone scripts.
- 24 interactive labs, 30 project scripts with generated notebooks, ten learning paths, 113 lesson questions and 11 additional questions for modules 4, 8, 14 and 18. Project, lab and question counts describe inventory. Scope depth varies.

## Changes in this pass

- The backpropagation benchmark in Lab 5 now starts with the lesson's rate of 0.01 and updates all four parameters. It can isolate one weight, compare two examples and demonstrate a centered check straddling a ReLU corner.
- The time-series benchmark in Lab 10 separates the immediate and future signals, exposes chunk boundaries, compares full and truncated derivatives, checks the chosen derivative numerically and previews a shared update. Vanishing and exploding presets isolate the last forecast's influence. The standalone NumPy training script still uses full BPTT.
- Lab 14 and its lesson now distinguish the raw attention probe from the squared training objective. They trace query, key and value gradients, repeated input rows, causal masking and a simultaneous projection update.
- The new curvature lesson and Lab 24 derive local approximations and contrast saddle directions with a flat tangent at a true minimum. The NumPy implementation compares a direct Hessian-vector product with an explicit Hessian and finite differences.
- The new batched dense lesson and Lab 23 track two outputs through three hidden units. All four Python variants use the same data. The reader can distinguish cancellation, a blocked gate and a zero input, and compare equal versus size-weighted microbatch means.
- The code reader provides 79 source-linked guided steps across seven examples. The browser worker captures original values after each statement. Guided NumPy examples cover backpropagation, the batched dense layer, RNN, BPTT, attention and embeddings. Scalar Python covers backpropagation. Edited programs bypass instrumentation.
- Module practice has progressive hints, worked solutions, links back to the lesson, persisted answers and a scoped retry. The content pipeline now checks additional IDs, assessment targets, orphan Python files and chapter collisions. The static export accommodates Windows segment paths.

## Execution evidence

Commands below refer to the repository root. The local `.venv-bench` has CPU PyTorch, TensorFlow, NumPy and scikit-learn available.

| Check | Observed result |
| --- | --- |
| `.\.venv-bench\Scripts\python.exe -m pytest -q -rs` | 112 passed with no skips. Four Keras warnings about NumPy's copy keyword occurred during the new checkpoint test. |
| `.\.venv-bench\Scripts\python.exe -X utf8 scripts/smoke.py` | 102 of 102 generated Python downloads ran as main programs and printed output. The runner uses fresh globals and temporary directories with shared library imports. |
| `npm.cmd run build` | Next 16.5.2 production export succeeded. The post-build step staged 117 dot-separated navigation payloads on Windows. |
| `npm.cmd test` | 39 tests passed in five files. Includes directional estimates, both batch splits, truncated histories, gate corners, masked gradients, source anchors and navigation payloads. |
| `python scripts/audit.py` | 119 exported index pages checked with zero errors. Includes link fragments, search index membership, navigation segments, notebook and download source checks. |
| `npm.cmd run typecheck` and `npm.cmd run lint` | Both passed after the browser test additions. |
| `npm.cmd run e2e` | 26 Chromium tests passed using one worker. All 24 labs opened with controls and reset at 360 px. Additional checks cover navigation, local persistence, backup restoration, module practice, guided NumPy snapshots, edited Python, error handling, cancellation and output limits. |
| `.\.venv-bench\Scripts\python.exe -X utf8 scripts/notebooks.py` | 30 of 30 project cells executed and produced output in a local Jupyter kernel. The Windows event loop emitted a compatibility warning. The runner reset the namespace between projects and reused loaded libraries. |

The first browser runs exposed Windows navigation payload 404s, broad text selectors and page readiness timeouts under concurrent load. The local preview now reuses HTTP connections and accepts a larger request queue. Browser tests use accessible control names and one worker. The final run passed. Selected screenshots were inspected at 360, 390, 768, 1024, 1440 and 1920 px, including dark mode.

## Limits

Python and notebook execution do not validate every output. Browser checks cover selected workflows in Chromium. Independent confirmation of external citations, a formal accessibility audit and expert editorial review remain open. The small training fixtures illustrate mechanisms and cannot establish production performance. See [the task queue](NEXT_TASKS.md) for remaining work.

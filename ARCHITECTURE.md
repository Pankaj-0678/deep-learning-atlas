# Local architecture

## From source to pages

1. `scripts/runtime.mjs` stages versioned Pyodide assets for browser Python. `scripts/prepare.mjs` reads UTF-8 Markdown in `content/` and uses each filename stem as its permanent lesson ID. YAML front matter supplies order, objectives, direct prerequisites, summary and quiz. Changing IDs affects URLs, saved progress and links.
2. Preparation parses Markdown with GFM and math, converts it to HTML with KaTeX and extracts level-two headings. It checks lesson metadata, chapter uniqueness, math diagnostics, prerequisites and cycles. It scans the four implementation directories, highlights original Python with Shiki and copies the source for download. A filename must match a lesson ID.
3. The generator writes lesson records, a sorted card index and projects to `generated/`, downloads to `public/examples/` and `public/notebooks/`, and lesson text, questions and Python to `public/search.json`. The checked-in `curriculum.json` combines published records with planned topics from section 6 of the brief. Rebuild these assets from source. The preparation step runs before both development and production builds.
4. `lib/data.ts` reads generated data at build time. The App Router uses `generateStaticParams` for sections, lessons, projects and labs. Promised route parameters are awaited. `next.config.ts` exports directory indexes with trailing slashes. `scripts/export.mjs` copies nested Windows segment files to the dot-separated paths requested by client navigation. It leaves existing matching files alone and rejects collisions. There is no database, account or server-side execution endpoint.

## Reader and learning state

- `app/lessons/[id]/page.tsx` assembles the lesson. `components/Learning.tsx` provides the reader, quiz, bookmarks and history. `components/State.tsx` keeps preferences and progress under `atlas-v1` in local storage. Quiz answers use lesson ID and question index. Preserve question order or plan a migration. A learner's completion toggle is independent of editorial review.
- `content/mastery.json` supplies the module practice route. Stable keys use `practice-<module>-<question-id>`. Preparation validates answers, hint fields and same-module revision targets. Retrying removes only the selected module’s answers.
- `lib/library.ts` defines paths, glossary terms and research cards. Path expansion in `lib/data.ts` visits prerequisites first and deduplicates shared ancestors. The previous and next buttons use syllabus order. Manifest next links instead list direct dependents.
- `components/labs/catalog.ts` holds the numbered lab registry. Register the component in `components/labs/index.tsx` and associate lesson IDs in `scripts/prepare.mjs`. A reset remounts the experiment. Put numerical functions in testable modules and use shared controls and scrollable tables. Keep column and row conventions explicit.
- Project metadata lives in `scripts/{beginner,intermediate,transformers,advanced}.mjs`. Each project ID maps to one script in `implementations/projects/`. Notebook code cells come from those scripts. Auditing notebook source equivalence and compilation leaves runtime behavior to separate tests.

## Site paths and releases

Next Link handles the configured base path. For raw file URLs, including downloads and workers, use `sitePath` from `lib/site.ts`. The Markdown parser prefixes local lesson links during preparation. Build and audit in the same environment with `NEXT_PUBLIC_BASE_PATH=/deep-learning-atlas` for GitHub Pages. The default build uses an empty prefix. The static export includes `.nojekyll` to retain Next.js assets. The separate `scripts/pages.mjs` command prepares a local deployment commit with only the required runtime assets and leaves publication to an explicit Git push.

## Python and guided lines

`components/Code.tsx` sends only browser-compatible Python and NumPy examples to a fresh module worker. The reader terminates it on cancellation, reset, tab change, unmount or timeout at 30 seconds. `public/python-worker.js` limits printed output to 12,000 characters. PyTorch and TensorFlow downloads require local execution.

`scripts/guides.mjs` binds explanations to unique single-line statements in selected original examples. The build fails on an ambiguous or missing statement. For the unchanged examples the worker adds a watch immediately after each matched statement in its private working copy. It formats values at that moment to preserve mutable gradient history. The reader shows the first evaluation, with time labels in execution order for the three-step recurrent examples. A changed editor buffer bypasses all watches. Copied and downloaded code contains no instrumentation. Add a browser check whenever extending this set. Keep captures small.

## Verification boundaries

Vitest tests numerical simulations and generator helpers. Pytest exercises Python examples, including optional framework parity. Playwright checks a local static export using `scripts/serve.py`. `scripts/audit.py` checks exported links, anchors and assets, and compares generated Python and notebook sources. These automated checks provide evidence for specific behaviors. Editorial, accessibility, bibliography and curriculum review remain distinct tasks.

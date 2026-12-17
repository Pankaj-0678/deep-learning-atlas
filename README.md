# Deep Learning Atlas

[Open the interactive textbook](https://pankaj-0678.github.io/deep-learning-atlas/) · [Curriculum](https://pankaj-0678.github.io/deep-learning-atlas/curriculum/) · [Interactive labs](https://pankaj-0678.github.io/deep-learning-atlas/labs/)

An in-progress, static textbook built around worked examples, interactive experiments and downloadable Python. Start at [the brief](docs/brief.txt) for scope, [the curriculum](CURRICULUM.md) for coverage and [the verification record](IMPLEMENTATION_STATUS.md) for evidence. A published lesson is an implementation milestone. Review and completion are tracked separately.

## Work locally

Use PowerShell with Node 24, npm and Python 3.11. Run commands from the repository root. For a fresh checkout with package access, install the lockfile with `npm.cmd ci`. The dev and build scripts stage Pyodide and its NumPy wheel under `public/runtime/` on first use. The scripts reuse existing files offline and verify the wheel against the Pyodide lockfile.

```powershell
npm.cmd run dev
```

Open [the local reader](http://127.0.0.1:3000/). After editing lessons, Python or project data, regenerate with `node scripts/prepare.mjs` and restart the dev process. See [architecture](ARCHITECTURE.md) for source and output locations.

## Check a release locally

The Python suite needs NumPy and pytest. Use a Python environment with PyTorch and TensorFlow for framework comparisons and scikit-learn for the handwritten digits project. Some tests skip when an optional library is absent. Inspect the skip report. Browser tests require Playwright Chromium matching the lockfile, installable with `node_modules/.bin/playwright.cmd install chromium` if missing.

```powershell
node scripts/prepare.mjs
npm.cmd run typecheck
npm.cmd run lint
npm.cmd test
python -m pytest -q -rs
python -X utf8 scripts/smoke.py
npm.cmd run build
python scripts/audit.py
npm.cmd run e2e
```

For a separate check of the generated notebooks, use a local Python environment with `jupyter_client`, `ipykernel` and the project dependencies, then run `python -X utf8 scripts/notebooks.py` after building. This compares exported code cells against their trusted project sources before executing them. It resets the namespace between projects, keeps imported packages in memory and leaves the exported files unchanged.

Use `python scripts/serve.py` for a manual preview at [port 4173](http://127.0.0.1:4173/). Stop an old preview before browser tests to avoid checking a stale export. By default the output folder `out/` is built for the site root.

## GitHub Pages

The public project site uses the root of the `gh-pages` branch. Source lives on `main`. Updates to main do not publish automatically. For a new authorized release, start on the committed source revision. Fetch the existing deployment branch with `git fetch origin gh-pages:gh-pages` before preparing its successor.

```powershell
$env:NEXT_PUBLIC_BASE_PATH = "/deep-learning-atlas"
npm.cmd run build
python scripts/audit.py
node scripts/pages.mjs
git diff --stat origin/gh-pages gh-pages
git push origin gh-pages
Remove-Item Env:NEXT_PUBLIC_BASE_PATH
```

Check each command succeeds before continuing. The staging script uses a separate Git index. It leaves the working tree on main and only prepares a local commit. A normal development build regenerates root-relative links. Verify search, deep links, downloads and Python execution on the public site after deployment.

Progress is local to the browser and origin. Export it from My progress before changing origins or clearing site data. Run only trusted Python. A Web Worker isolates execution from the page's main thread but still has browser capabilities including network access.

// Prepare a Pages commit locally without checking out or pushing any branch.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const output = path.resolve("out");
const home = fs.readFileSync(path.join(output, "index.html"), "utf8");
if (!home.includes('href="/deep-learning-atlas/_next/') ||
    !fs.existsSync(path.join(output, ".nojekyll"))) {
  throw Error("Build with NEXT_PUBLIC_BASE_PATH=/deep-learning-atlas first.");
}
const temp = fs.mkdtempSync(path.join(os.tmpdir(), "atlas-pages-"));
const index = path.join(temp, "index");
const git = (...args) => execFileSync("git", args, {
  encoding: "utf8",
  env: { ...process.env, GIT_INDEX_FILE: index },
}).trim();
try {
  const source = git("rev-parse", "--short", "HEAD");
  const parent = git("branch", "--list", "gh-pages") ? git("rev-parse", "gh-pages") : "";
  const runtime = JSON.parse(fs.readFileSync(path.join(output, "runtime/pyodide-lock.json"), "utf8"));
  // Ignore locally cached runtime installers, debug consoles and source maps.
  const required = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm",
    "pyodide-lock.json", "python_stdlib.zip", runtime.packages.numpy.file_name];
  const treeOptions = ["-c", "core.autocrlf=false", "--work-tree=" + output];
  git(...treeOptions, "add", "-f", "--", ".", ":(exclude)runtime");
  git(...treeOptions, "add", "-f", "--", ...required.map(name => "runtime/" + name));
  const tree = git("write-tree");
  const commit = git("commit-tree", tree, ...(parent ? ["-p", parent] : []),
    "-m", "Publish Deep Learning Atlas from " + source);
  git("update-ref", "refs/heads/gh-pages", commit, parent);
  console.log("Prepared gh-pages at", commit);
} finally {
  if (fs.existsSync(index)) fs.unlinkSync(index);
  fs.rmdirSync(temp);
}

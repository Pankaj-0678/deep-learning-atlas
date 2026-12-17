// One fresh interpreter per run. The page enforces a wall-clock limit.
import { loadPyodide } from "./runtime/pyodide.mjs";
self.onmessage = async ({ data }) => {
  let output = "";
  function capture(s) {
    if (output.length < 12000)
      output += (s + "\n").slice(0, 12000 - output.length);
  }
  try {
    const py = await loadPyodide({
      indexURL: new URL("./runtime/", self.location.href).href,
      stdout: capture,
      stderr: capture,
    });
    if (data.numpy) await py.loadPackage("numpy");
    // Keep package loader messages separate from the learner's stdout.
    output = "";
    if (data.guide?.length) {
      // Snapshot the first evaluation only. Never rewrite edited code or downloads.
      const lines = data.source.split("\n");
      const readings = {};
      py.globals.set("__atlas_record", (line, value) => {
        readings[line].push(value);
      });
      for (const { line, variables, steps } of data.guide) {
        readings[line] = [];
        const indent = lines[line - 1].match(/^\s*/)[0];
        const fields = variables.map((v) => `"${v}": ${v}`).join(", ");
        lines[line - 1] +=
          `\n${indent}__atlas_watch(${line}, ${steps.length || 1}, {${fields}})`;
      }
      await py.runPythonAsync(`
__atlas_counts = {}
def __atlas_watch(line, limit, fields):
    n = __atlas_counts.get(line, 0)
    if n >= limit:
        return
    __atlas_counts[line] = n + 1
    rows = []
    for name, value in fields.items():
        shape = getattr(value, "shape", ())
        dims = " × ".join(map(str, shape)) or ("list" if isinstance(value, list) else "scalar")
        rows.append(f"{name} · {dims}\\n{value}")
    __atlas_record(line, "\\n".join(rows))
`);
      await py.runPythonAsync(lines.join("\n"));
      self.postMessage({ readings, output });
      return;
    }
    await py.runPythonAsync(data.source);
  } catch (error) {
    capture(String(error));
  }
  self.postMessage(
    output +
      (output.length === 12000
        ? "\nOutput limited to 12,000 characters."
        : "") || "Finished without printed output.",
  );
};

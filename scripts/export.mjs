import fs from "node:fs";
import path from "node:path";

// The 16.5 webpack exporter on Windows emits nested segment paths. The
// client requests the same segments joined by dots on every platform.
// Preserve the originals. Skip exports that already have the expected form.
export function stageSegments(root) {
  let added = 0;
  for (const name of fs.readdirSync(root, { recursive: true })) {
    if (!name.endsWith(".txt")) continue;
    const parts = name.split(path.sep);
    const start = parts.findIndex((part) => part.startsWith("__next."));
    if (start < 0 || start === parts.length - 1) continue;
    const original = path.join(root, name);
    const flat = path.join(
      root,
      ...parts.slice(0, start),
      parts.slice(start).join("."),
    );
    if (fs.existsSync(flat)) {
      if (!fs.readFileSync(original).equals(fs.readFileSync(flat)))
        throw Error("Conflicting exported segments for " + flat);
      continue;
    }
    fs.copyFileSync(original, flat);
    added++;
  }
  return added;
}

if (import.meta.main) {
  fs.writeFileSync("out/.nojekyll", "");
  console.log("Staged navigation segments:", stageSegments("out"));
}

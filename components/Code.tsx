"use client";
import { useEffect, useState, useRef } from "react";
import type { TraceStep, Variant } from "@/lib/types";
import { sitePath } from "@/lib/site";
import {
  Play,
  Download,
  Copy,
  RotateCcw,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
const names: Record<string, string> = {
  "pure-python": "Pure Python",
  numpy: "NumPy",
  pytorch: "PyTorch",
  keras: "TensorFlow / Keras",
};
const noGuide: TraceStep[] = [];
function Sample({ v }: { v: Variant }) {
  const guide = v.guide ?? noGuide;
  const start = guide[0]?.line ?? 1;
  const [src, edit] = useState(v.source),
    [editing, toggle] = useState(false),
    [output, show] = useState(""),
    [running, set] = useState(false),
    [copied, copy] = useState(false),
    [line, select] = useState(start);
  const [readings, record] = useState<Record<number, string[]>>({});
  const source = useRef<HTMLDivElement>(null);
  const index = guide.findIndex((step) => step.line === line),
    current = guide[index];
  useEffect(() => {
    const el = source.current;
    if (!el) return;
    const lines = el.querySelectorAll<HTMLElement>(".line");
    const node = lines[line - 1],
      panel = el.querySelector("pre");
    if (!node || !panel) return;
    for (const step of guide) lines[step.line - 1]?.classList.add("guided");
    node.classList.add("active");
    const offset =
      node.getBoundingClientRect().top - panel.getBoundingClientRect().top;
    if (offset < 0 || offset + node.offsetHeight > panel.clientHeight)
      panel.scrollTop += offset - panel.clientHeight / 2;
    return () => node.classList.remove("active");
  }, [line, editing, guide]);
  const worker = useRef<Worker | null>(null),
    timer = useRef<number | undefined>(undefined);
  const canRun = ["pure-python", "numpy"].includes(v.name);
  function terminate() {
    worker.current?.terminate();
    worker.current = null;
    clearTimeout(timer.current);
  }
  useEffect(() => () => terminate(), []);
  function stop(text: string) {
    terminate();
    set(false);
    show(text);
  }
  function run() {
    set(true);
    show("Starting a fresh Python worker…");
    record({});
    const w = new Worker(sitePath("/python-worker.js"), { type: "module" });
    worker.current = w;
    timer.current = window.setTimeout(
      () => stop("Stopped after 30 seconds."),
      30000,
    );
    w.onmessage = (e) => {
      if (worker.current !== w) return;
      if (e.data?.readings) record(e.data.readings);
      stop(String(e.data?.output ?? e.data).slice(0, 12100));
    };
    w.onerror = (e) =>
      stop(e.message || "Could not load Python. Check the runtime files.");
    w.postMessage({
      source: src,
      numpy: v.name === "numpy",
      guide: src === v.source ? guide : undefined,
    });
  }
  const lines = v.source.split("\n");
  const explanation =
    lines[line - 1]?.split("#")[1] ||
    lines[line - 2]?.trim().match(/^#(.*)/)?.[1];
  return (
    <div className="sample">
      <div className="flex wrap bar">
        <button
          onClick={async () => {
            await navigator.clipboard.writeText(src);
            copy(true);
            setTimeout(() => copy(false), 1800);
          }}
        >
          <Copy />
          {copied ? "Copied" : "Copy"}
        </button>
        <a
          href={
            src === v.source
              ? sitePath(v.path)
              : "data:text/plain;charset=utf-8," + encodeURIComponent(src)
          }
          download={v.path.split("/").pop()}
        >
          <Download />
          Download
        </a>
        {canRun && (
          <>
            <button onClick={() => toggle(!editing)} disabled={running}>
              {editing ? "View original" : "Edit"}
            </button>
            <button
              aria-label="Reset code"
              onClick={() => {
                stop("");
                record({});
                edit(v.source);
                toggle(false);
                select(start);
              }}
            >
              <RotateCcw />
              Reset
            </button>
          </>
        )}
      </div>
      {editing ? (
        <textarea
          aria-label="Python code"
          spellCheck={false}
          disabled={running}
          value={src}
          onChange={(e) => {
            edit(e.target.value);
            record({});
            show("");
          }}
        />
      ) : (
        <div
          className="source"
          ref={source}
          tabIndex={0}
          onClick={(e) => {
            const target = (e.target as HTMLElement).closest(".line");
            if (!target) return;
            select(
              Array.from(e.currentTarget.querySelectorAll(".line")).indexOf(
                target,
              ) + 1,
            );
          }}
          dangerouslySetInnerHTML={{ __html: v.html }}
        />
      )}
      {!editing && guide.length > 0 && (
        <section aria-label="Code walkthrough" className="walkthrough">
          <div className="flex">
            <button
              aria-label="Previous explanation"
              disabled={index <= 0}
              className="icon"
              onClick={() => select(guide[index - 1].line)}
            >
              <ChevronLeft />
            </button>
            <select
              aria-label="Explained line"
              value={current?.line ?? ""}
              onChange={(e) => select(+e.target.value)}
            >
              {!current && (
                <option disabled value="">
                  Choose a highlighted line
                </option>
              )}
              {guide.map((step) => (
                <option key={step.line} value={step.line}>
                  {step.line} · {step.title}
                </option>
              ))}
            </select>
            <button
              aria-label="Next explanation"
              disabled={index === guide.length - 1}
              className="icon"
              onClick={() => select(guide[index + 1].line)}
            >
              <ChevronRight />
            </button>
          </div>
          {current && (
            <div aria-live="polite">
              <p>
                <code>{lines[line - 1].trim()}</code>
              </p>
              <p>{current.explanation}</p>
              {readings[line]?.length ? (
                <>
                  <small>First pass · captured after line {line}</small>
                  <div className="snapshots">
                    {readings[line].map((value, i) => (
                      <pre key={i}>
                        {current.steps.length > 0 && (
                          <b>
                            Time {current.steps[i]}
                            {"\n"}
                          </b>
                        )}
                        {value}
                      </pre>
                    ))}
                  </div>
                </>
              ) : (
                <small>
                  {src === v.source
                    ? "Run Python to inspect the values at each guided line."
                    : "Reset code to capture values from the original example."}
                </small>
              )}
            </div>
          )}
        </section>
      )}
      {!editing && !current && explanation && (
        <p>
          Line {line} · {explanation}
        </p>
      )}
      {canRun ? (
        <>
          <div className="flex wrap">
            <button
              className="btn primary"
              onClick={() => (running ? stop("Cancelled.") : run())}
            >
              <Play />
              {running ? "Cancel" : "Run Python"}
            </button>
            <small>
              {!editing && src !== v.source
                ? "Runs your edited version. Select Edit to see it."
                : "In this browser · 30 s limit"}
            </small>
          </div>
          {output && (
            <pre role="status" className="output">
              {output}
            </pre>
          )}
        </>
      ) : (
        <p>
          Run locally with Python and{" "}
          {v.name === "keras" ? "TensorFlow" : "PyTorch"}. Download the script,
          then run <code>python {v.path.split("/").pop()}</code>.
        </p>
      )}
    </div>
  );
}
export function Code({ variants }: { variants: Variant[] }) {
  const [tab, set] = useState(0);
  return (
    <section id="code">
      <h2>Try the code</h2>
      <div className="flex wrap tabs">
        {variants.map((v, i) => (
          <button key={v.name} aria-pressed={tab === i} onClick={() => set(i)}>
            {names[v.name]}
          </button>
        ))}
      </div>
      <Sample key={tab} v={variants[tab]} />
    </section>
  );
}

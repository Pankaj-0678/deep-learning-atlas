"""Run the current build's project cells in a local Python kernel.

Requires jupyter_client, ipykernel and the project dependencies. Run only
against trusted, locally generated project notebooks. No outputs are saved.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import KernelManager


ROOT = Path(__file__).resolve().parents[1]


def execute(client, code):
    messages = []
    reply = client.execute_interactive(
        code, store_history=False, allow_stdin=False, timeout=120,
        output_hook=messages.append,
    )
    result = reply["content"]
    if result["status"] != "ok":
        raise RuntimeError(f"{result.get('ename')}: {result.get('evalue')}")
    return any(msg["msg_type"] in ("stream", "display_data", "execute_result")
               for msg in messages)


def run_projects(client):
    projects = json.loads((ROOT / "generated/projects.json").read_text(encoding="utf8"))
    for project in projects:
        name = project["id"]
        path = ROOT / "out/notebooks" / (name + ".ipynb")
        notebook = json.loads(path.read_text(encoding="utf8"))
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        script = (ROOT / "implementations/projects" / (name + ".py")).read_text(encoding="utf-8-sig")
        if len(cells) != 1 or cells[0]["source"] != script:
            raise ValueError(f"{name}: rebuild and check notebook source before execution")
        print("Running", name, flush=True)
        execute(client, "%reset -f")
        if not execute(client, cells[0]["source"]):
            raise RuntimeError(f"{name}: no output from the project cell")
    print(len(projects), "project notebooks executed with output")


def main():
    kernel = KernelManager(kernel_name="python3")
    kernel.kernel_spec.argv[0] = sys.executable
    with TemporaryDirectory() as directory:
        kernel.start_kernel(cwd=directory, extra_arguments=["--HistoryManager.hist_file=:memory:"])
        try:
            client = kernel.client()
            client.start_channels()
            try:
                client.wait_for_ready(timeout=60)
                run_projects(client)
            finally:
                client.stop_channels()
        finally:
            kernel.shutdown_kernel(now=True)


if __name__ == "__main__":
    main()

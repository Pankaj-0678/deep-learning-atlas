"""Exercise every trusted lesson and project entry point after preparation.

Run with the local benchmark environment. Each script gets fresh globals and
a disposable working directory. Library imports are shared within this run.
"""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import traceback


ROOT = Path(__file__).resolve().parents[1]


def records(name):
    return json.loads((ROOT / "generated" / f"{name}.json").read_text(encoding="utf8"))


def examples():
    for lesson in records("index"):
        for variant in records(lesson["id"])["code"]:
            yield ROOT / "public" / variant["path"].lstrip("/")
    for project in records("projects"):
        yield ROOT / "public" / "examples" / f"{project['id']}-project.py"


if __name__ == "__main__":
    paths = list(examples())
    failed = []
    for path in paths:
        try:
            with TemporaryDirectory() as directory, chdir(directory), redirect_stdout(StringIO()) as printed:
                runpy.run_path(str(path), run_name="__main__")
            if not printed.getvalue().strip():
                raise ValueError("The example displayed no results")
        except (Exception, SystemExit):
            traceback.print_exc()
            failed.append(path.name)
        else:
            print("OK", path.name, flush=True)
    print(len(paths) - len(failed), "of", len(paths), "entry points ran and printed results")
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))

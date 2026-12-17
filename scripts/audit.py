"""Validate the exported route tree, linked assets and notebook sources."""
import json
import os
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.ids = set()

    def handle_starttag(self,tag,attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag in ("a","script","link","img"):
            self.urls.append(a.get("href") or a.get("src") or "")

root = Path("out").resolve()
base_path = os.environ.get("NEXT_PUBLIC_BASE_PATH", "")
if not (root/"index.html").is_file():
    raise SystemExit("Build the static export before auditing.")
errors = []
pages = {}
for segment in root.rglob("__PAGE__.txt"):
    folder = next((p for p in segment.parents if p.name.startswith("__next.")), None)
    if folder:
        expected = folder.parent / ".".join(segment.relative_to(folder.parent).parts)
        if not expected.is_file() or expected.read_bytes() != segment.read_bytes():
            errors.append(f"Missing or stale client navigation file {expected.relative_to(root)}")
for page in root.rglob("index.html"):
    parser = Links()
    html = page.read_text(encoding="utf8")
    parser.feed(html)
    pages[page] = parser
    if 'katex-error' in html:
        errors.append(f"{page} invalid formula")
for page, tree in pages.items():
    for url in tree.urls:
        u = urlsplit(url)
        if not url or u.scheme or u.netloc:
            continue
        path = unquote(u.path)
        if base_path and path.startswith("/"):
            if not path.startswith(base_path + "/"):
                errors.append(f"{page.relative_to(root)} outside {base_path} -> {url}")
                continue
            path = path[len(base_path):]
        dst = (root / path[1:] if path.startswith("/") else page.parent / path).resolve() if path else page
        if dst.is_dir():
            dst /= "index.html"
        if not dst.is_file() or (u.fragment and dst in pages and u.fragment not in pages[dst].ids):
            errors.append(f"{page.relative_to(root)} -> {url}")

for name, subdir in [("index","lessons"),("projects","projects")]:
    for row in json.loads(Path(f"generated/{name}.json").read_text(encoding="utf8")):
        slug = row["id"]
        assert root / subdir / slug / "index.html" in pages, slug
        if subdir=="projects":
            nb=json.loads((root/"notebooks"/f"{slug}.ipynb").read_text(encoding="utf8"))
            code=nb["cells"][1]["source"]
            download=(root/"examples"/f"{slug}-project.py").read_text(encoding="utf-8-sig")
            assert code==download==Path(f"implementations/projects/{slug}.py").read_text(encoding="utf-8-sig"), slug
            compile(code,slug,'exec')
        else:
            for variant in json.loads(Path(f"generated/{slug}.json").read_text(encoding="utf8"))["code"]:
                path=root/variant["path"][1:]
                original=Path("implementations")/variant["name"]/f"{slug}.py"
                assert path.read_text(encoding="utf8").rstrip()==variant["source"]==original.read_text(encoding="utf-8-sig").rstrip(), path
                compile(variant["source"],str(path),"exec")
search=json.loads((root/"search.json").read_text(encoding="utf8"))
lessons=json.loads(Path("generated/index.json").read_text(encoding="utf8"))
assert sorted(row["id"] for row in search)==sorted(row["id"] for row in lessons)
assert {p.stem for p in Path("content").glob("*.md")}=={row["id"] for row in lessons}
for card in lessons:
    for lab in card["labs"]:
        assert root/"labs"/str(lab)/"index.html" in pages, lab
for group in json.loads(Path("content/mastery.json").read_text(encoding="utf8")):
    assert f"practice-{group['module']}" in pages[root/"mastery"/"index.html"].ids
print(len(pages),"index pages checked.",len(errors),"errors.")
if errors:
    raise SystemExit("\n".join(errors))

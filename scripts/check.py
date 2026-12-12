"""Check generated HTML references, assets and every CPU lab. Run via npm test."""
from html.parser import HTMLParser
from pathlib import Path
import json
import re
import subprocess
import sys
from urllib.parse import urlsplit, unquote
from xml.etree import ElementTree

root = Path(__file__).resolve().parents[1]
site = root / "dist"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if "id" in data:
            assert data["id"] not in self.ids, data["id"]
            self.ids.add(data["id"])
        for key in ("href", "src"):
            if key in data:
                self.links.append(data[key])


def check_site():
    docs = list((root / "docs").glob("*.md"))
    assert docs
    parsed = {}
    for page in site.glob("*.html"):
        html = page.read_text()
        parser = Links()
        parser.feed(html)
        parsed[page.name] = parser
        if page.stem[0].isdigit():
            assert 'class="flow"' in html and "延伸阅读" in html, page
            assert "katex-error" not in html and "FLOW::" not in html, page
    units = sorted(d for d in docs if d.name.startswith("09-"))
    questions = [q for file in sorted((root / "scripts").glob("quiz-*.json"))
                 for q in json.loads(file.read_text())]
    assert len(questions) == len(units) > 0
    for unit, question in zip(units, questions):
        assert len(set(question["options"])) == 3 and 0 <= question["answer"] < 3
        assert question["why"] and question["prompt"]
        assert "quiz" in parsed[unit.stem + ".html"].ids
        lab = unit.stem[:5].replace("-", "_") + "_"
        assert f"../examples/{lab}" in unit.read_text(), unit
        assert unit.stem + ".html#quiz" in parsed["research.html"].links
    print(f"Verified {len(units)} guided studies and quizzes")
    figures = [item for item in (site / "figures").iterdir() if item.is_file()]
    gallery = parsed["figures.html"]
    assert figures and "LLM-Atlas.pdf" in gallery.links
    with (site / "LLM-Atlas.pdf").open("rb") as pdf:
        assert pdf.read(5) == b"%PDF-"
    for item in figures:
        assert item.relative_to(site).as_posix() in gallery.links, item
        assert "fig-" + item.stem in gallery.ids, item
        assert any(link.endswith(".html#img-" + item.stem) for link in gallery.links), item
    print(f"Verified {len(figures)} illustrations, lesson links and PDF availability")
    for doc in docs:
        assert doc.stem + ".html" in parsed
        body = doc.read_text()
        assert "```mermaid" in body and body.count("```") >= 4, doc
        for path in re.findall(r"\]\(([^)]+)\)", body):
            if not urlsplit(path).scheme:
                assert (doc.parent / path).is_file(), (doc, path)
    for page, info in parsed.items():
        for value in info.links:
            link = urlsplit(value)
            if link.scheme:
                assert link.scheme == "https", value
                continue
            name = unquote(link.path) or page
            assert (site / name).is_file(), (page, value)
            if link.fragment:
                assert link.fragment in parsed[name].ids, (page, value)
    for svg in site.rglob("*.svg"):
        ElementTree.parse(svg)
    print(f"Verified {len(parsed)} pages and local links", flush=True)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Python assertions must be enabled")
    check_site()
    labs = sorted((root / "examples").glob("*.py"))
    assert labs
    for lab in labs:
        print(f"\n--- {lab.name} ---", flush=True)
        subprocess.run([sys.executable, str(lab)], check=True, cwd=root, timeout=120)
    print(f"Passed {len(labs)} CPU labs")

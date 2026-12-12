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
    basic = sorted(d for d in docs if not d.name.startswith("09-"))
    exercises = [q for file in sorted((root / "scripts").glob("practice-*.json"))
                 for q in json.loads(file.read_text())]
    assert [q["id"] for q in exercises] == [d.stem for d in basic]
    units = sorted(d for d in docs if d.name.startswith("09-"))
    questions = [q for file in sorted((root / "scripts").glob("quiz-*.json"))
                 for q in json.loads(file.read_text())]
    assert len(questions) == len(units) > 0
    assert len({q["prompt"] for q in exercises + questions}) == len(docs)
    for doc, question in zip(basic + units, exercises + questions):
        choices = question["options"]
        assert len(choices) == len(set(choices)) == 3 and all(choices), doc
        assert question["answer"] in range(3) and question["why"] and question["prompt"], doc
        assert "quiz" in parsed[doc.stem + ".html"].ids, doc
        assert doc.stem + ".html#quiz" in parsed["practice.html"].links, doc
    for unit in units:
        lab = unit.stem[:5].replace("-", "_") + "_"
        assert f"../examples/{lab}" in unit.read_text(), unit
        assert unit.stem + ".html#quiz" in parsed["research.html"].links
    print(f"Verified {len(docs)} quizzes, including {len(units)} guided studies")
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
    linked_labs = set()
    for doc in docs:
        assert doc.stem + ".html" in parsed
        body = doc.read_text()
        related = set(re.findall(r"\]\(\.\./examples/([\w-]+\.py)\)", body))
        assert related, f"No CPU experiment linked from {doc}"
        linked_labs.update(related)
        assert "```mermaid" in body and body.count("```") >= 4, doc
        for path in re.findall(r"\]\(([^)]+)\)", body):
            if not urlsplit(path).scheme:
                assert (doc.parent / path).is_file(), (doc, path)
    assert linked_labs == {file.name for file in (root / "examples").glob("*.py")}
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

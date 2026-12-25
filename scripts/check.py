"""Check generated HTML references, assets and every CPU lab. Run via npm test."""
from graphlib import TopologicalSorter
from html.parser import HTMLParser
from pathlib import Path
from runpy import run_path
import json
import re
import subprocess
import sys
from urllib.parse import urlsplit, unquote
from xml.etree import ElementTree
from zipfile import ZipFile
from tempfile import TemporaryDirectory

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


def check_reading(docs, parsed):
    prereqs = {}
    readme = (root / 'README.md').read_text(encoding="utf-8")
    for doc in docs:
        assert f'](docs/{doc.name})' in readme, doc
        src = doc.read_text(encoding="utf-8")
        intro = src.split('```mermaid')[0]
        for label in ['30 秒直觉', '核心问题', '先修']:
            assert intro.count(f'> **{label}**') == 1, doc
        prior = intro.split('> **先修**')[1]
        prereqs[doc.name] = re.findall(r'\]\(([\w-]+\.md)\)', prior)
        assert doc.name.startswith('00-01-') or prereqs[doc.name], doc
        html = (site / (doc.stem + '.html')).read_text(encoding="utf-8")
        widgets = re.findall(r'<!-- explore (\w+) -->', src)
        assert widgets == re.findall(r'data-experiment="(\w+)"', html), doc
        if widgets:
            assert len(widgets) == 1 and 'explore.js' in parsed[doc.stem + '.html'].links, doc
        assert html.count('class="intuition"') == 1, doc
        assert 'data-limit="1"' in html and 'data-limit="3"' in html, doc
        assert 'data-depth="1"' in html, doc
        for tag, level in re.findall(r'<(h[23]) data-depth="(\d)"', html):
            if tag == 'h2':
                parent = int(level)
            else:
                assert int(level) >= parent, f'Orphaned subsection at reduced depth: {doc}'
        if doc.name.startswith('06-'):
            assert '/AIinfra/blob/' in src.split('## 延伸阅读')[-1], doc
    assert set(TopologicalSorter(prereqs).static_order()) == set(prereqs)
    for name in ['route', 'pipeline', 'glossary', 'gpu', 'challenges']:
        assert f'{name}.html' in parsed['index.html'].links
    print(f"Verified reading levels and prerequisites for {len(docs)} lessons")


def check_training_data(directory):
    # Independent scripts share a toy vocabulary. Check the actual unpadded inputs,
    # labels and inference prefixes in the download, not only the target counts.
    data = run_path(str(Path(directory, 'examples/02_chat_packing.py')))
    train = run_path(str(Path(directory, 'examples/08_train_step.py')))
    for text, (question, answer) in zip(train['ROWS'], [('甲', '一'), ('乙', '二一')], strict=True):
        chat = [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}]
        ids, supervised = data['render'](chat)
        prompt, _ = data['render'](chat[:1], generate=True)
        row = train['encode'](text)
        assert row['input_ids'] == ids.tolist()
        assert row['labels'] == [int(t) if keep else data['IGNORE'] for t, keep in zip(ids, supervised)]
        assert prompt.tolist() == row['input_ids'][:int(supervised.argmax())]


def check_packs(docs, parsed):
    exercises = json.loads((root / 'challenges/catalog.json').read_text(encoding="utf-8"))
    assert {q['lesson'][:2] for q in exercises} == {doc.name[:2] for doc in docs}
    for item in exercises:
        anchor = 'drill-' + item['id']
        assert anchor in parsed['challenges.html'].ids
        assert 'challenges.html#' + anchor in parsed[item['lesson'] + '.html'].links
    # Run the actual downloads in isolation. A missing dependency must not be
    # silently supplied by another file in the repository.
    for name, command in [('challenges', ['challenges/check.py', '--reference']),
                          ('gpu', ['gpu_labs/selfcheck.py']), ('pipeline', None)]:
        with TemporaryDirectory() as directory, ZipFile(site / (name + '.zip')) as archive:
            assert name + '.zip' in parsed[name + '.html'].links
            for key in archive.namelist():
                assert not Path(key).is_absolute() and '..' not in Path(key).parts
                assert archive.read(key) == (root / key).read_bytes(), key
            archive.extractall(directory)
            if name == 'pipeline':
                check_training_data(directory)
                labs = sorted(Path(directory, 'examples').glob('*.py'))
                assert len(list(Path(directory, 'docs').glob('*.md'))) == 7
                assert len(list(Path(directory, 'docs/figures').glob('*.svg'))) == 7
                assert len(labs) == 7 and 'gpu_labs/verify_export.py' in archive.namelist()
                for lab in labs:
                    subprocess.run([sys.executable, str(lab)], cwd=directory, check=True, timeout=60,
                                   stdout=subprocess.DEVNULL)
            else:
                if name == 'gpu':
                    assert 'examples/08_train_step.py' in archive.namelist()
                subprocess.run([sys.executable, *command], cwd=directory, check=True, timeout=60)


def check_site():
    docs = list((root / "docs").glob("*.md"))
    assert docs
    parsed = {}
    for page in site.glob("*.html"):
        html = page.read_text(encoding="utf-8")
        parser = Links()
        parser.feed(html)
        parsed[page.name] = parser
        if page.stem[0].isdigit():
            assert 'class="flow"' in html and "延伸阅读" in html, page
            assert "katex-error" not in html and "FLOW::" not in html, page
    check_reading(docs, parsed)
    check_packs(docs, parsed)
    basic = sorted(d for d in docs if not d.name.startswith("09-"))
    exercises = [q for file in sorted((root / "scripts").glob("practice-*.json"))
                 for q in json.loads(file.read_text(encoding="utf-8"))]
    assert [q["id"] for q in exercises] == [d.stem for d in basic]
    units = sorted(d for d in docs if d.name.startswith("09-"))
    questions = [q for file in sorted((root / "scripts").glob("quiz-*.json"))
                 for q in json.loads(file.read_text(encoding="utf-8"))]
    assert len(questions) == len(units) > 0
    assert len({q["prompt"] for q in exercises + questions}) == len(docs)
    for doc, question in zip(basic + units, exercises + questions):
        assert question.get("id", doc.stem) == doc.stem, doc
        choices = question["options"]
        assert len(choices) == len(set(choices)) == 3 and all(choices), doc
        assert question["answer"] in range(3) and question["why"] and question["prompt"], doc
        assert "quiz" in parsed[doc.stem + ".html"].ids, doc
        assert doc.stem + ".html#quiz" in parsed["practice.html"].links, doc
    for unit in units:
        lab = unit.stem[:5].replace("-", "_") + "_"
        assert f"../examples/{lab}" in unit.read_text(encoding="utf-8"), unit
        assert unit.stem + ".html#quiz" in parsed["research.html"].links
    print(f"Verified {len(docs)} quizzes, including {len(units)} guided studies")
    figures = [item for item in (site / "figures").iterdir() if item.is_file()]
    gallery = parsed["figures.html"]
    assert figures and "LLM-Atlas.pdf" in gallery.links
    # The Chromium handbook exports one literal lesson URI per illustration.
    # Test the URLs, so a stale PDF cannot pass just because it opens.
    pdf = (site / "LLM-Atlas.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-")
    pdf_links = re.findall(rb'/URI\s*\(https://cs-w0r1d\.github\.io/LLM/([^)]*#img-[^)]*)\)', pdf)
    lessons = [link for link in gallery.links if '.html#img-' in link]
    assert len(figures) == len(lessons)
    assert [link.decode('ascii') for link in pdf_links] == lessons, "Rebuild the handbook with scripts/handbook.py"
    for item in figures:
        assert item.relative_to(site).as_posix() in gallery.links, item
        assert "fig-" + item.stem in gallery.ids, item
        assert any(link.endswith(".html#img-" + item.stem) for link in gallery.links), item
    illustrated = {link.split('#')[0] for link in lessons}
    print(f"Verified {len(figures)} illustrations and PDF links across {len(illustrated)} lessons")
    linked_labs = set()
    for doc in docs:
        assert doc.stem + ".html" in parsed
        body = doc.read_text(encoding="utf-8")
        related = set(re.findall(r"\]\(\.\./examples/([\w-]+\.py)\)", body))
        assert related, f"No CPU experiment linked from {doc}"
        linked_labs.update(related)
        assert "```mermaid" in body and body.count("```") >= 4, doc
        for path in re.findall(r"\]\(([^)]+)\)", body):
            if not urlsplit(path).scheme:
                assert (doc.parent / urlsplit(path).path).is_file(), (doc, path)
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

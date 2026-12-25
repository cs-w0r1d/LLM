"""Bundle course downloads and compute the scheduling examples."""
import json
import re
from pathlib import Path
from runpy import run_path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
for folder, target in [('challenges', 'challenges'), ('gpu_labs', 'gpu')]:
    source = ROOT / folder
    with ZipFile(ROOT / 'dist' / f'{target}.zip', 'w') as bundle:
        for path in sorted(source.iterdir()):
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix not in {'.py', '.svg'} and path.name not in {'README.md', 'catalog.json'} and not path.match('requirements-*.txt'):
                continue
            key = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            out = ROOT / 'dist' / key
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            bundle.writestr(ZipInfo(key), data, compress_type=ZIP_DEFLATED)
        if folder == 'gpu_labs':
            key = 'examples/08_train_step.py'
            bundle.writestr(ZipInfo(key), (ROOT / key).read_bytes(), compress_type=ZIP_DEFLATED)
        if folder == 'challenges':
            bundle.writestr(ZipInfo('requirements.txt'), (ROOT / 'requirements.txt').read_bytes())

# Build the offline route from its links so the lessons and samples stay together.
guide = (ROOT / 'guides/pipeline.md').read_text(encoding='utf-8')
files = set(re.findall(r'\]\(\.\./(docs/[\w-]+\.md|examples/[\w-]+\.py)\)', guide))
for doc in sorted(files):
    if doc.startswith('docs/'):
        lesson = (ROOT / doc).read_text(encoding='utf-8')
        files.update('docs/' + s for s in re.findall(r'\]\((figures/[\w-]+\.svg)\)', lesson))
with ZipFile(ROOT / 'dist/pipeline.zip', 'w') as bundle:
    for key in ['requirements.txt', 'guides/pipeline.md', 'gpu_labs/README.md',
                'gpu_labs/verify_export.py', 'gpu_labs/preflight.py', 'gpu_labs/requirements-v1.txt',
                *sorted(files)]:
        path = ROOT / key
        assert path.is_file() and not path.is_symlink()
        bundle.writestr(ZipInfo(key), path.read_bytes(), compress_type=ZIP_DEFLATED)

simulate = run_path(str(ROOT / 'examples/06_vllm_scheduler.py'))['simulate']
traces = {limit: simulate(budget=limit) for limit in range(1, 9)}
(ROOT / 'dist/schedule.json').write_text(json.dumps(traces, separators=(',', ':')), encoding='utf-8')

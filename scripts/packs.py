"""Bundle the two optional lab tracks. Include only checked-in course file types."""
from pathlib import Path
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
        if folder == 'challenges':
            bundle.writestr(ZipInfo('requirements.txt'), (ROOT / 'requirements.txt').read_bytes())

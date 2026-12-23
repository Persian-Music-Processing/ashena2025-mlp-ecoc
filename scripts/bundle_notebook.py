"""Refresh or verify the offline source bundle in the Kaggle notebook."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/ashena2025_mlp_ecoc_kaggle.ipynb'
START = '# Begin generated offline bundle'
END = '# End generated offline bundle'


def bundle():
    paths = [
        *sorted((ROOT / 'src/mlp_ecoc').glob('*.py')),
        ROOT / 'configs/default.yaml',
        ROOT / 'configs/ablations.yaml',
        ROOT / 'scripts/relabel_nava.py',
        ROOT / 'scripts/train.py',
        ROOT / 'scripts/evaluate.py',
    ]
    files = {p.relative_to(ROOT).as_posix(): p.read_text(encoding='utf8') for p in paths}
    data = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    encoded = base64.b64encode(zlib.compress(data, 9)).decode()
    chunks = [f'    "{s}"' for s in textwrap.wrap(encoded, 100)]
    return '\n'.join([START, f"revision = '{hashlib.sha256(data).hexdigest()}'",
                      'payload = (', *chunks, ')', END])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    nb = json.loads(NOTEBOOK.read_text(encoding='utf8'))
    cell, = [c for c in nb['cells'] if START in ''.join(c['source'])]
    source = ''.join(cell['source'])
    new = source[:source.index(START)] + bundle() + source[source.index(END) + len(END):]
    if args.check:
        if source != new:
            raise SystemExit('Run python scripts/bundle_notebook.py to update the notebook.')
        return
    cell['source'] = new.splitlines(keepends=True)
    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()

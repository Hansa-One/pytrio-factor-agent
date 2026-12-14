"""Verify packaged datasets or rebuild selected data from pinned ModelScope sources.

Default check uses only stdlib. No mode calls a model service or submits training.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SFT = ROOT / 'reproduce/alpha101_sft'
RL = ROOT / 'reproduce/feedback_rl'
INTENT = SFT / 'corpora/alpha-intent-v1'
REVISION = ROOT / 'corpora/revision-accept-v1'
WORK = ROOT / 'work'


def verify(reference, candidate):
    manifest = json.loads((reference / 'manifest.json').read_text(encoding='utf-8'))
    for name, spec in manifest['files'].items():
        expected = spec['sha256'] if isinstance(spec, dict) else spec
        data = (candidate / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'checksum mismatch: {candidate / name}')
        print(reference.name, name, len(data.splitlines()), 'rows OK', flush=True)


def run(*args, cwd=ROOT):
    subprocess.run([sys.executable, *args], cwd=cwd, check=True)


def prepare_panel(name, start, end):
    run('-m', 'quant_tutorial.cli', 'prepare', '--cache', 'work/revision-cache',
        '--output', f'work/{name}', '--start', start, '--end', end, '--workers', '4')


def rebuild():
    WORK.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        generated = Path(tmp)
        run('-m', 'quant_tutorial.corpus', 'build', generated / 'intent', cwd=SFT)
        verify(INTENT, generated / 'intent')
        prepare_panel('revision-train-2022', '2022-03-01', '2022-06-27')
        run('-m', 'quant_tutorial.revision_training', '--output', generated / 'revision')
        verify(REVISION, generated / 'revision')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='check', choices=['check', 'case', 'all', 'rebuild', 'transfer'],
                        help='check packaged files; case: 2023 candles; all: case plus RL and five windows; rebuild: regenerate both packaged corpora')
    mode = parser.parse_args().mode
    verify(INTENT, INTENT)
    verify(REVISION, REVISION)
    if mode == 'transfer':
        prepare_panel('review-transfer', '2023-11-01', '2025-01-27')
        run('-m', 'quant_tutorial.review_transfer')
    if mode == 'rebuild':
        rebuild()
    if mode in ('case', 'all'):
        run('prepare.py', 'eval', cwd=RL)
        run('-m', 'quant_tutorial.volume_case')
    if mode == 'all':
        run('prepare.py', 'train', cwd=RL)
        prepare_panel('self-edit-v1', '2024-11-01', '2026-04-30')
        run('-m', 'quant_tutorial.self_edit')
        run('-m', 'quant_tutorial.review_lab', '--rebuild')
        run('-m', 'quant_tutorial.style_lab', '--rebuild')
    print(f'{mode}: verified')


if __name__ == '__main__':
    main()

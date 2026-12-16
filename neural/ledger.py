"""Integrity boundary for resumable production training, independent of working path."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from storage import W, sha, contract

PATH = W / 'pipeline.json'
SCRIPTS = (
    'teacher.py', 'nets.py', 'rank.py', 'experts.py', 'rolling.py', 'prepare_raw.py',
    'inputs.py', 'infer.py',
    'ledger.py',
)


def sources():
    base = Path('neural').resolve().parent
    versions = contract() | {f'neural/{name}': sha(base / 'neural' / name) for name in SCRIPTS}
    for name in ['requirements.txt', 'run.sh', 'independent/export.py', 'independent/check.py',
                 'neural/cache.sha256']:
        versions[name] = sha(base / name)
    return versions


def fingerprint(path):
    # Limit disk traffic while validating an entire cold cache after restart.
    digest = hashlib.sha256()
    size = path.stat().st_size
    with path.open('rb') as file:
        while block := file.read(4 << 20):
            digest.update(block)
            if size > (4 << 20):
                os.posix_fadvise(file.fileno(), file.tell() - len(block), len(block),
                                 os.POSIX_FADV_DONTNEED)
                time.sleep(len(block) / (100 << 20))
    return {'sha256': digest.hexdigest(), 'size': size}


def day_files(day):
    suffixes = ['train', 'cols', 'labels']
    if day <= 22:
        suffixes += ['teacher', 'teacher.json']
    return [W / f'{day}.{suffix}' for suffix in suffixes]


def save(obj):
    tmp = PATH.with_suffix('.new')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(PATH)


def check_teacher(day):
    sig = json.loads((W / f'{day}.teacher.json').read_text())['signature']
    last = min(sig['days'])
    if not (sig['d'] == day < last and sig['days'] == list(range(27, last - 1, -1))
            and sig['model'] == sha(W / f't{last}.pt')
            and sig['script'] == sha('neural/teacher.py')):
        raise RuntimeError(f'wrong or stale OOF teacher on day {day}')


def verify(obj):
    for key, record in obj['days'].items():
        day = int(key)
        for file in day_files(day):
            if not file.exists() or fingerprint(file) != record[file.name]:
                raise RuntimeError(f'bad persisted input {file}, start clean')
        if day <= 22:
            check_teacher(day)
    for day in range(1, 23):
        # A crash can leave an uncommitted sidecar without the OOF matrix.
        meta = W / f'{day}.teacher.json'
        if str(day) not in obj['days'] and meta.exists() and not (W / f'{day}.teacher').exists():
            meta.replace(W / f'{day}.orphan')
    for file in W.glob('*_*_*.json'):
        info = json.loads(file.read_text())
        sides = [0, 1] if info['variant'] == 'baseline' else [2]
        if not all((W / f"{info['tag']}.{i}.cbm").is_file() for i in sides):
            file.replace(file.with_suffix('.orphan'))


def main(action):
    versions = sources()
    if not PATH.exists():
        if any(W.glob('*.train')) or any(W.glob('*.pt')) or any(W.glob('*.cbm')):
            raise RuntimeError('unversioned training cache')
        save(dict(sources=versions, days={}))
    obj = json.loads(PATH.read_text())
    if obj['sources'] != versions:
        raise RuntimeError('changed sources, start a new fit directory')
    if action == 'verify':
        verify(obj)
        return
    day = int(action)
    if not 1 <= day <= 27:
        raise ValueError(day)
    if str(day) not in obj['days']:
        if day <= 22:
            check_teacher(day)
        obj['days'][str(day)] = {path.name: fingerprint(path) for path in day_files(day)}
        save(obj)


if __name__ == '__main__':
    main(sys.argv[1])

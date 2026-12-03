"""Code snapshots (host side): every measurement and every agent turn runs on a FIXED, read-only copy of the code of
its export tree, named by the code's digest, so that a refresh of the tree during or between tasks cannot change the
code a task runs, and the digest a task records is the code it ran.

  digest(root)                 SHA-256 over every file under root's code directories (CODE_DIRS), names and contents
                               (kit_env.json and code_digest.txt are not code)
  snapshot(tree, into)         -> (digest, path): the code directories of `tree` copied to <into>/<digest>-<env>/
                               (env: a hash of the tree's anneal/kit_env.json, which differs between trees of the same
                               code; once per pair; an atomic rename, and the copy is checked against the tree before
                               and after: a refresh during the copy is retried), with anneal/code_digest.txt = the
                               digest. The kit writes that file's content into its result (`code_digest`).
  mounts(tree, snap)           -> launch_jail.sh arguments: the tree at /llma, then each snapshotted code directory over
                               its place in /llma (a later bind hides what is below it)

  python codesnap.py TREE INTO          prints: DIGEST SNAPSHOT_PATH, then the mount arguments, one per line
"""
import hashlib
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

CODE_DIRS = ('anneal', 'waterlevel/code', 'models', 'baselines/lib')  # where an export tree holds code
NOT_CODE = {'kit_env.json', 'code_digest.txt'}


def _files(root):
    for d in CODE_DIRS:
        base = Path(root) / d
        if base.is_dir():
            for p in base.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.name not in NOT_CODE:
                    yield p


def digest_of(pairs):
    """SHA-256 over (relative path, file) pairs, in the order of the paths"""
    h = hashlib.sha256()
    for rel, p in sorted(pairs, key=lambda x: x[0]):
        h.update(rel.encode() + b'\0' + Path(p).read_bytes() + b'\0')
    return h.hexdigest()


def digest(root):
    return digest_of((str(p.relative_to(root)), p) for p in _files(root))


def snapshot(tree, into, tries=5):
    tree, into = Path(tree), Path(into)
    into.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        d0 = digest(tree)
        env = tree / 'anneal' / 'kit_env.json'
        eh = hashlib.sha256(env.read_bytes() if env.exists() else b'').hexdigest()[:12]
        dst = into / f'{d0}-{eh}'
        if dst.exists():
            return d0, dst
        tmp = Path(tempfile.mkdtemp(prefix='.tmp-', dir=into))
        for d in CODE_DIRS:
            if (tree / d).is_dir():
                shutil.copytree(tree / d, tmp / d, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        e1 = (tmp / 'anneal' / 'kit_env.json').read_bytes() if (tmp / 'anneal' / 'kit_env.json').exists() else b''
        d1, d2 = digest(tmp), digest(tree)
        if d0 == d1 == d2 and hashlib.sha256(e1).hexdigest()[:12] == eh:
            (tmp / 'anneal').mkdir(exist_ok=True)
            (tmp / 'anneal' / 'code_digest.txt').write_text(d0 + '\n')
            for p in sorted(tmp.rglob('*'), reverse=True):
                os.chmod(p, 0o555 if p.is_dir() else 0o444)
            try:
                os.rename(tmp, dst)
            except OSError:  # another task made the same snapshot first
                _rm(tmp)
            return d0, dst
        _rm(tmp)  # the tree changed while it was copied: again
        time.sleep(2)
    raise RuntimeError(f'the code of {tree} kept changing while it was copied')


def _rm(p):
    for q in [p] + list(Path(p).rglob('*')):
        try:
            os.chmod(q, 0o755 if q.is_dir() else 0o644)
        except OSError:
            pass
    shutil.rmtree(p, ignore_errors=True)


def mounts(tree, snap, at='/llma'):
    out = ['--ro', str(tree), at]
    for d in CODE_DIRS:
        if (Path(snap) / d).is_dir() and (Path(tree) / d).is_dir():
            out += ['--ro', str(Path(snap) / d), f'{at}/{d}']
    return out


if __name__ == '__main__':
    dg, path = snapshot(sys.argv[1], sys.argv[2])
    print(dg, path)
    for a in mounts(sys.argv[1], path):
        print(a)

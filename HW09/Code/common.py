"""Paths and small helpers shared by every part of HW09."""

import hashlib
import json
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, 'Data')
OUT_DIR = os.path.join(BASE, 'Output')
SKILLS_DIR = os.path.join(BASE, 'skills')
CACHE_DIR = os.path.join(BASE, 'Output', 'cache')
WORK_DIR = os.path.join(BASE, 'Output', 'workspace')      # files the agent creates (images, audio, notes, code)

# Public web APIs ask automated clients to identify themselves; no personal data is sent.
USER_AGENT = 'MMIP-HW09-agent/1.0 (university course assignment; python-requests)'


def out_path(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


def work_path(name):
    os.makedirs(WORK_DIR, exist_ok=True)
    return os.path.join(WORK_DIR, name)


def rel(path):
    """Path relative to HW09/ (what the agent sees and what the report prints)."""
    try:
        return os.path.relpath(os.path.abspath(path), BASE).replace(os.sep, '/')
    except ValueError:
        return path


def resolve(path):
    """Agent-supplied path (relative to HW09/ or absolute) -> absolute path."""
    if not path:
        return path
    path = str(path).strip().strip('"\'')
    return path if os.path.isabs(path) else os.path.join(BASE, path)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def sha1(obj):
    data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha1(data).hexdigest()


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0

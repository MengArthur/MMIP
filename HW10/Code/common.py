"""Paths and small helpers shared by every part of HW10."""

import hashlib
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, 'Data')
OUT_DIR = os.path.join(BASE, 'Output')
CACHE_DIR = os.path.join(OUT_DIR, 'cache')
WORK_DIR = os.path.join(OUT_DIR, 'workspace')

USER_AGENT = 'MMIP-HW10/1.0 (university course assignment; python-requests)'


def out_path(name):
    p = os.path.join(OUT_DIR, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def data_path(name):
    return os.path.join(DATA_DIR, name)


def rel(path):
    try:
        return os.path.relpath(os.path.abspath(path), BASE).replace(os.sep, '/')
    except ValueError:
        return path


def resolve(path):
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
    with open(resolve(path), 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

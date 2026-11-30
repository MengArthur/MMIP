"""
Cache layer (作業二進階): one class used for two things.

  * LLM cache  - key = (model, messages, stop): the same question at the same point of the ReAct loop returns the
                 stored reply instead of calling the model again.
  * tool cache - key = (function, arguments, content hash of input files): an expensive or slow function
                 (downloading a photo, stitching, speech recognition) returns the stored result. A result that
                 points to output files is only reused while those files still exist.

Both are persistent JSON files under Output/cache/, so the cache also survives a Colab restart. `enabled=False`
turns the object into a pass-through (every lookup misses, nothing is stored), which is the "no cache" setting of
the experiment. Hits / misses are counted so the experiment can report them.
"""

import os
import threading

from .common import CACHE_DIR, load_json, resolve, save_json, sha1


class Cache:
    def __init__(self, name, enabled=True, directory=CACHE_DIR):
        self.path = os.path.join(directory, f'{name}.json')
        self.enabled = enabled
        self.data = load_json(self.path, {}) if enabled else {}
        self.hits = self.misses = 0
        self._lock = threading.Lock()

    @staticmethod
    def key(*parts):
        return sha1(list(parts))

    def get(self, key):
        if not self.enabled:
            self.misses += 1
            return None
        v = self.data.get(key)
        if v is not None and not _files_exist(v):
            v = None
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, key, value):
        if not self.enabled:
            return
        with self._lock:
            self.data[key] = value
            save_json(self.data, self.path)

    def reset_stats(self):
        self.hits = self.misses = 0

    def clear(self):
        self.data = {}
        if os.path.exists(self.path):
            os.remove(self.path)

    def stats(self):
        return {'hits': self.hits, 'misses': self.misses}


def _files_exist(value):
    """A cached tool result may reference files (key 'path' / 'paths' / 'output'); reuse it only if they exist."""
    if not isinstance(value, dict):
        return True
    res = value.get('result', value)
    if not isinstance(res, dict):
        return True
    paths = []
    for k in ('path', 'output', 'audio_path', 'panorama', 'comparison'):
        if isinstance(res.get(k), str):
            paths.append(res[k])
    for k in ('paths', 'outputs'):
        if isinstance(res.get(k), list):
            paths += [p for p in res[k] if isinstance(p, str)]
    return all(os.path.exists(resolve(p)) for p in paths)

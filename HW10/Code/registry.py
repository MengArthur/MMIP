"""
Function registry: every function the agent can call is a `Tool` with a name, a one-line purpose, typed parameters
and the Python callable. `ToolBox` is the action space given to one agent: it renders the list the LLM sees,
validates the arguments the LLM writes, runs the function (optionally through the tool cache) and returns an
Observation dict that never raises - an error becomes an observation the model can react to.
"""

import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

from .common import file_sha1, resolve

_TYPES = {'string': str, 'integer': int, 'number': (int, float), 'boolean': bool, 'array': list, 'object': dict}


@dataclass
class Tool:
    name: str
    description: str                    # what it is for (shown to the LLM)
    params: dict                        # name -> {'type': ..., 'description': ..., optional 'default', 'enum'}
    fn: Callable
    required: list = field(default_factory=list)
    group: str = 'basic'                # basic (作業一) / image (作業二) / photo / speech
    cacheable: bool = False             # deterministic or slow enough to be worth caching
    file_args: tuple = ()               # arguments that are input files: their content hash goes into the cache key
    example: dict = None                # example arguments (function tester, few-shot prompt)

    def signature(self):
        parts = []
        for p, spec in self.params.items():
            s = f'{p}: {spec["type"]}'
            if 'enum' in spec:
                s += ' (' + ' | '.join(map(str, spec['enum'])) + ')'
            if p not in self.required:
                s += f' = {json.dumps(spec.get("default"), ensure_ascii=False)}'
            parts.append(s)
        return f'{self.name}({", ".join(parts)})'

    def describe(self):
        lines = [f'- {self.signature()}', f'    用途：{self.description}']
        for p, spec in self.params.items():
            lines.append(f'    · {p}：{spec.get("description", "")}')
        return '\n'.join(lines)

    def validate(self, args):
        if not isinstance(args, dict):
            return 'Action Input 必須是 JSON 物件'
        unknown = [a for a in args if a not in self.params]
        if unknown:
            return f'未知的參數 {unknown}；可用參數：{list(self.params)}'
        missing = [p for p in self.required if p not in args]
        if missing:
            return f'缺少必要參數 {missing}'
        for p, v in args.items():
            t = _TYPES.get(self.params[p]['type'])
            if t and v is not None and not isinstance(v, t):
                if self.params[p]['type'] == 'number' and isinstance(v, str):
                    continue        # tolerated: converted by the function
                return f'參數 {p} 應為 {self.params[p]["type"]}，收到 {type(v).__name__}'
            if 'enum' in self.params[p] and v not in self.params[p]['enum']:
                return f'參數 {p} 只能是 {self.params[p]["enum"]}'
        return None


class ToolBox:
    def __init__(self, tools, cache=None):
        self.tools = {t.name: t for t in tools}
        self.cache = cache
        self.log = []                   # every call: name, args, ok, seconds, cached

    def __contains__(self, name):
        return name in self.tools

    def names(self):
        return list(self.tools)

    def describe(self):
        return '\n'.join(t.describe() for t in self.tools.values())

    def _cache_key(self, tool, args):
        hashes = {}
        for a in tool.file_args:
            vals = args.get(a)
            for v in (vals if isinstance(vals, list) else [vals]):
                if isinstance(v, str):
                    try:
                        hashes[v] = file_sha1(resolve(v))
                    except OSError:
                        pass
        return self.cache.key('tool', tool.name, args, hashes)

    def call(self, name, args):
        t0 = time.perf_counter()
        if name not in self.tools:
            obs = {'ok': False, 'error': f'沒有名為 {name} 的函數；可用：{self.names()}'}
            return self._record(name, args, obs, t0, False)
        tool = self.tools[name]
        err = tool.validate(args)
        if err:
            return self._record(name, args, {'ok': False, 'error': err}, t0, False)
        args = {**{p: s['default'] for p, s in tool.params.items() if p not in args and 'default' in s}, **args}
        key = None
        if self.cache is not None and tool.cacheable:
            key = self._cache_key(tool, args)
            hit = self.cache.get(key)
            if hit is not None:
                return self._record(name, args, hit, t0, True)
        try:
            obs = {'ok': True, 'result': tool.fn(**args)}
        except Exception as e:      # the agent sees the error and can try something else
            obs = {'ok': False, 'error': f'{type(e).__name__}: {e}',
                   'trace': traceback.format_exc(limit=2).splitlines()[-1]}
        if key is not None and obs['ok']:
            self.cache.put(key, obs)
        return self._record(name, args, obs, t0, False)

    def _record(self, name, args, obs, t0, cached):
        obs = dict(obs, seconds=round(time.perf_counter() - t0, 3), cached=cached)
        self.log.append({'name': name, 'args': args, 'ok': obs['ok'], 'seconds': obs['seconds'], 'cached': cached})
        return obs


def observation_text(obs, limit=1800):
    """Observation dict -> the text the LLM reads (compact JSON, long values cut)."""
    shown = {k: v for k, v in obs.items() if k not in ('seconds', 'cached', 'trace')}
    s = json.dumps(shown, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + f'…（截斷，共 {len(s)} 字元）'

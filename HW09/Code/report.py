"""Display helpers: call every function once (the "screenshots" of their return values) and render ReAct traces."""

import json
import os

from . import speech, tools_basic, tools_image
from .common import load_json, out_path, save_json
from .registry import ToolBox, observation_text

ALL_TOOLS = tools_basic.TOOLS + tools_image.TOOLS + speech.TOOLS


def demo_functions(names=None, path=None):
    """Calls each function with its example arguments; results are saved (Output/functions_demo.json)."""
    path = path or out_path('functions_demo.json')
    done = load_json(path, {})
    box = ToolBox(ALL_TOOLS)
    for t in ALL_TOOLS:
        if (names and t.name not in names) or t.name in done:
            continue
        args = dict(t.example)
        obs = box.call(t.name, args)
        done[t.name] = {'group': t.group, 'purpose': t.description, 'signature': t.signature(), 'args': args,
                        'observation': obs}
        save_json(done, path)
    return done


def tools_by_name(name):
    return next(t for t in ALL_TOOLS if t.name == name)


def print_demo(done, names=None):
    for name, d in done.items():
        if names and name not in names:
            continue
        print(f'■ {d["signature"]}\n  用途：{d["purpose"]}\n  呼叫：{name}({json.dumps(d["args"], ensure_ascii=False)})')
        print(f'  回傳（{d["observation"]["seconds"]} s）：{observation_text(d["observation"], 900)}\n')


def files_in(trace, exts=('.jpg', '.png', '.jpeg')):
    """Every output file mentioned in the observations of a trace, in order."""
    seen = []
    for s in trace['steps']:
        res = (s.get('observation') or {}).get('result')
        for v in _walk(res):
            if isinstance(v, str) and v.lower().endswith(exts) and v not in seen and os.path.exists(_abs(v)):
                seen.append(v)
    return seen


def _abs(p):
    from .common import resolve
    return resolve(p)


def _walk(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)
    else:
        yield x


def trace_markdown(trace, obs_limit=500, show_raw=False):
    lines = [f'**任務**：{trace["task"]}  ', f'**LLM**：{trace["llm"]}　**Prompting**：{trace["style"]}　'
             f'**步數**：{trace["n_steps"]}　**耗時**：{trace["seconds"]} s　**tokens**：{trace["tokens_in"]} in / {trace["tokens_out"]} out', '']
    for s in trace['steps']:
        lines.append(f'**Step {s["step"]}**' + (f'　`Decision: {s["decision"]}`' if s.get('decision') else ''))
        if show_raw:
            lines.append('```text\n' + s['raw'] + '\n```')
            if 'observation' in s:
                lines.append('```text\nObservation: ' + observation_text(s['observation'], obs_limit) + '\n```')
            continue
        if s.get('thought'):
            lines.append(f'- **Thought**：{s["thought"]}')
        if s.get('kind') == 'answer':
            lines.append(f'- **Final Answer**：{s["final"]}')
        elif s.get('kind') in ('empty_reply', 'format_error'):
            label = 'LLM 回傳空白' if s['kind'] == 'empty_reply' else '格式錯誤，原始輸出：' + s['raw'][:200].replace('\n', ' ')
            lines.append(f'- **{label}**')
            lines.append(f'- **Observation**：`{observation_text(s.get("observation", {}), obs_limit)}`')
        else:
            arg = json.dumps(s.get('args'), ensure_ascii=False) if s.get('args') is not None else ''
            if s.get('action') == 'write_and_run_python' and s.get('args'):
                lines.append(f'- **Action**：`write_and_run_python`\n```python\n{s["args"].get("code", "")}\n```')
            else:
                lines.append(f'- **Action**：`{s.get("action")}` `{arg[:300]}`')
            obs = s.get('observation', {})
            tag = '（快取）' if obs.get('cached') else ''
            lines.append(f'- **Observation**{tag}：`{observation_text(obs, obs_limit)}`')
        lines.append('')
    return '\n'.join(lines)

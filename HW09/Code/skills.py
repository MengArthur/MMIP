"""
作業三: Agent Skills with progressive disclosure (slides 22-30), and the "write my own code" action (CodeAct,
slides 44-47).

  Level 1  metadata (name + description of every skill)      always in the system prompt
  Level 2  SKILL.md body                                       loaded by `use_skill` when the agent decides to
  Level 3  references/*.md (read_skill_file -> enters context) and scripts/*.py (run_skill_script -> only the
           script's output enters the context, not its code)

`write_and_run_python` saves the code the model wrote to Output/workspace/code/ and runs it in a separate
process with a time limit (working directory = HW09/). It is not a security sandbox: it is meant for this
assignment's own tasks on a Colab VM, which the README states.

A skill folder follows the Agent Skills format (SKILL.md with YAML front matter), so the same folders work in
Claude Code (copy them to .claude/skills/) - that is how they are tested with a commercial agent.
"""

import os
import re
import subprocess
import sys
import time

from .common import BASE, SKILLS_DIR, rel, work_path
from .registry import Tool

PY = sys.executable


def _front_matter(text):
    m = re.match(r'---\s*\n(.*?)\n---\s*\n(.*)\Z', text, re.S)
    if not m:
        raise ValueError('SKILL.md 缺少 YAML front matter')
    meta = {}
    for line in m.group(1).splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            meta[k.strip()] = v.strip().strip('"\'')
    return meta, m.group(2).strip()


class SkillLibrary:
    def __init__(self, root=SKILLS_DIR):
        self.root = root
        self.skills = {}
        for d in sorted(os.listdir(root)):
            p = os.path.join(root, d, 'SKILL.md')
            if os.path.exists(p):
                with open(p, encoding='utf-8') as f:
                    meta, body = _front_matter(f.read())
                self.skills[meta['name']] = {'name': meta['name'], 'description': meta['description'],
                                             'dir': os.path.join(root, d), 'body': body}
        self.loaded = []        # (level, skill, item) in the order the agent loaded them

    def metadata_text(self):
        return '\n'.join(f'- {s["name"]}：{s["description"]}' for s in self.skills.values())

    def files(self, name):
        d = self.skills[name]['dir']
        out = []
        for sub in ('references', 'scripts', 'assets'):
            p = os.path.join(d, sub)
            if os.path.isdir(p):
                out += [f'{sub}/{f}' for f in sorted(os.listdir(p)) if not f.startswith(('.', '__'))]
        return out

    def _skill(self, name):
        if name not in self.skills:
            raise ValueError(f'沒有名為 {name} 的 skill；可用：{list(self.skills)}')
        return self.skills[name]

    # ---- actions
    def use_skill(self, name):
        s = self._skill(name)
        self.loaded.append(('L2', name, 'SKILL.md'))
        return {'skill': name, 'instructions': s['body'], 'files': self.files(name)}

    def read_skill_file(self, skill, path):
        s = self._skill(skill)
        full = os.path.normpath(os.path.join(s['dir'], path))
        if not full.startswith(os.path.normpath(s['dir'])) or not os.path.isfile(full):
            raise ValueError(f'{skill} 沒有檔案 {path}；可用：{self.files(skill)}')
        with open(full, encoding='utf-8') as f:
            text = f.read()
        self.loaded.append(('L3-ref', skill, path))
        return {'skill': skill, 'path': path, 'content': text[:6000]}

    def run_skill_script(self, skill, script, args=None):
        s = self._skill(skill)
        path = os.path.join(s['dir'], 'scripts', os.path.basename(script))
        if not os.path.isfile(path):
            raise ValueError(f'{skill} 沒有腳本 {script}；可用：{[f for f in self.files(skill) if f.startswith("scripts/")]}')
        self.loaded.append(('L3-script', skill, script))
        return _run([PY, path] + [str(a) for a in (args or [])])

    def tools(self):
        return [
            Tool('use_skill', '載入某個 Agent Skill 的完整說明（SKILL.md）與它提供的參考文件 / 腳本清單',
                 {'name': {'type': 'string', 'description': 'skill 名稱', 'enum': list(self.skills)}},
                 self.use_skill, ['name'], group='skill'),
            Tool('read_skill_file', '讀取 skill 的參考文件（references/ 下的 .md）',
                 {'skill': {'type': 'string', 'description': 'skill 名稱'},
                  'path': {'type': 'string', 'description': '檔案路徑，例如 references/projections.md'}},
                 self.read_skill_file, ['skill', 'path'], group='skill'),
            Tool('run_skill_script', '執行 skill 提供的腳本（scripts/ 下的 .py），只回傳執行結果',
                 {'skill': {'type': 'string', 'description': 'skill 名稱'},
                  'script': {'type': 'string', 'description': '腳本檔名，例如 stitch.py'},
                  'args': {'type': 'array', 'description': '命令列參數（字串清單），依 SKILL.md 的說明', 'default': []}},
                 self.run_skill_script, ['skill', 'script'], group='skill'),
        ]


def _run(cmd, timeout=180):
    t0 = time.perf_counter()
    before = _workspace_files()
    t_start = time.time()
    p = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True, timeout=timeout, encoding='utf-8',
                       errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'MPLBACKEND': 'Agg'})
    after = _workspace_files()
    new = sorted(f for f, m in after.items() if f not in before or m >= t_start - 1)   # created or overwritten
    out = {'returncode': p.returncode, 'stdout': p.stdout[-2500:], 'seconds': round(time.perf_counter() - t0, 2),
           'new_files': new[:20]}
    if p.returncode != 0:
        out['stderr'] = p.stderr[-1500:]
    return out


def _workspace_files():
    root = work_path('')
    return {rel(os.path.join(d, f)): os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs}


_CODE_N = [0]


def write_and_run_python(code, purpose=''):
    """Save the agent's own code and run it (CodeAct). The file name keeps the order of attempts."""
    _CODE_N[0] += 1
    path = work_path(os.path.join('code', f'agent_code_{time.strftime("%H%M%S")}_{_CODE_N[0]:02d}.py'))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# purpose: {purpose}\n' if purpose else '')
        f.write(code)
    res = _run([PY, path])
    if res['returncode'] != 0:
        raise RuntimeError(f'程式執行失敗（returncode {res["returncode"]}）：{res.get("stderr", "")[-800:]}')
    return {'code_file': rel(path), **res}


CODE_TOOL = Tool(
    'write_and_run_python',
    '自行撰寫 Python 程式並執行（skill 與函數都沒有合適的程式碼時使用）。工作目錄是 HW09/，可用 opencv-python (cv2)、numpy、Pillow、matplotlib；'
    '輸出檔請存到 Output/workspace/，並用 print 印出結果與檔案路徑。Action Input 可以直接放 ```python 程式碼區塊```',
    {'code': {'type': 'string', 'description': '完整的 Python 程式碼'},
     'purpose': {'type': 'string', 'description': '這段程式要做什麼', 'default': ''}},
    write_and_run_python, ['code'], group='code')

"""
作業三: a more capable agent - 2 Agent Skills + 11 functions + writing its own code.

  * The two skills (skills/panorama-studio, skills/visual-report) are in the Agent Skills format; they are also
    tested with a commercial agent (Claude Code) - prompts in COMMERCIAL_TESTS, results in the README.
  * MAIN_TASK (image processing, needs a skill): panorama -> "little planet" -> HTML report. panorama-studio has
    scripts for stitching and cropping but none for the little-planet projection (its reference only gives the
    formula), so after reading the skill the agent has to write that code itself.
  * Decision proof (進階): every step declares `Decision: skill | function | code | answer`, while the prompt always
    lists the 2 skills (Level 1 metadata), the 11 functions and the code action. Four tasks whose best action
    differs show that the choice follows the task; the declared decision is checked against the action taken.
"""

import os

import pandas as pd

from . import speech, tools_basic, tools_image
from .agent import Agent
from .cache import Cache
from .common import load_json, out_path, resolve, save_json
from .registry import ToolBox
from .skills import CODE_TOOL, SkillLibrary

ROLE = '具備 Agent Skills 與程式能力的影像處理助理'
TIPS = """- 動作分三類：Agent Skill（先 use_skill 載入說明，再依說明 read_skill_file / run_skill_script）、函數（直接呼叫）、自行撰寫程式碼（write_and_run_python）。
- 先看有沒有現成的函數或 skill 能完成這一步；skill 的說明與腳本都沒有合適的程式時，才自己寫程式。
- skill 腳本與自己寫的程式都以 HW09/ 為工作目錄，輸出檔放在 Output/workspace/ 底下。
- 自行撰寫程式時，用 print 印出輸出檔路徑與關鍵數值，方便下一步使用。"""

MAIN_TASK = ('請把 Data/stitch/ 裡能拼接的照片做成全景圖並裁掉黑邊，接著把全景圖做成「小行星（little planet）」效果圖，'
             '最後把原始照片、全景圖與小行星圖整理成一份 HTML 成果報告。')
PROBE_TASKS = {
    'P1_function': '台北明天會下雨嗎？最高溫幾度？',
    'P2_skill': '我用自己的照片拼全景時出現 ERR_HOMOGRAPHY_EST_FAIL，這是什麼意思？該怎麼處理？',
    'P3_code': 'Data/stitch/boat1.jpg 這張照片裡，天空（藍色加白色雲的部分）大約占整張照片的百分之幾？',
    'MAIN': MAIN_TASK,
}

COMMERCIAL_TESTS = {
    'panorama-studio': '用 panorama-studio skill 檢查 Data/stitch 裡哪些照片可以拼接，把可以拼的拼成全景並裁掉黑邊，輸出到 Output/claude_code_test/。',
    'visual-report': '用 visual-report skill 把 Data/stitch 的 boat1.jpg、boat2.jpg、boat3.jpg 整理成一份 HTML 報告，輸出到 Output/claude_code_test/report.html。',
}


def build(llm, style='tripo', max_steps=20):
    lib = SkillLibrary()
    tools_basic.set_notes_path(os.path.join(os.path.dirname(out_path('x')), 'workspace', 'notes.json'))
    tools = tools_basic.TOOLS + tools_image.TOOLS + speech.TOOLS
    box = ToolBox(tools, cache=Cache('tools_hw3'))
    assert len(box.tools) == 11 and len(lib.skills) == 2
    meta = ToolBox(lib.tools() + [CODE_TOOL])
    return Agent(llm, box, style=style, role=ROLE, tips=TIPS, meta=meta, skills=lib, decision=True,
                 max_steps=max_steps, max_tokens=2048), lib


def run_task(llm, key):
    path = out_path(f'hw3_{key}.json')
    prev = load_json(path)
    if prev:
        return prev
    agent, lib = build(llm)
    tr = agent.run(PROBE_TASKS[key])
    tr['skill_loads'] = lib.loaded
    tr['level1_chars'] = len(lib.metadata_text())
    tr['skill_body_chars'] = {n: len(s['body']) for n, s in lib.skills.items()}
    if key == 'MAIN':
        tr['checks'] = main_checks(tr)
        tr['success'] = all(tr['checks'].values())
    save_json(tr, path)
    return tr


def main_checks(tr):
    steps = tr['steps']
    kinds = [s.get('kind') for s in steps]
    code_ok = [s for s in steps if s.get('action') == 'write_and_run_python' and s['observation']['ok']]
    ran = [s for s in steps if s.get('action') in ('run_skill_script', 'write_and_run_python') and s['observation']['ok']]
    code_files = [f for s in code_ok for f in s['observation']['result'].get('new_files', [])]
    all_files = [f for s in ran for f in s['observation']['result'].get('new_files', [])]
    return {'載入了 skill': 'skill' in kinds,
            '讀過 skill 後自行寫程式': 'skill' in kinds and 'code' in kinds and kinds.index('skill') < kinds.index('code'),
            '自行寫的程式產生了影像': any(f.endswith(('.jpg', '.png')) for f in code_files),
            '產生 HTML 報告': any(f.endswith('.html') for f in all_files),
            '有 Final Answer': bool(tr.get('final'))}


def decision_table(traces):
    """One row per step: what the model said it chose vs. the action it actually took."""
    rows = []
    for key, tr in traces.items():
        for s in tr['steps']:
            actual = s.get('kind')
            declared = s.get('decision')
            rows.append({'任務': key, '步驟': s['step'], 'Decision（宣告）': declared, '實際動作類型': actual,
                         '動作': s.get('action') or ('Final Answer' if actual == 'answer' else ''),
                         # the Final Answer format has no Decision line, so an answer step without one is not counted
                         '一致': (None if actual not in ('skill', 'function', 'code', 'answer')
                                  or (actual == 'answer' and declared is None) else declared == actual),
                         'Thought（節錄）': (s.get('thought') or '')[:80]})
    return pd.DataFrame(rows)


def decision_summary(traces):
    df = decision_table(traces)
    g = df.groupby('任務').agg(步數=('步驟', 'count'),
                              skill=('實際動作類型', lambda x: (x == 'skill').sum()),
                              function=('實際動作類型', lambda x: (x == 'function').sum()),
                              code=('實際動作類型', lambda x: (x == 'code').sum()),
                              宣告與實際一致=('一致', lambda x: f'{int(x.fillna(False).sum())}/{int(x.notna().sum())}'))
    return g.reset_index()


def install_for_claude_code(dest_root):
    """Copy the two skills to <dest_root>/.claude/skills/ so Claude Code discovers them (commercial-agent test)."""
    import shutil
    from .common import SKILLS_DIR
    dst = os.path.join(dest_root, '.claude', 'skills')
    for name in os.listdir(SKILLS_DIR):
        shutil.copytree(os.path.join(SKILLS_DIR, name), os.path.join(dst, name), dirs_exist_ok=True)
    return dst

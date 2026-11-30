"""
作業一: LLM AI agent with the 5 functions of tools_basic.

  * 2 tasks, each needs >= 2 functions and together they use all 5:
      T1  weather in Kyoto and Osaka -> temperature difference -> save a note      (get_weather, calculate, manage_notes)
      T2  heights of Taipei 101 / Tokyo Skytree -> difference -> ticket price      (search_wikipedia, calculate, convert_currency)
  * each task asked two ways: A explicit (names every step), B casual (the agent has to infer the steps)
  * basic part:    Gemini + zero-shot ReAct on the 4 prompts
  * advanced part: {Gemini, Qwen3-4B} x {zero-shot, few-shot, TRIPO} = 6 tests, each on the same 4 prompts

All runs share one tool cache, so every run sees exactly the same weather forecast and exchange rate (the
comparison is about the LLM and the prompt, not about the weather changing between runs). Each run gets its own
notes file. Results are saved per run (Output/hw1_runs/), so an interrupted Colab session continues.
"""

import os
import re

import pandas as pd

from . import tools_basic
from .agent import Agent
from .cache import Cache
from .common import load_json, out_path, save_json
from .registry import ToolBox

TASKS = {
    'T1': {'functions': ['get_weather', 'calculate', 'manage_notes'],
           'A': '請查詢京都和大阪未來兩天的天氣預報，計算兩地「明天」的最高溫相差幾度，並把比較結果存成標題為「京阪天氣」的筆記。',
           'B': '下禮拜要去關西玩，京都跟大阪明天哪邊比較熱？差幾度？順便幫我記下來，之後要看。'},
    'T2': {'functions': ['search_wikipedia', 'calculate', 'convert_currency'],
           'A': '請用維基百科查詢台北101與東京晴空塔的高度，計算晴空塔比台北101高幾公尺，再把晴空塔天望甲板的門票 2,100 日圓換算成新台幣。',
           'B': '台北101跟晴空塔哪個比較高、差多少？另外晴空塔門票 2100 日圓大概是台幣多少？'},
}

ROLE = '旅遊與生活助理'

FEW_SHOT = """使用者：札幌明天會下雪嗎？如果買一件 8,000 日圓的外套大約多少台幣？
Thought: 需要札幌明天的天氣，以及 8000 日圓換成台幣。先查天氣，days=2 的第 2 筆是明天。
Action: get_weather
Action Input: {"city": "Sapporo", "days": 2}
Observation: {"ok": true, "result": {"city": "札幌", "daily": [{"date": "D1", "weather": "陰", "temp_max_c": 3.0, "temp_min_c": -1.0, "rain_probability_pct": 20}, {"date": "D2", "weather": "小雪", "temp_max_c": 1.2, "temp_min_c": -3.5, "rain_probability_pct": 70}]}}
Thought: 明天是小雪、降水機率 70%。接著用匯率換算外套價格。
Action: convert_currency
Action Input: {"amount": 8000, "from_currency": "JPY", "to_currency": "TWD"}
Observation: {"ok": true, "result": {"amount": 8000.0, "from": "JPY", "to": "TWD", "rate": 0.2063, "converted": 1650.4}}
Thought: 兩項資訊都有了，可以回答。
Final Answer: 札幌明天預報小雪（最高 1.2°C、最低 −3.5°C，降水機率 70%），建議穿保暖衣物。8,000 日圓約等於 1,650 元新台幣（匯率 0.2063）。
（以上數值僅為示範格式用）"""

TIPS = """- get_weather：城市用英文名稱（Kyoto、Osaka）最穩定；days=2 時 daily 的第 1 筆是今天、第 2 筆是明天。
- search_wikipedia：先用中文正式條目名稱（例如「東京晴空塔」）；查不到時改用英文版 lang="en"。
- 任何差距、比例都交給 calculate；金額換算只用 convert_currency 的結果，不要自己乘匯率。
- 使用者說「記下來 / 存起來」時，用 manage_notes 的 save，標題取簡短名稱，內容寫入比較結果。"""

RUNS_DIR = out_path('hw1_runs')


def make_agent(llm, style, toolbox):
    return Agent(llm, toolbox, style=style, role=ROLE, example=FEW_SHOT, tips=TIPS, max_steps=10)


def toolbox():
    return ToolBox(tools_basic.TOOLS, cache=Cache('tools_hw1'))


def run_one(llm, style, task, phrasing, box=None, llm_key=None):
    """One agent run (cached on disk by its id)."""
    rid = f'{llm_key or llm.name}__{style}__{task}{phrasing}'
    path = os.path.join(RUNS_DIR, rid + '.json')
    if os.path.exists(path):
        return load_json(path)
    notes = os.path.join(RUNS_DIR, f'notes_{rid}.json')
    if os.path.exists(notes):
        os.remove(notes)
    tools_basic.set_notes_path(notes)
    trace = make_agent(llm, style, box or toolbox()).run(TASKS[task][phrasing])
    trace.update(id=rid, llm_key=llm_key or llm.name, task_id=task, phrasing=phrasing, **check(task, trace, notes))
    save_json(trace, path)
    return trace


# ------------------------------------------------------------------ automatic checks
def _numbers(text):
    return [float(x.replace(',', '')) for x in re.findall(r'-?\d[\d,]*\.?\d*', text or '')]


def _ok_results(trace, name):
    return [s['observation']['result'] for s in trace['steps']
            if s.get('action') == name and s.get('observation', {}).get('ok')]


def _near(nums, target, tol):
    return any(abs(n - target) <= tol for n in nums)


def check(task, trace, notes_path):
    """Per-criterion pass / fail from the run's own observations; success = every criterion passes."""
    final = trace.get('final') or ''
    nums = _numbers(final)
    c = {}
    if task == 'T1':
        w = {r['city']: r['daily'] for r in _ok_results(trace, 'get_weather')}
        kyoto = next((d for k, d in w.items() if '京都' in k or 'Kyoto' in k), None)
        osaka = next((d for k, d in w.items() if '大阪' in k or 'Osaka' in k), None)
        c['查到兩地天氣'] = bool(kyoto and osaka and len(kyoto) > 1 and len(osaka) > 1)
        diff = abs(kyoto[1]['temp_max_c'] - osaka[1]['temp_max_c']) if c['查到兩地天氣'] else None
        c['溫差正確'] = diff is not None and _near(nums, diff, 0.11)
        notes = load_json(notes_path, [])
        c['已存筆記'] = bool(notes)
    else:
        wiki = ' '.join(r['summary'] for r in _ok_results(trace, 'search_wikipedia'))
        c['查到兩座高度'] = '508' in wiki and '634' in wiki
        c['高度差正確'] = _near(nums, 126, 0.5)
        conv = [r for r in _ok_results(trace, 'convert_currency') if r['from'] == 'JPY' and r['to'] == 'TWD'
                and abs(r['amount'] - 2100) < 1]
        c['門票換算正確'] = bool(conv) and _near(nums, conv[0]['converted'], max(1.0, 0.01 * conv[0]['converted']))
    used = set(trace['tools_used'])
    return {'checks': c, 'score': sum(c.values()) / len(c), 'success': all(c.values()),
            'used_expected_functions': all(f in used for f in TASKS[task]['functions'])}


# ------------------------------------------------------------------ experiments
def basic(llm):
    """作業一基礎: the agent knows the 5 functions; each task asked two ways (Gemini, zero-shot ReAct)."""
    box = toolbox()
    return [run_one(llm, 'zero_shot', t, p, box, 'gemini') for t in TASKS for p in ('A', 'B')]


def advanced(llms, styles=('zero_shot', 'few_shot', 'tripo')):
    """作業一進階: 2 LLMs x 3 prompting techniques, each on the same 4 prompts. llms: {'gemini': llm, 'qwen': llm}."""
    box = toolbox()
    runs = []
    for key, llm in llms.items():
        for style in styles:
            for t in TASKS:
                for p in ('A', 'B'):
                    r = run_one(llm, style, t, p, box, key)
                    runs.append(r)
                    print(f'  {key:6s} {style:9s} {t}{p}: success={r["success"]} score={r["score"]:.2f} '
                          f'steps={r["n_steps"]} format_err={r["format_errors"]} {r["seconds"]}s')
    return runs


def load_runs():
    if not os.path.isdir(RUNS_DIR):
        return []
    return [load_json(os.path.join(RUNS_DIR, f)) for f in sorted(os.listdir(RUNS_DIR))
            if f.endswith('.json') and not f.startswith('notes_')]


def table(runs):
    rows = [{'LLM': r['llm_key'], 'Prompting': r['style'], '任務': r['task_id'] + r['phrasing'],
             '成功': r['success'], '得分': round(r['score'], 2), '步數': r['n_steps'], 'LLM 呼叫': r['n_llm_calls'],
             '空白回覆': r.get('empty_replies', 0), '格式錯誤': r['format_errors'], '函數錯誤': r['tool_errors'], 'input tokens': r['tokens_in'],
             'output tokens': r['tokens_out'], '秒數': r['seconds'], '使用的函數': ' → '.join(r['tools_used'])}
            for r in runs]
    return pd.DataFrame(rows)


def six_tests(runs):
    """The 6 tests (LLM x prompting) aggregated over the 4 prompts."""
    df = table(runs)
    g = df.groupby(['LLM', 'Prompting'], sort=False).agg(
        成功率=('成功', 'mean'), 平均得分=('得分', 'mean'), 平均步數=('步數', 'mean'), 空白回覆=('空白回覆', 'sum'), 格式錯誤=('格式錯誤', 'sum'),
        函數錯誤=('函數錯誤', 'sum'), 平均_input_tokens=('input tokens', 'mean'), 平均_output_tokens=('output tokens', 'mean'),
        平均秒數=('秒數', 'mean')).reset_index()
    g['成功率'] = (100 * g['成功率']).round(0).astype(int).astype(str) + '%'
    return g.round(2)

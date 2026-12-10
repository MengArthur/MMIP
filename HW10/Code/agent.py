"""
ReAct agent (Yao et al., 2022; slides 5-19): Thought -> Action -> Observation, repeated until a Final Answer or
the step limit.

    initialise the model, the action space and the task
    while not (final answer or max steps):
        output = LLM(messages)                  # Thought + Action + Action Input   (or Thought + Final Answer)
        observation = run(Action, Action Input) # function / skill / own code; errors are observations too
        messages += [output, "Observation: ..."]

The protocol is plain text, so Gemini and Qwen see the same prompt. Three prompting techniques (作業一進階):
  zero_shot  rules + function list only
  few_shot   + one complete worked trajectory on a different question
  tripo      the TRIPO structure from slide 20: Task / Role / Interactive / Parameter / Output, with usage tips
With `decision=True` (作業三進階) every step must also state which kind of action it chose
(skill / function / code / answer), so the trace shows the choice among 2 skills, 11 functions and own code.
"""

import json
import re
import time

from .registry import ToolBox, observation_text

STOP = ['\nObservation:', '\nObservation：', '\n Observation:']
STYLES = ('zero_shot', 'few_shot', 'tripo')
PSEUDO_FINAL = ('final', 'final_answer', 'finalanswer', 'answer', 'none', 'null', 'finish', 'done')

FORMAT = """每一步嚴格使用以下格式，一次只做一個動作：
Thought: 目前已知什麼、還缺什麼、下一步要做什麼{decision_hint}
Action: 動作名稱
Action Input: JSON 物件（動作的參數）

系統會執行動作，並以「Observation: …」回傳結果。資訊足夠時改為輸出：
Thought: 為什麼已經可以回答
Final Answer: 給使用者的完整回答"""

DECISION_HINT = """
Decision: skill | function | code | answer   （這一步選擇的動作類型：使用 Agent Skill、呼叫函數、自行撰寫程式碼，或直接回答）"""

RULES = """規則：
1. 不要自己編造 Observation，也不要一次輸出多個 Action。
2. 數字、事實與檔案路徑必須來自 Observation，計算請用函數，不要心算。
3. 動作回傳錯誤時，閱讀錯誤訊息後修正參數或改用其他方法。
4. Final Answer 使用繁體中文，列出關鍵數字與產生的檔案路徑。"""


class Agent:
    def __init__(self, llm, toolbox, style='zero_shot', role='旅遊與生活助理', example='', meta=None,
                 skills=None, max_steps=10, decision=False, max_tokens=1024, tips=''):
        assert style in STYLES
        self.llm, self.toolbox, self.style, self.role = llm, toolbox, style, role
        self.example, self.tips = example, tips
        self.meta = meta or ToolBox([])          # skill / code actions (作業三)
        self.skills = skills                     # SkillLibrary: its metadata is always in the prompt (Level 1)
        self.max_steps, self.decision, self.max_tokens = max_steps, decision, max_tokens

    # ------------------------------------------------------------------ prompt
    def action_space(self):
        parts = [f'## 可呼叫的函數（Functions，{len(self.toolbox.tools)} 個）\n{self.toolbox.describe()}']
        if self.skills is not None:
            parts.append(f'## 可用的 Agent Skills（{len(self.skills.skills)} 個；只列名稱與描述，需要時用 use_skill 載入完整說明）\n'
                         + self.skills.metadata_text())
        if self.meta.tools:
            parts.append(f'## Skill 與程式碼動作\n{self.meta.describe()}')
        return '\n\n'.join(parts)

    def system_prompt(self):
        fmt = FORMAT.format(decision_hint=DECISION_HINT if self.decision else '')
        if self.style == 'tripo':
            return '\n\n'.join([
                f'# 任務（Task）\n協助使用者完成他提出的任務：先拆解需要哪些資訊或處理，再逐步取得、處理，最後回答。',
                f'# 角色（Role）\n你是「{self.role}」，可靠、精確，只根據取得的資料回答。',
                f'# 互動（Interactive）\n使用 ReAct 與系統互動。\n{fmt}\n{RULES}',
                f'# 參數（Parameter）\n最多 {self.max_steps} 步。\n{self.action_space()}'
                + (f'\n\n### 使用技巧\n{self.tips}' if self.tips else ''),
                '# 輸出（Output）\nFinal Answer 包含：(1) 直接回答使用者的問題；(2) 依據的關鍵數字與單位；'
                '(3) 資料來源或產生的檔案路徑；(4) 若有做不到的部分，明確說明。'])
        prompt = f'你是「{self.role}」，可以使用下列動作完成使用者的任務。\n\n{self.action_space()}\n\n## 回答格式（ReAct）\n{fmt}\n\n{RULES}'
        if self.style == 'few_shot' and self.example:
            prompt += f'\n\n## 範例（另一個問題的完整過程，僅示範格式與思路）\n{self.example}'
        return prompt

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def parse(text):
        text = re.split(r'\n\s*Observation\s*[:：]', '\n' + text.strip())[0].strip()
        get = lambda label, nxt: re.search(rf'{label}\s*[:：]\s*(.*?)(?=\n\s*(?:{nxt})\s*[:：]|\Z)', text, re.S)
        thought = get('Thought', 'Decision|Action|Final Answer')
        decision = re.search(r'Decision\s*[:：]\s*([A-Za-z_]+)', text)
        action = re.search(r'(?:^|\n)[ \t]*Action[ \t]*[:：][ \t]*`?([A-Za-z_][\w\-]*)`?', text)
        final = re.search(r'Final Answer\s*[:：]\s*(.*)\Z', text, re.S)
        out = {'thought': thought.group(1).strip() if thought else '', 'decision': decision.group(1).lower() if decision else None,
               'action': None, 'args': None, 'final': None, 'error': None}
        pseudo = action is not None and action.group(1).lower() in PSEUDO_FINAL
        if final and (action is None or pseudo or final.start() < action.start()):
            out['final'] = final.group(1).strip()
        elif pseudo:
            out['error'] = ('格式錯誤：結束時不要寫成「Action: ' + action.group(1) + '」，請直接輸出一行「Final Answer: 給使用者的完整回答」')
        elif action:
            out['action'] = action.group(1)
            m = re.search(r'Action Input\s*[:：]\s*(.*)\Z', text, re.S)
            raw = m.group(1).strip() if m else ''
            out['args'], out['error'] = _parse_args(raw, out['action'])
        else:
            out['error'] = '格式錯誤：找不到 Action / Action Input 或 Final Answer'
        return out

    # ------------------------------------------------------------------ loop
    def _execute(self, name, args):
        box = self.meta if name in self.meta else self.toolbox
        return box.call(name, args)

    def kind(self, name):
        if name in self.toolbox:
            return 'function'
        if name == 'write_and_run_python':
            return 'code'
        if name in self.meta:
            return 'skill'
        return 'unknown'

    def run(self, task, history=None):
        user = task if not history else '先前的對話：\n' + '\n'.join(
            f'使用者：{q}\n助理：{a}' for q, a in history) + f'\n\n目前的問題：{task}'
        messages = [{'role': 'system', 'content': self.system_prompt()}, {'role': 'user', 'content': user}]
        steps, final, t0 = [], None, time.perf_counter()
        n_in = n_out = n_llm = 0
        for i in range(1, self.max_steps + 1):
            r = self.llm.generate(messages, stop=STOP, max_tokens=self.max_tokens)
            n_in += r['n_in']; n_out += r['n_out']; n_llm += not r['cached']
            p = self.parse(r['text'])
            if not r['text'].strip():
                p['error'] = 'LLM 回傳空白（finish_reason=' + ','.join(map(str, r.get('finish_reason') or ['?'])) + '）'
            step = {'step': i, 'raw': r['text'], 'finish_reason': r.get('finish_reason'), 'thought': p['thought'],
                    'decision': p['decision'],
                    'action': p['action'], 'args': p['args'], 'llm_seconds': r['seconds'], 'llm_cached': r['cached'],
                    'n_in': r['n_in'], 'n_out': r['n_out']}
            # only the part that is executed goes back into the context (a model that writes several actions or
            # invents observations in one reply would otherwise read its own hallucinations later)
            messages.append({'role': 'assistant', 'content': _canonical(p) if p['error'] is None else (r['text'] or '(空白)')})
            if p['final'] is not None:
                final = p['final']
                step.update(kind='answer', final=final)
                steps.append(step)
                break
            if p['error']:
                obs = {'ok': False, 'error': p['error'] + '。請依指定格式重新輸出。', 'seconds': 0.0, 'cached': False}
                step.update(kind='empty_reply' if not r['text'].strip() else 'format_error')
            else:
                obs = self._execute(p['action'], p['args'])
                step['kind'] = self.kind(p['action'])
            step.update(observation=obs, tool_seconds=obs.get('seconds', 0.0), tool_cached=obs.get('cached', False))
            steps.append(step)
            messages.append({'role': 'user', 'content': 'Observation: ' + observation_text(obs)})
        return {'task': task, 'llm': self.llm.name, 'style': self.style, 'final': final,
                'status': 'answered' if final is not None else 'max_steps', 'steps': steps,
                'n_steps': len(steps), 'n_llm_calls': n_llm, 'tokens_in': n_in, 'tokens_out': n_out,
                'seconds': round(time.perf_counter() - t0, 2),
                'format_errors': sum(s.get('kind') == 'format_error' for s in steps),
                'empty_replies': sum(s.get('kind') == 'empty_reply' for s in steps),
                'tool_errors': sum(s.get('kind') in ('function', 'skill', 'code', 'unknown') and not s['observation']['ok'] for s in steps),
                'tools_used': [s['action'] for s in steps if s.get('action') and s.get('kind') not in ('format_error', 'empty_reply')],
                'system_prompt_chars': len(messages[0]['content'])}


def _canonical(p):
    lines = [f'Thought: {p["thought"]}']
    if p['decision']:
        lines.append(f'Decision: {p["decision"]}')
    if p['final'] is not None:
        return '\n'.join(lines + [f'Final Answer: {p["final"]}'])
    lines.append(f'Action: {p["action"]}')
    if p['action'] == 'write_and_run_python' and 'code' in p['args']:
        lines.append(f'Action Input: ```python\n{p["args"]["code"]}\n```')
    else:
        lines.append('Action Input: ' + json.dumps(p['args'], ensure_ascii=False))
    return '\n'.join(lines)


def _parse_args(raw, action):
    """Action Input -> dict. Accepts plain JSON, ```json fences, and for the code action a ```python block."""
    fence = re.search(r'```(?:python|py)\s*\n(.*?)```', raw, re.S)
    if action == 'write_and_run_python' and fence:
        purpose = re.search(r'"purpose"\s*:\s*"([^"]*)"', raw)
        return {'code': fence.group(1), **({'purpose': purpose.group(1)} if purpose else {})}, None
    raw = re.sub(r'^```(?:json)?\s*|\s*```\s*$', '', raw.strip())
    start = raw.find('{')
    if start < 0:
        return None, '格式錯誤：Action Input 必須是 JSON 物件，例如 {"city": "Kyoto"}'
    depth, in_str, esc = 0, False, False
    for j, ch in enumerate(raw[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start:j + 1]), None
                except json.JSONDecodeError as e:
                    return None, f'格式錯誤：Action Input 不是合法 JSON（{e.msg}）'
    return None, '格式錯誤：Action Input 的 JSON 沒有結束'

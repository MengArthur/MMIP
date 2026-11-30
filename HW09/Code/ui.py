"""
Gradio interface (Colab: share link; local: http://127.0.0.1:7860)

  函數測試   call any of the 11 functions with JSON arguments and see the returned value (+ image / audio)
  AI Agent   give a task, pick the action space (作業一 / 二 / 三), the LLM and the prompting technique; shows the
             Final Answer, the full ReAct trace and the images it produced
  語音對話   speak (microphone or file) -> speech_to_text -> agent -> text_to_speech; keeps the conversation history
  執行紀錄   browse the saved runs of the notebook (no API key needed)
"""

import glob
import json
import os

from . import hw1, hw2, hw3, speech
from .agent import STYLES
from .common import OUT_DIR, load_json, resolve
from .registry import ToolBox, observation_text
from .report import ALL_TOOLS, files_in, trace_markdown

SPACES = ['作業一：5 個函數', '作業二：8 個函數（拼接）', '作業二：9 個函數（含取得照片）', '作業三：11 個函數 + 2 個 Skill + 自行寫程式']


def _agent(space, llm, style):
    if space.startswith('作業一'):
        return hw1.make_agent(llm, style, hw1.toolbox())
    if space.startswith('作業三'):
        return hw3.build(llm, style=style)[0]
    groups = ('basic', 'image') if '8 個' in space else ('basic', 'image', 'photo')
    return hw2.agent(llm, hw2.toolbox(groups), style=style)


def _media(obj):
    imgs, audio = [], None
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            stack += list(x.values())
        elif isinstance(x, list):
            stack += x
        elif isinstance(x, str) and os.path.exists(resolve(x)):
            if x.lower().endswith(('.jpg', '.jpeg', '.png')) and resolve(x) not in imgs:
                imgs.append(resolve(x))
            elif x.lower().endswith(('.mp3', '.wav')):
                audio = resolve(x)
    return imgs[::-1], audio


def _runs():
    files = sorted(glob.glob(os.path.join(OUT_DIR, 'hw1_runs', '*__*.json'))) + \
        sorted(glob.glob(os.path.join(OUT_DIR, 'hw2_*.json'))) + sorted(glob.glob(os.path.join(OUT_DIR, 'hw3_*.json')))
    return [os.path.relpath(f, OUT_DIR).replace(os.sep, '/') for f in files]


def _traces(obj):
    """A saved file -> [(label, trace)] (voice / cache files hold several traces)."""
    if 'steps' in obj:
        return [('', obj)]
    if 'turns' in obj:
        return [(f'第 {t["turn"]} 輪：{t["stt_text"]}', t['trace']) for t in obj['turns']]
    if 'traces' in obj:
        return list(obj['traces'].items())
    return []


def build_app(llm_factories, title='MMIP HW09：多模態 AI Agent'):
    """llm_factories: {'Gemini': callable() -> llm, 'Qwen3-4B': callable() -> llm} (created on first use)."""
    import gradio as gr
    llms = {}

    def get_llm(name):
        if name not in llms:
            llms[name] = llm_factories[name]()
        return llms[name]

    box = ToolBox(ALL_TOOLS)
    examples = {t.name: json.dumps(t.example, ensure_ascii=False, indent=1) for t in ALL_TOOLS}

    def call(name, args):
        try:
            a = json.loads(args or '{}')
        except json.JSONDecodeError as e:
            return {'ok': False, 'error': f'JSON 格式錯誤：{e}'}, [], None
        obs = box.call(name, a)
        imgs, audio = _media(obs.get('result'))
        return json.loads(observation_text(obs, 100000).split('…（截斷')[0]) if obs['ok'] else obs, imgs, audio

    def run_agent(task, space, llm_name, style):
        tr = _agent(space, get_llm(llm_name), style).run(task)
        return tr['final'] or '（沒有在步數內完成）', trace_markdown(tr), [resolve(p) for p in files_in(tr)]

    def voice(audio, history, space, llm_name, style):
        if not audio:
            return history, '', '', None, ''
        heard = speech.speech_to_text(audio)['text']
        tr = _agent(space, get_llm(llm_name), style).run(heard, history=[tuple(h) for h in history])
        reply = speech.text_to_speech(hw2.speakable(tr['final']), output_name='ui_reply')
        history = history + [[heard, tr['final']]]
        chat = '\n\n'.join(f'**你**：{q}\n\n**Agent**：{a}' for q, a in history)
        return history, heard, chat, resolve(reply['audio_path']), trace_markdown(tr)

    def show_run(name):
        obj = load_json(os.path.join(OUT_DIR, name))
        parts, imgs = [], []
        for label, tr in _traces(obj):
            parts.append((f'### {label}\n' if label else '') + trace_markdown(tr))
            imgs += [resolve(p) for p in files_in(tr)][::-1]     # results first, inputs last
        return '\n\n---\n\n'.join(parts), imgs

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f'## {title}\nReAct agent：Thought → Action → Observation，直到 Final Answer。')
        with gr.Tab('函數測試'):
            with gr.Row():
                with gr.Column(scale=2):
                    fn = gr.Dropdown([t.name for t in ALL_TOOLS], value='get_weather', label='函數（11 個）')
                    sig = gr.Markdown(ALL_TOOLS[0].describe())
                    args = gr.Code(examples['get_weather'], language='json', label='參數（JSON）')
                    go = gr.Button('呼叫', variant='primary')
                with gr.Column(scale=3):
                    out = gr.JSON(label='回傳內容', open=True)
                    gal = gr.Gallery(label='影像', height=300, columns=3, object_fit='contain')
                    aud = gr.Audio(label='語音', type='filepath')
            fn.change(lambda n: (next(t for t in ALL_TOOLS if t.name == n).describe(), examples[n]), fn, [sig, args])
            go.click(call, [fn, args], [out, gal, aud])
        with gr.Tab('AI Agent'):
            with gr.Row():
                space = gr.Dropdown(SPACES, value=SPACES[0], label='動作空間')
                llm = gr.Dropdown(list(llm_factories), value=list(llm_factories)[0], label='LLM')
                style = gr.Dropdown(list(STYLES), value='tripo', label='Prompting')
            task = gr.Textbox(hw1.TASKS['T1']['B'], label='任務', lines=2)
            run = gr.Button('執行', variant='primary')
            final = gr.Markdown(label='Final Answer')
            agal = gr.Gallery(label='產生的影像', height=300, columns=4, object_fit='contain')
            trace = gr.Markdown()
            run.click(run_agent, [task, space, llm, style], [final, trace, agal])
        with gr.Tab('語音對話'):
            hist = gr.State([])
            with gr.Row():
                vspace = gr.Dropdown(SPACES[1:3], value=SPACES[2], label='動作空間')
                vllm = gr.Dropdown(list(llm_factories), value=list(llm_factories)[0], label='LLM')
                vstyle = gr.Dropdown(list(STYLES), value='tripo', label='Prompting')
            mic = gr.Audio(sources=['microphone', 'upload'], type='filepath', label='說話或上傳語音')
            heard = gr.Textbox(label='語音辨識結果')
            chat = gr.Markdown()
            reply = gr.Audio(label='Agent 的語音回覆', type='filepath', autoplay=True)
            vtrace = gr.Markdown()
            mic.stop_recording(voice, [mic, hist, vspace, vllm, vstyle], [hist, heard, chat, reply, vtrace])
            gr.Button('送出（上傳的檔案）').click(voice, [mic, hist, vspace, vllm, vstyle], [hist, heard, chat, reply, vtrace])
            gr.Button('清除對話').click(lambda: ([], '', '', None, ''), None, [hist, heard, chat, reply, vtrace])
        with gr.Tab('執行紀錄'):
            runs = _runs()
            pick = gr.Dropdown(runs, value=runs[0] if runs else None, label='Notebook 的執行結果')
            rgal = gr.Gallery(label='影像', height=300, columns=4, object_fit='contain')
            rmd = gr.Markdown()
            pick.change(show_run, pick, [rmd, rgal])
            demo.load(lambda n: show_run(n) if n else ('', []), pick, [rmd, rgal])
    return demo

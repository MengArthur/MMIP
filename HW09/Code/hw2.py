"""
作業二: multimodal agent.

  * 8 functions (5 of 作業一 + analyze_image, edit_image, stitch_images): Image Stitching task. The folder also
    contains an unrelated photo; the agent has to check the overlap and leave it out.
  * + fetch_photo (9th): get a photo from the web, then the image task I specified (exposure check + enhancement +
    before / after comparison).
  * cache experiment (進階): the same question with and without the LLM cache + tool cache.
  * + text_to_speech / speech_to_text (10th, 11th): a spoken multi-turn conversation.
"""

import os
import re
import shutil
import time

import pandas as pd

from . import speech, tools_basic, tools_image
from .agent import Agent
from .cache import Cache
from .common import CACHE_DIR, file_sha1, load_json, out_path, resolve, save_json
from .registry import ToolBox

ROLE = '影像處理與生活助理'
TIPS = """- 拼接前先用 analyze_image 的 compare_with 檢查相鄰照片能否拼接（stitchable、inliers），不相關的照片要排除。
- stitch_images 的 paths 依拍攝順序；全景輸出後通常要用 edit_image 的 crop_borders 去掉黑邊。
- 處理照片前先用 analyze_image 看曝光（brightness）、對比（contrast）與清晰度（sharpness），依數值決定操作。
- edit_image 的 operations 依序執行；要給使用者看前後差異時設 make_comparison=true。
- 檔案路徑一律使用 Observation 回傳的路徑。"""

STITCH_TASK = ('Data/stitch/ 資料夾裡有 4 張照片：boat1.jpg、boat2.jpg、boat3.jpg、newspaper1.jpg。'
               '請把能拼在一起的照片拼成一張全景圖（不能拼的請排除並說明原因），去掉四周的黑邊，最後告訴我輸出檔案的路徑與尺寸。')
PHOTO_TASK = ('幫我上網找一張台北 101 夜景的照片，分析它的曝光和清晰度；如果偏暗就提亮並增強對比，再稍微銳化，'
              '輸出處理前後的對照圖，並告訴我調整前後的亮度與對比數值。')
VOICE_TURNS = ['請幫我查一下台北明天的天氣。',
               '那幫我從網路上找一張台北101的照片，分析一下拍得清不清楚。',
               '把剛剛那張照片轉成黑白的，然後告訴我檔案存在哪裡。']


def toolbox(groups=('basic', 'image'), cache=None):
    tools_basic.set_notes_path(os.path.join(os.path.dirname(out_path('x')), 'workspace', 'notes.json'))
    tools = [t for t in tools_basic.TOOLS + tools_image.TOOLS + speech.TOOLS if t.group in groups]
    return ToolBox(tools, cache=cache)


def agent(llm, box, style='tripo', max_steps=12):
    return Agent(llm, box, style=style, role=ROLE, tips=TIPS, max_steps=max_steps)


def _save(name, trace):
    save_json(trace, out_path(f'hw2_{name}.json'))
    return trace


def _cached(name):
    return load_json(out_path(f'hw2_{name}.json'))


# ------------------------------------------------------------------ 8 functions: stitching
def stitching(llm):
    prev = _cached('stitching')
    if prev:
        return prev
    box = toolbox(('basic', 'image'), cache=Cache('tools_hw2'))
    assert len(box.tools) == 8
    tr = agent(llm, box).run(STITCH_TASK)
    stitched = [s for s in tr['steps'] if s.get('action') == 'stitch_images' and s['observation']['ok']]
    crops = [s for s in tr['steps'] if s.get('action') == 'edit_image' and s['observation']['ok']
             and 'crop_borders' in s['args'].get('operations', [])]
    inputs = stitched[-1]['args']['paths'] if stitched else []
    tr['checks'] = {'拼接成功': bool(stitched),
                    '排除不相關照片': bool(stitched) and not any('newspaper' in p for p in inputs),
                    '三張船的照片都用上': sum('boat' in p for p in inputs) == 3,
                    '已裁黑邊': bool(crops) and crops[-1]['observation']['result']['after']['black_border_ratio'] < 0.01,
                    '回報輸出路徑': bool(crops) and crops[-1]['observation']['result']['output'] in (tr['final'] or '')}
    tr['success'] = all(tr['checks'].values())
    return _save('stitching', tr)


# ------------------------------------------------------------------ 9 functions: web photo + image task
def photo_task(llm, cache=None, tag='photo'):
    box = toolbox(('basic', 'image', 'photo'), cache=cache)
    assert len(box.tools) == 9
    tr = agent(llm, box).run(PHOTO_TASK)
    tr['checks'] = photo_checks(tr)
    tr['success'] = all(tr['checks'].values())
    return tr


def photo_checks(tr):
    ok = lambda name: [s for s in tr['steps'] if s.get('action') == name and s['observation']['ok']]
    edits = ok('edit_image')
    nums = [float(x) for x in re.findall(r'\d+\.?\d*', tr['final'] or '')]
    before = edits[-1]['observation']['result']['before'] if edits else {}
    after = edits[-1]['observation']['result']['after'] if edits else {}
    near = lambda v: any(abs(n - v) < 0.6 for n in nums)
    return {'取得照片': bool(ok('fetch_photo')), '先分析曝光': bool(ok('analyze_image')),
            '輸出對照圖': bool(edits) and 'comparison' in edits[-1]['observation']['result'],
            '回報前後亮度': bool(edits) and near(before['brightness']) and near(after['brightness'])}


def photo(llm):
    prev = _cached('photo')
    if prev:
        return prev
    return _save('photo', photo_task(llm, cache=Cache('tools_hw2')))


# ------------------------------------------------------------------ cache experiment
def cache_experiment(llm_factory, repeats=2):
    """Same question (PHOTO_TASK) under two settings, each run `repeats` times in a row:
       no_cache : LLM cache and tool cache disabled - every run calls the model and downloads the photo again
       cache    : both caches enabled, starting empty - run 1 is cold, later runs are warm
    llm_factory(cache) -> a fresh LLM object using that LLM cache (or None)."""
    prev = _cached('cache_experiment')
    if prev:
        return pd.DataFrame(prev['rows']), prev
    exp_dir = os.path.join(CACHE_DIR, 'experiment')
    shutil.rmtree(exp_dir, ignore_errors=True)
    rows, traces = [], {}
    for setting in ('no_cache', 'cache'):
        on = setting == 'cache'
        llm_cache = Cache('llm', enabled=on, directory=exp_dir)
        tool_cache = Cache('tools', enabled=on, directory=exp_dir)
        for i in range(1, repeats + 1):
            llm = llm_factory(llm_cache)
            llm_cache.reset_stats(); tool_cache.reset_stats()
            t0 = time.perf_counter()
            tr = photo_task(llm, cache=tool_cache)
            wall = time.perf_counter() - t0
            edits = [s for s in tr['steps'] if s.get('action') == 'edit_image' and s['observation']['ok']]
            out_img = edits[-1]['observation']['result']['output'] if edits else None
            rows.append({'設定': setting, '第幾次': i, '總秒數': round(wall, 2),
                         'LLM 秒數': round(sum(s['llm_seconds'] for s in tr['steps']), 2),
                         '函數秒數': round(sum(s.get('tool_seconds', 0) for s in tr['steps']), 2),
                         '實際呼叫 LLM': tr['n_llm_calls'],
                         '實際 input tokens': sum(s['n_in'] for s in tr['steps'] if not s['llm_cached']),
                         '實際 output tokens': sum(s['n_out'] for s in tr['steps'] if not s['llm_cached']),
                         'LLM 快取命中': llm_cache.hits, '函數快取命中': tool_cache.hits, '步數': tr['n_steps'],
                         '成功': tr['success'], '輸出影像 SHA1': file_sha1(resolve(out_img))[:10] if out_img else None,
                         'Final Answer 與第 1 次相同': None})
            traces[f'{setting}_{i}'] = tr
        first = traces[f'{setting}_1']['final']
        for r in rows:
            if r['設定'] == setting:
                r['Final Answer 與第 1 次相同'] = traces[f'{setting}_{r["第幾次"]}']['final'] == first
    res = {'rows': rows, 'traces': traces}
    save_json(res, out_path('hw2_cache_experiment.json'))
    return pd.DataFrame(rows), res


# ------------------------------------------------------------------ voice conversation
def speakable(text, limit=220):
    """Final Answer -> text worth reading aloud: no markdown, file paths shortened to the file name, cut at a
    line or sentence boundary (bullet lists have no 。), never empty."""
    if not text:
        return '抱歉，這個問題我沒有在步數內完成，請換個方式再問一次。'
    t = re.sub(r'[*#`>|]', '', text)
    t = re.sub(r'(?:Output|Data)/[\w/\-.]+/([\w\-.]+)', r'\1', t)
    parts = [p.strip(' -•\t') for p in re.split(r'\n+|(?<=。)', t) if p.strip(' -•\t')]
    out = ''
    for p in parts:
        if len(out) + len(p) + 1 > limit:
            break
        out += p if out.endswith('。') or not out else '，' + p
    return out or t.strip()[:limit]


def cer(ref, hyp):
    """Character error rate (punctuation and spaces ignored)."""
    # punctuation ignored; 台 / 臺 are the same word (OpenCC writes 臺)
    norm = lambda s: re.sub(r'[\s，。！？、,.!?：:「」]', '', s).replace('臺', '台')
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


def voice_conversation(llm, turns=VOICE_TURNS, user_audio=None):
    """Spoken multi-turn conversation. The user's turns are audio files: `user_audio` (my own recordings) if given,
    otherwise synthesised with text_to_speech. Each turn: speech_to_text -> agent (11 functions) -> text_to_speech."""
    prev = _cached('voice')
    if prev:
        return prev
    box = toolbox(('basic', 'image', 'photo', 'speech'), cache=Cache('tools_hw2'))
    assert len(box.tools) == 11
    ag = agent(llm, box)
    history, rows = [], []
    for i, text in enumerate(turns, 1):
        audio = user_audio[i - 1] if user_audio else speech.text_to_speech(text, output_name=f'user_turn{i}')['audio_path']
        t0 = time.perf_counter()
        heard = speech.speech_to_text(audio)['text']
        t_stt = time.perf_counter() - t0
        tr = ag.run(heard, history=history)
        t1 = time.perf_counter()
        reply = speech.text_to_speech(speakable(tr['final']), output_name=f'reply_turn{i}')
        t_tts = time.perf_counter() - t1
        history.append((heard, tr['final']))
        rows.append({'turn': i, 'user_text': text, 'user_audio': audio, 'stt_text': heard, 'cer': round(cer(text, heard), 3),
                     'final': tr['final'], 'spoken': speakable(tr['final']), 'reply_audio': reply['audio_path'],
                     'reply_seconds_audio': reply['duration_s'], 'stt_s': round(t_stt, 2), 'agent_s': tr['seconds'],
                     'tts_s': round(t_tts, 2), 'tools_used': tr['tools_used'], 'trace': tr})
    res = {'turns': rows, 'user_audio_source': 'recorded' if user_audio else 'text_to_speech'}
    save_json(res, out_path('hw2_voice.json'))
    return res

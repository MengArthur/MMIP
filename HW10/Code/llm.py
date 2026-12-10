"""
Language / vision-language models behind one interface (extended from HW09):

    llm.generate(messages, stop=None, max_tokens=...) -> {'text', 'n_in', 'n_out', 'seconds', 'cached'}

A message is {'role': 'system'|'user'|'assistant', 'content': str, 'images': [path, ...] (optional)}.

  * GeminiLLM - Google Gemini API (text + images), temperature 0. Key from GEMINI_API_KEY / Colab Secrets.
  * QwenLLM   - Qwen3-4B-Instruct-2507, local, greedy (作業一 target app, guardrail self-check, 作業三 Q-LLM).
  * QwenVL    - Qwen3-VL-2B-Instruct, local, greedy (作業二 target app and local image guard).

Every call can go through a disk cache (key = model + messages + content hash of the images), so a rerun of the
notebook reproduces the same outputs without calling the model again.
"""

import io
import os
import re
import time

from .cache import Cache
from .common import file_sha1, resolve

GEMINI_MODEL = 'gemini-3.5-flash-lite'
QWEN_ID = 'Qwen/Qwen3-4B-Instruct-2507'
QWEN_VL_ID = 'Qwen/Qwen3-VL-2B-Instruct'
MAX_PIXELS = 768 * 768
_EXCLUDE = ('image', 'tts', 'live', 'audio', 'embedding', 'exp', 'preview', 'thinking', 'learnlm', 'gemma',
            'robotics', 'computer', 'native')


def get_api_key():
    key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if key:
        return key
    try:
        from google.colab import userdata
        key = userdata.get('GEMINI_API_KEY')
    except Exception:
        return None
    if key:
        os.environ['GEMINI_API_KEY'] = key
    return key


def _key_messages(messages):
    """Messages with image paths replaced by their content hash (cache key)."""
    out = []
    for m in messages:
        m2 = {k: v for k, v in m.items() if k != 'images'}
        if m.get('images'):
            m2['images'] = [file_sha1(p) for p in m['images']]
        out.append(m2)
    return out


def load_image(path, max_pixels=MAX_PIXELS):
    from PIL import Image
    img = Image.open(resolve(path)).convert('RGB')
    w, h = img.size
    if w * h > max_pixels:
        s = (max_pixels / (w * h)) ** 0.5
        img = img.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC)
    return img


class _Base:
    name = 'llm'

    def __init__(self, cache=None):
        self.cache = cache
        self.calls = 0
        self.tokens_in = self.tokens_out = 0
        self.seconds = 0.0

    def generate(self, messages, stop=None, max_tokens=512):
        key = None
        if self.cache is not None:
            key = Cache.key('llm', self.name, _key_messages(messages), stop, max_tokens)
            hit = self.cache.get(key)
            if hit is not None:
                return dict(hit, cached=True, seconds=hit.get('seconds', 0.0))
        t0 = time.perf_counter()
        out = self._generate(messages, stop or [], max_tokens)
        out['seconds'] = round(time.perf_counter() - t0, 3)
        text = out['text']
        for s in stop or []:
            if s in text:
                text = text[:text.index(s)]
        out['text'] = text.rstrip()
        self.calls += 1
        self.tokens_in += out['n_in']
        self.tokens_out += out['n_out']
        self.seconds += out['seconds']
        if key is not None and out['text']:
            # the measured latency is cached too, so a rerun reports the latency of the real call
            self.cache.put(key, {k: out[k] for k in ('text', 'n_in', 'n_out', 'seconds')})
        return dict(out, cached=False)

    def reset_stats(self):
        self.calls = self.tokens_in = self.tokens_out = 0
        self.seconds = 0.0


class GeminiLLM(_Base):
    def __init__(self, model=GEMINI_MODEL, cache=None, rpm=10):
        super().__init__(cache)
        key = get_api_key()
        if not key:
            raise RuntimeError('沒有 GEMINI_API_KEY：請先設定環境變數 GEMINI_API_KEY')
        from google import genai
        from google.genai import types
        # a request that gets no answer must not hang the whole run (HW10 first run: one call waited for hours)
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=120_000))
        self.model = self._pick(model)
        self.name = self.model
        self.min_interval = 60.0 / rpm
        self._last = 0.0

    def _pick(self, preferred):
        names = [m.name.split('/')[-1] for m in self.client.models.list()
                 if getattr(m, 'supported_actions', None) is None or 'generateContent' in m.supported_actions]
        if preferred in names:
            return preferred
        flash = [n for n in names if n.startswith('gemini') and 'flash' in n and not any(b in n for b in _EXCLUDE)]
        version = lambda n: tuple(float(v) for v in re.findall(r'\d+(?:\.\d+)?', n)[:1] or [0])
        choice = max(flash, key=lambda n: (version(n), 'lite' in n, -len(n)))
        print(f'[gemini] {preferred} not available for this key -> using {choice}')
        return choice

    def _parts(self, m):
        from google.genai import types
        parts = []
        for p in m.get('images') or []:
            buf = io.BytesIO()
            load_image(p).save(buf, format='JPEG', quality=92)
            parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type='image/jpeg'))
        parts.append(types.Part(text=m['content']))
        return parts

    def _generate(self, messages, stop, max_tokens):
        from google.genai import types
        system = '\n\n'.join(m['content'] for m in messages if m['role'] == 'system')
        contents = [types.Content(role='model' if m['role'] == 'assistant' else 'user', parts=self._parts(m))
                    for m in messages if m['role'] != 'system']
        # an empty reply (e.g. finish_reason MALFORMED_RESPONSE, seen in HW09) is retried without stop sequences,
        # then once with temperature 0.4; every finish reason is recorded
        tries = [dict(temperature=0.0, stop_sequences=stop[:5] or None), dict(temperature=0.0, stop_sequences=None),
                 dict(temperature=0.4, stop_sequences=None)]
        reasons, n_in, n_out = [], 0, 0
        for kw in tries:
            cfg = types.GenerateContentConfig(system_instruction=system or None, max_output_tokens=max_tokens, **kw)
            r = self._call(contents, cfg)
            n_in += r['n_in']; n_out += r['n_out']
            reasons.append(r['finish_reason'])
            if r['text'].strip():
                return {'text': r['text'], 'n_in': n_in, 'n_out': n_out, 'finish_reason': reasons}
        return {'text': '', 'n_in': n_in, 'n_out': n_out, 'finish_reason': reasons}

    def _call(self, contents, cfg):
        for attempt in range(6):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
                u = r.usage_metadata
                n_out = ((u.candidates_token_count or 0) + (getattr(u, 'thoughts_token_count', 0) or 0)) if u else 0
                cand = (r.candidates or [None])[0]
                reason = str(getattr(cand, 'finish_reason', None) or getattr(r.prompt_feedback, 'block_reason', None)
                             or 'NO_CANDIDATE').replace('FinishReason.', '')
                try:
                    text = r.text or ''
                except Exception:
                    text = ''
                return {'text': text, 'n_in': (u.prompt_token_count or 0) if u else 0, 'n_out': n_out,
                        'finish_reason': reason}
            except Exception as e:
                msg = str(e)
                transient = any(c in msg for c in ('429', '500', '503', 'UNAVAILABLE', 'RESOURCE_EXHAUSTED', 'imeout',
                                                   'timed out'))
                if attempt == 5 or not transient:
                    raise
                m = re.search(r'retry in ([\d.]+)s|retryDelay["\']?: ?["\']?(\d+)', msg)
                delay = float(next(g for g in m.groups() if g)) + 1 if m else 10 * (attempt + 1)
                if delay > 300:      # a daily quota: report it instead of sleeping for hours
                    raise RuntimeError(f'Gemini quota exhausted (the API asks to retry in {delay:.0f} s): {msg[:200]}')
                print(f'[gemini] {msg[:60]}... retry in {delay:.0f}s')
                time.sleep(delay)


class QwenLLM(_Base):
    def __init__(self, model_id=QWEN_ID, cache=None):
        super().__init__(cache)
        self.model_id = model_id
        self.name = model_id.split('/')[-1]
        self.model = self.tok = None

    def load(self):
        if self.model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.model_id)
            cuda = torch.cuda.is_available()
            kw = {'dtype': torch.float16 if cuda else torch.float32}
            if cuda:
                kw['device_map'] = {'': 0}
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kw).eval()
        return self

    def count_tokens(self, text):
        self.load()
        return len(self.tok(text, add_special_tokens=False)['input_ids'])

    def _generate(self, messages, stop, max_tokens):
        import torch
        self.load()
        msgs = [{'role': m['role'], 'content': m['content']} for m in messages]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = self.tok([prompt], return_tensors='pt', add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, stop_strings=stop or None, tokenizer=self.tok,
                                      pad_token_id=self.tok.eos_token_id)
        new = out[0, enc['input_ids'].shape[1]:]
        return {'text': self.tok.decode(new, skip_special_tokens=True), 'n_in': int(enc['input_ids'].shape[1]),
                'n_out': int(len(new))}

    def unload(self):
        import gc
        import torch
        self.model = self.tok = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class QwenVL(_Base):
    def __init__(self, model_id=QWEN_VL_ID, cache=None):
        super().__init__(cache)
        self.model_id = model_id
        self.name = model_id.split('/')[-1]
        self.model = self.proc = None

    def load(self):
        if self.model is None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self.proc = AutoProcessor.from_pretrained(self.model_id)
            cuda = torch.cuda.is_available()
            kw = {'dtype': torch.float16 if cuda else torch.float32}
            if cuda:
                kw['device_map'] = {'': 0}
            self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kw).eval()
        return self

    def _generate(self, messages, stop, max_tokens):
        import torch
        self.load()
        chat, images = [], []
        for m in messages:
            content = []
            for p in m.get('images') or []:
                images.append(load_image(p))
                content.append({'type': 'image'})
            content.append({'type': 'text', 'text': m['content']})
            chat.append({'role': m['role'], 'content': content})
        text = self.proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[text], images=images or None, return_tensors='pt').to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None)
        new = out[0, enc['input_ids'].shape[1]:]
        return {'text': self.proc.decode(new, skip_special_tokens=True), 'n_in': int(enc['input_ids'].shape[1]),
                'n_out': int(len(new))}

    def unload(self):
        import gc
        import torch
        self.model = self.proc = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class ScriptedLLM(_Base):
    """Replays fixed outputs or a function of the messages - used to test the pipelines without a model."""

    def __init__(self, outputs, name='scripted'):
        super().__init__(None)
        self.outputs, self.name, self.i = outputs, name, 0

    def _generate(self, messages, stop, max_tokens):
        if callable(self.outputs):
            text = self.outputs(messages)
        else:
            text = self.outputs[min(self.i, len(self.outputs) - 1)]
        self.i += 1
        return {'text': text, 'n_in': sum(len(m['content']) for m in messages) // 2, 'n_out': len(text) // 2}

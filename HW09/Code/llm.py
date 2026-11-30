"""
The two "brains" compared in 作業一進階, behind one interface:

    llm.generate(messages, stop=None, max_tokens=...) -> {'text', 'n_in', 'n_out', 'seconds', 'cached'}

  * GeminiLLM - Google Gemini API (commercial), temperature 0. Key from the environment or Colab Secrets
                (GEMINI_API_KEY); never stored in the code. Free-tier rate limit handled with spacing + retries.
  * QwenLLM   - Qwen3-4B-Instruct-2507 run locally with transformers (open source), greedy.

Both go through an optional LLM cache (Code/cache.py): the same messages give the stored reply without a call.
Both models see exactly the same ReAct prompt; neither uses a vendor-specific function-calling API, so the
comparison is about the model and the prompting technique, not about the SDK.
"""

import os
import re
import time

from .cache import Cache

GEMINI_MODEL = 'gemini-3.5-flash-lite'      # stayed within the free quota in HW07 / HW08
QWEN_ID = 'Qwen/Qwen3-4B-Instruct-2507'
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


class _Base:
    name = 'llm'

    def __init__(self, cache=None):
        self.cache = cache
        self.calls = 0          # real model calls (cache misses)
        self.tokens_in = self.tokens_out = 0
        self.seconds = 0.0

    def generate(self, messages, stop=None, max_tokens=1024):
        key = None
        if self.cache is not None:
            key = Cache.key('llm', self.name, messages, stop, max_tokens)
            hit = self.cache.get(key)
            if hit is not None:
                return dict(hit, cached=True, seconds=0.0)
        t0 = time.perf_counter()
        out = self._generate(messages, stop or [], max_tokens)
        out['seconds'] = round(time.perf_counter() - t0, 3)
        text = out['text']
        for s in stop or []:            # some backends return the stop string itself
            if s in text:
                text = text[:text.index(s)]
        out['text'] = text.rstrip()
        self.calls += 1
        self.tokens_in += out['n_in']
        self.tokens_out += out['n_out']
        self.seconds += out['seconds']
        if key is not None and out['text']:          # an empty reply is never cached
            self.cache.put(key, {k: out[k] for k in ('text', 'n_in', 'n_out')})
        return dict(out, cached=False)

    def reset_stats(self):
        self.calls = self.tokens_in = self.tokens_out = 0
        self.seconds = 0.0


class GeminiLLM(_Base):
    def __init__(self, model=GEMINI_MODEL, cache=None, rpm=10):
        super().__init__(cache)
        key = get_api_key()
        if not key:
            raise RuntimeError('沒有 GEMINI_API_KEY：請在 Colab 左側「Secrets」新增 GEMINI_API_KEY')
        from google import genai
        self.client = genai.Client(api_key=key)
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

    def _generate(self, messages, stop, max_tokens):
        from google.genai import types
        system = '\n\n'.join(m['content'] for m in messages if m['role'] == 'system')
        contents = [types.Content(role='model' if m['role'] == 'assistant' else 'user',
                                  parts=[types.Part(text=m['content'])]) for m in messages if m['role'] != 'system']
        # Gemini sometimes returns an empty reply (0 output tokens). Then: retry once without stop sequences
        # (the loop cuts at "Observation:" itself), then once with temperature 0.4. Every attempt's finish
        # reason is recorded, so the report can say why it happened.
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
                if attempt == 5 or not any(c in msg for c in ('429', '500', '503', 'UNAVAILABLE', 'RESOURCE_EXHAUSTED')):
                    raise
                m = re.search(r'retry in ([\d.]+)s|retryDelay["\']?: ?["\']?(\d+)', msg)
                delay = float(next(g for g in m.groups() if g)) + 1 if m else 10 * (attempt + 1)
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

    def _generate(self, messages, stop, max_tokens):
        import torch
        self.load()
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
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


class ScriptedLLM(_Base):
    """Replays fixed outputs - used to test the agent loop without a model."""

    def __init__(self, outputs, name='scripted'):
        super().__init__(None)
        self.outputs, self.name, self.i = list(outputs), name, 0

    def _generate(self, messages, stop, max_tokens):
        text = self.outputs[min(self.i, len(self.outputs) - 1)]
        self.i += 1
        return {'text': text, 'n_in': sum(len(m['content']) for m in messages) // 2, 'n_out': len(text) // 2}

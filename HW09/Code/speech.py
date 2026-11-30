"""
作業二進階: the last two functions, and what makes the agent conversational.

  10. text_to_speech   gTTS (Google Translate TTS, zh-TW); falls back to edge-tts (Microsoft neural voices)
  11. speech_to_text   Whisper large-v3-turbo (transformers), output converted to Traditional Chinese with OpenCC

Whisper is loaded on first use (GPU if available) and kept in memory.
"""

import asyncio
import os

import numpy as np

from .common import rel, resolve, sha1, work_path
from .registry import Tool

WHISPER_ID = 'openai/whisper-large-v3-turbo'
_ASR = {}


def text_to_speech(text, lang='zh-TW', output_name=None):
    text = str(text).strip()
    if not text:
        raise ValueError('text 不可為空')
    name = (output_name or 'tts') + f'_{sha1([text, lang])[:8]}.mp3'
    path = work_path(os.path.join('audio', name))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    engine, errors = None, []
    try:
        from gtts import gTTS
        gTTS(text, lang='zh-TW' if lang.lower().startswith('zh') else lang.split('-')[0]).save(path)
        engine = 'gTTS'
    except Exception as e:      # network / rate limit: try the second engine
        errors.append(f'gTTS: {type(e).__name__}')
        try:
            import edge_tts
            voice = 'zh-TW-HsiaoChenNeural' if lang.lower().startswith('zh') else 'en-US-AriaNeural'
            asyncio.run(edge_tts.Communicate(text, voice).save(path))
            engine = 'edge-tts'
        except Exception as e2:
            errors.append(f'edge-tts: {type(e2).__name__}: {e2}')
    if engine is None:
        raise RuntimeError('語音合成失敗：' + '; '.join(errors))
    return {'audio_path': rel(path), 'engine': engine, 'chars': len(text), 'duration_s': round(_duration(path), 1)}


def load_audio(path, sr=16000):
    """mp3 / wav / m4a -> float32 mono at 16 kHz (librosa handles mp3 without ffmpeg via soundfile >= 1.1)."""
    import librosa
    y, _ = librosa.load(resolve(path), sr=sr, mono=True)
    return y.astype(np.float32)


def _duration(path):
    try:
        return len(load_audio(path)) / 16000
    except Exception:
        return 0.0


def _asr():
    if 'pipe' not in _ASR:
        import torch
        from transformers import pipeline
        cuda = torch.cuda.is_available()
        _ASR['pipe'] = pipeline('automatic-speech-recognition', model=WHISPER_ID,
                                dtype=torch.float16 if cuda else torch.float32, device=0 if cuda else -1)
        try:
            import opencc
            _ASR['cc'] = opencc.OpenCC('s2twp')
        except Exception:
            _ASR['cc'] = None
    return _ASR['pipe'], _ASR['cc']


def speech_to_text(audio_path, language='zh'):
    pipe, cc = _asr()
    y = load_audio(audio_path)
    out = pipe({'raw': y, 'sampling_rate': 16000}, generate_kwargs={'language': language, 'task': 'transcribe'})
    text = out['text'].strip()
    if cc is not None and language.startswith('zh'):
        text = cc.convert(text)
    return {'text': text, 'audio_path': rel(resolve(audio_path)), 'duration_s': round(len(y) / 16000, 1),
            'model': WHISPER_ID.split('/')[-1]}


TOOLS = [
    Tool('text_to_speech', '把文字轉成語音檔（mp3），用來朗讀回答或製作語音提示',
         {'text': {'type': 'string', 'description': '要朗讀的文字'},
          'lang': {'type': 'string', 'description': '語言', 'enum': ['zh-TW', 'en'], 'default': 'zh-TW'},
          'output_name': {'type': 'string', 'description': '檔名前綴（選填）', 'default': None}},
         text_to_speech, ['text'], group='speech', cacheable=True,
         example={'text': '您好，我是影像處理小幫手。'}),
    Tool('speech_to_text', '把語音檔（mp3 / wav）轉成文字（語音辨識，Whisper）',
         {'audio_path': {'type': 'string', 'description': '語音檔路徑'},
          'language': {'type': 'string', 'description': '語言', 'enum': ['zh', 'en'], 'default': 'zh'}},
         speech_to_text, ['audio_path'], group='speech', cacheable=True, file_args=('audio_path',),
         example={'audio_path': 'Data/audio/question_zh.mp3'}),
]

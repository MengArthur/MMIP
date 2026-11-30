"""
作業一: five functions for a travel-assistant agent (all free public APIs, no key needed).

  1. get_weather        Open-Meteo geocoding + daily forecast
  2. search_wikipedia   Wikipedia REST summary (falls back to full-text search for the title)
  3. convert_currency   ExchangeRate-API open endpoint (daily rates)
  4. calculate          safe arithmetic (AST whitelist, no eval)
  5. manage_notes       save / list / read notes in a local JSON file (the agent's memory between tasks)
"""

import ast
import datetime as dt
import re
import math
import operator
import os

import requests

from .common import USER_AGENT, load_json, save_json, work_path
from .registry import Tool

HEADERS = {'User-Agent': USER_AGENT}
TIMEOUT = 20
NOTES_PATH = work_path('notes.json')     # experiments point this to a fresh file per run

WMO = {0: '晴', 1: '大致晴朗', 2: '局部多雲', 3: '陰', 45: '霧', 48: '霧凇', 51: '毛毛雨', 53: '毛毛雨', 55: '毛毛雨',
       56: '凍毛毛雨', 57: '凍毛毛雨', 61: '小雨', 63: '中雨', 65: '大雨', 66: '凍雨', 67: '凍雨', 71: '小雪', 73: '中雪',
       75: '大雪', 77: '冰晶', 80: '陣雨', 81: '陣雨', 82: '強陣雨', 85: '陣雪', 86: '強陣雪', 95: '雷雨', 96: '雷雨夾冰雹',
       99: '強雷雨夾冰雹'}


def _get(url, params=None, headers=None):
    r = requests.get(url, params=params, headers={**HEADERS, **(headers or {})}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- 1. weather
def get_weather(city, days=3):
    days = max(1, min(int(days), 7))
    geo = _get('https://geocoding-api.open-meteo.com/v1/search',
               {'name': city, 'count': 1, 'language': 'zh', 'format': 'json'}).get('results')
    if not geo:
        # Chinese names such as 京都 are sometimes only indexed in English
        raise ValueError(f'找不到城市「{city}」，請改用英文名稱（例如 Kyoto）')
    g = geo[0]
    fc = _get('https://api.open-meteo.com/v1/forecast',
              {'latitude': g['latitude'], 'longitude': g['longitude'], 'timezone': 'auto', 'forecast_days': days,
               'daily': 'weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max'})
    d = fc['daily']
    daily = [{'date': d['time'][i], 'weather': WMO.get(d['weather_code'][i], str(d['weather_code'][i])),
              'temp_max_c': d['temperature_2m_max'][i], 'temp_min_c': d['temperature_2m_min'][i],
              'rain_probability_pct': d['precipitation_probability_max'][i]} for i in range(len(d['time']))]
    return {'city': g.get('name'), 'country': g.get('country'), 'latitude': g['latitude'], 'longitude': g['longitude'],
            'timezone': fc.get('timezone'), 'daily': daily, 'source': 'open-meteo.com'}


# ---------------------------------------------------------------- 2. wikipedia
def search_wikipedia(query, lang='zh'):
    base = f'https://{lang}.wikipedia.org'
    hdr = {'Accept-Language': 'zh-tw'} if lang == 'zh' else {}
    title = query
    try:
        s = _get(f'{base}/api/rest_v1/page/summary/{requests.utils.quote(title)}', headers=hdr)
    except requests.HTTPError:
        hits = _get(f'{base}/w/api.php', {'action': 'query', 'list': 'search', 'srsearch': query, 'srlimit': 3,
                                          'format': 'json'})['query']['search']
        if not hits:
            raise ValueError(f'維基百科找不到「{query}」')
        title = hits[0]['title']
        s = _get(f'{base}/api/rest_v1/page/summary/{requests.utils.quote(title)}', headers=hdr)
    extract = s.get('extract', '')
    return {'title': s.get('title', title), 'summary': extract[:700] + ('…' if len(extract) > 700 else ''),
            'url': s.get('content_urls', {}).get('desktop', {}).get('page'), 'source': f'{lang}.wikipedia.org'}


# ---------------------------------------------------------------- 3. currency
def convert_currency(amount, from_currency, to_currency):
    amount = float(amount)
    src, dst = from_currency.strip().upper(), to_currency.strip().upper()
    data = _get(f'https://open.er-api.com/v6/latest/{src}')
    if data.get('result') != 'success' or dst not in data.get('rates', {}):
        raise ValueError(f'無法取得 {src}→{dst} 匯率')
    rate = data['rates'][dst]
    return {'amount': amount, 'from': src, 'to': dst, 'rate': rate, 'converted': round(amount * rate, 2),
            'rate_date': data.get('time_last_update_utc', '')[:16], 'source': 'open.er-api.com'}


# ---------------------------------------------------------------- 4. calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos}
_FUNCS = {'abs': abs, 'round': round, 'min': min, 'max': max, 'sum': lambda *a: sum(a),
          **{n: getattr(math, n) for n in ('sqrt', 'log', 'log10', 'exp', 'sin', 'cos', 'tan', 'ceil', 'floor')}}
_CONSTS = {'pi': math.pi, 'e': math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 100:
            raise ValueError('指數過大')
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise ValueError(f'不支援的運算：{ast.dump(node)[:60]}')


def calculate(expression):
    expr = re.sub(r'(?<=\d),(?=\d{3}\b)', '', str(expression)).replace('×', '*').replace('÷', '/').replace('^', '**')
    value = _eval(ast.parse(expr, mode='eval'))
    if isinstance(value, float):
        value = round(value, 6)
    return {'expression': expression, 'value': value}


# ---------------------------------------------------------------- 5. notes
def manage_notes(action, title=None, content=None):
    notes = load_json(NOTES_PATH, [])
    if action == 'save':
        if not title or not content:
            raise ValueError('save 需要 title 與 content')
        notes = [n for n in notes if n['title'] != title] + [
            {'title': title, 'content': content, 'saved_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M')}]
        save_json(notes, NOTES_PATH)
        return {'saved': title, 'n_notes': len(notes), 'file': os.path.basename(NOTES_PATH)}
    if action == 'list':
        return {'titles': [n['title'] for n in notes], 'n_notes': len(notes)}
    if action == 'read':
        for n in notes:
            if n['title'] == title:
                return n
        raise ValueError(f'沒有標題為「{title}」的筆記；現有：{[n["title"] for n in notes]}')
    raise ValueError('action 只能是 save / list / read')


def set_notes_path(path):
    global NOTES_PATH
    NOTES_PATH = path


TOOLS = [
    Tool('get_weather', '查詢城市未來幾天的天氣預報（天氣狀況、最高 / 最低溫、降雨機率）',
         {'city': {'type': 'string', 'description': '城市名稱，中文或英文皆可（例如 Kyoto、台北）'},
          'days': {'type': 'integer', 'description': '預報天數 1–7，第 1 天是今天', 'default': 3}},
         get_weather, ['city'], cacheable=True, example={'city': 'Kyoto', 'days': 2}),
    Tool('search_wikipedia', '查詢維基百科條目摘要（事實、數據、介紹）',
         {'query': {'type': 'string', 'description': '條目名稱或關鍵字'},
          'lang': {'type': 'string', 'description': '語言版本', 'enum': ['zh', 'en', 'ja'], 'default': 'zh'}},
         search_wikipedia, ['query'], cacheable=True, example={'query': '台北101'}),
    Tool('convert_currency', '依當日匯率換算貨幣金額',
         {'amount': {'type': 'number', 'description': '金額'},
          'from_currency': {'type': 'string', 'description': '原幣別 ISO 代碼，例如 JPY'},
          'to_currency': {'type': 'string', 'description': '目標幣別 ISO 代碼，例如 TWD'}},
         convert_currency, ['amount', 'from_currency', 'to_currency'], cacheable=True,
         example={'amount': 2100, 'from_currency': 'JPY', 'to_currency': 'TWD'}),
    Tool('calculate', '精確計算數學運算式（加減乘除、次方、sqrt 等），避免心算錯誤',
         {'expression': {'type': 'string', 'description': '運算式，例如 (634-508)/508*100'}},
         calculate, ['expression'], example={'expression': '(634 - 508) / 508 * 100'}),
    Tool('manage_notes', '儲存、列出或讀取筆記（保存行程、比較結果等，之後的對話可再讀出）',
         {'action': {'type': 'string', 'description': '要做的事', 'enum': ['save', 'list', 'read']},
          'title': {'type': 'string', 'description': '筆記標題（save / read 需要）', 'default': None},
          'content': {'type': 'string', 'description': '筆記內容（save 需要）', 'default': None}},
         manage_notes, ['action'], example={'action': 'save', 'title': '測試', 'content': '這是一則測試筆記'}),
]

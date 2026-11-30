"""Build a single-file HTML report: images embedded as base64 thumbnails, captions, numbered steps, a note."""
import argparse
import base64
import datetime
import html
import json
import os

import cv2

ap = argparse.ArgumentParser()
ap.add_argument('--title', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--item', action='append', default=[], help='"image path|caption"')
ap.add_argument('--step', action='append', default=[])
ap.add_argument('--note', default='')
a = ap.parse_args()

cards, missing = [], []
for it in a.item:
    path, _, cap = it.partition('|')
    img = cv2.imread(path.strip())
    if img is None:
        missing.append(path)
        continue
    h, w = img.shape[:2]
    s = 900 / max(h, w)
    thumb = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    ok, buf = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b64 = base64.b64encode(buf.tobytes()).decode()
    cards.append(f'<figure><img src="data:image/jpeg;base64,{b64}"><figcaption><b>{html.escape(cap.strip() or os.path.basename(path))}</b>'
                 f'<br><code>{html.escape(path.strip())}</code> · {w}×{h}</figcaption></figure>')
steps = ''.join(f'<li>{html.escape(s)}</li>' for s in a.step)
page = f'''<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>{html.escape(a.title)}</title>
<style>body{{font-family:system-ui,"Noto Sans TC",sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}}
figure{{margin:16px 0;border:1px solid #ddd;border-radius:8px;padding:8px}}img{{max-width:100%}}
figcaption{{font-size:14px;color:#444;margin-top:6px}}code{{font-size:12px}}</style></head><body>
<h1>{html.escape(a.title)}</h1><p>產生時間：{datetime.datetime.now():%Y-%m-%d %H:%M}</p>
{"<h2>處理步驟</h2><ol>" + steps + "</ol>" if steps else ""}<h2>影像</h2>{"".join(cards)}
{"<h2>結論</h2><p>" + html.escape(a.note) + "</p>" if a.note else ""}</body></html>'''
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
with open(a.out, 'w', encoding='utf-8') as f:
    f.write(page)
print(json.dumps({'ok': True, 'output': a.out, 'n_images': len(cards), 'missing': missing,
                  'kb': round(os.path.getsize(a.out) / 1024, 1)}, ensure_ascii=False))

"""Exposure normalisation: gamma towards a mean brightness of 0.45, then CLAHE on the L channel."""
import json
import os
import sys

import cv2
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
img = cv2.imread(src)
if img is None:
    sys.exit(f'cannot read {src}')
m = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255
g = float(np.clip(np.log(0.45) / np.log(max(m, 0.05)), 0.4, 2.5))
img = cv2.LUT(img, np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8))
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
cv2.imwrite(dst, out)
print(json.dumps({'ok': True, 'output': dst, 'gamma': round(g, 2), 'mean_before': round(m, 3),
                  'mean_after': round(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean() / 255, 3)}))

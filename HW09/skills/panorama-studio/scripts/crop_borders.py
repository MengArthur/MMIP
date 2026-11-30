"""Remove the black border left around a stitched panorama (largest rectangle without black pixels)."""
import json
import os
import sys

import cv2
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
img = cv2.imread(src)
if img is None:
    sys.exit(f'cannot read {src}')
# black border = dark pixels connected to the image edge (dark content inside the photo is kept)
dark = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) <= 8).astype(np.uint8)
n, labels = cv2.connectedComponents(dark, connectivity=4)
edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
mask = (~np.isin(labels, edge[edge > 0])).astype(np.uint8)
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
img, mask = img[y:y + h, x:x + w], mask[y:y + h, x:x + w]
t, b, l, r = 0, mask.shape[0], 0, mask.shape[1]
while True:
    sub = mask[t:b, l:r]
    if sub.size == 0 or sub.mean() > 0.998:
        break
    worst = min((sub.mean(1)[0], 't'), (sub.mean(1)[-1], 'b'), (sub.mean(0)[0], 'l'), (sub.mean(0)[-1], 'r'))[1]
    t += worst == 't'; b -= worst == 'b'; l += worst == 'l'; r -= worst == 'r'
out = img[t:b, l:r]
os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
cv2.imwrite(dst, out)
print(json.dumps({'ok': True, 'output': dst, 'width': out.shape[1], 'height': out.shape[0],
                  'kept_ratio': round(out.shape[0] * out.shape[1] / (h * w), 3)}))

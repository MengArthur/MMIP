"""Strict black-border removal: largest axis-aligned rectangle containing NO border pixels.
Usage: python strict_crop.py <stitched_input> <output>"""
import json, sys
import cv2, numpy as np

src, dst = sys.argv[1], sys.argv[2]
img = cv2.imread(src)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
dark = (gray <= 8).astype(np.uint8)
# border = dark regions connected to the image edge (dark scene content inside the photo is kept)
n, lab = cv2.connectedComponents(dark, connectivity=4)
edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
valid = (~np.isin(lab, edge[edge > 0])).astype(np.uint8)
valid = cv2.erode(valid, np.ones((7, 7), np.uint8))  # 3px safety margin against JPEG/blend seams

# largest rectangle of 1s (histogram + monotonic stack), O(H*W)
H, W = valid.shape
heights = np.zeros(W, int); best = (0, 0, 0, 0, 0)  # area, top, left, h, w
for y in range(H):
    heights = np.where(valid[y] > 0, heights + 1, 0)
    stack = []
    for x in range(W + 1):
        h = heights[x] if x < W else 0
        start = x
        while stack and stack[-1][1] >= h:
            s, sh = stack.pop()
            if sh * (x - s) > best[0]:
                best = (sh * (x - s), y - sh + 1, s, sh, x - s)
            start = s
        stack.append((start, h))
_, t, l, h, w = best
out = img[t:t + h, l:l + w]
cv2.imwrite(dst, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(json.dumps({'ok': True, 'output': dst, 'x': int(l), 'y': int(t), 'width': int(w), 'height': int(h),
                  'kept_ratio': round(w * h / float(valid.sum() or 1), 3)}))

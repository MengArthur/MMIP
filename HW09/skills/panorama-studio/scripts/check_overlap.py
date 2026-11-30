"""Pairwise overlap check for consecutive photos: ORB matches + RANSAC homography inliers."""
import json
import sys

import cv2
import numpy as np


def small(img, side=900):
    h, w = img.shape[:2]
    s = side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img


def pair(a, b):
    orb = cv2.ORB_create(2000)
    ka, da = orb.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = orb.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    if da is None or db is None:
        return 0, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 12:
        return len(good), 0
    src = np.float32([ka[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return len(good), int(mask.sum()) if mask is not None else 0


if __name__ == '__main__':
    paths = sys.argv[1:]
    if len(paths) < 2:
        sys.exit('usage: check_overlap.py <img1> <img2> [...]')
    imgs = [small(cv2.imread(p)) for p in paths]
    rows = []
    for i in range(len(imgs) - 1):
        g, inl = pair(imgs[i], imgs[i + 1])
        rows.append({'pair': [paths[i], paths[i + 1]], 'matches': g, 'inliers': inl, 'stitchable': inl >= 25})
        print(f'{paths[i]} <-> {paths[i + 1]}: matches={g} inliers={inl} {"OK" if inl >= 25 else "WEAK"}')
    print(json.dumps({'pairs': rows, 'all_stitchable': all(r['stitchable'] for r in rows)}, ensure_ascii=False))

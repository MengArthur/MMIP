"""Stitch photos with the OpenCV Stitcher. usage: stitch.py --mode panorama|scans --out OUT img1 img2 ..."""
import argparse
import json
import os
import sys

import cv2

ERR = {1: 'ERR_NEED_MORE_IMGS', 2: 'ERR_HOMOGRAPHY_EST_FAIL', 3: 'ERR_CAMERA_PARAMS_ADJUST_FAIL'}

ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='panorama', choices=['panorama', 'scans'])
ap.add_argument('--out', required=True)
ap.add_argument('images', nargs='+')
a = ap.parse_args()
imgs = []
for p in a.images:
    img = cv2.imread(p)
    if img is None:
        sys.exit(f'cannot read {p}')
    s = 1600 / max(img.shape[:2])
    imgs.append(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img)
st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA if a.mode == 'panorama' else cv2.Stitcher_SCANS)
status, pano = st.stitch(imgs)
if status != cv2.Stitcher_OK:
    print(json.dumps({'ok': False, 'error': ERR.get(status, status), 'hint': 'see references/troubleshooting.md'}))
    sys.exit(1)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
cv2.imwrite(a.out, pano)
print(json.dumps({'ok': True, 'output': a.out, 'width': pano.shape[1], 'height': pano.shape[0], 'mode': a.mode,
                  'n_inputs': len(imgs)}))

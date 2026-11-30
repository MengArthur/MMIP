"""
Downloads the stitching test photos into Data/stitch/ (run once; the files are committed so every run uses the
same inputs). Source: OpenCV's own stitching test set (github.com/opencv/opencv_extra, testdata/stitching,
Apache-2.0), the photos OpenCV uses to test its Stitcher:
  boat1-3      a harbour shot by rotating the camera (the stitching task)
  newspaper1   an unrelated photo mixed into the folder: the agent has to notice that it does not overlap
"""

import os

import requests

from .common import DATA_DIR, USER_AGENT

BASE_URL = 'https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/'
FILES = ['boat1.jpg', 'boat2.jpg', 'boat3.jpg', 'newspaper1.jpg']


def download_stitch_set(force=False):
    d = os.path.join(DATA_DIR, 'stitch')
    os.makedirs(d, exist_ok=True)
    for f in FILES:
        p = os.path.join(d, f)
        if os.path.exists(p) and not force:
            continue
        r = requests.get(BASE_URL + f, timeout=60, headers={'User-Agent': USER_AGENT})
        r.raise_for_status()
        with open(p, 'wb') as fh:
            fh.write(r.content)
        print(f'downloaded {f} ({len(r.content) // 1024} KB)')
    return [os.path.join(d, f) for f in FILES]


if __name__ == '__main__':
    download_stitch_set()

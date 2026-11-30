"""
作業二: image functions (OpenCV) + the photo-fetching function.

  6. analyze_image   size, exposure, contrast, sharpness, dominant colours, keypoints; with `compare_with` it also
                     estimates how much two photos overlap (ORB matches + RANSAC homography) -> can they be stitched?
  7. edit_image      a pipeline of operations (auto_enhance, gamma, clahe, sharpen, denoise, crop_borders, resize,
                     rotate, grayscale, edges) and an optional before / after comparison image
  8. stitch_images   OpenCV Stitcher (panorama = rotating camera, scans = flat documents / translating camera)
  9. fetch_photo     search Wikimedia Commons (free licences) and download photos, keeping title / author / licence
"""

import os
import re
import time

import cv2
import numpy as np
import requests

from .common import USER_AGENT, rel, resolve, sha1, work_path
from .registry import Tool


def _read(path):
    img = cv2.imread(resolve(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'讀不到影像：{path}')
    return img


def _write(img, name):
    path = work_path(os.path.join('images', name))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return rel(path)


def _small(img, side=640):
    h, w = img.shape[:2]
    s = side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def _stats(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = _small(gray, 1024)
    brightness, contrast = float(g.mean()), float(g.std())
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    black = float((cv2.cvtColor(_small(img, 1024), cv2.COLOR_BGR2GRAY) < 8).mean())
    return {'brightness': round(brightness, 1), 'contrast': round(contrast, 1), 'sharpness': round(sharp, 1),
            'exposure': '偏暗' if brightness < 85 else '偏亮' if brightness > 185 else '正常',
            'focus': '模糊' if sharp < 60 else '清晰', 'black_border_ratio': round(black, 3)}


def _dominant(img, k=3):
    px = _small(img, 96).reshape(-1, 3).astype(np.float32)
    _, labels, centers = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3,
                                    cv2.KMEANS_PP_CENTERS)
    share = np.bincount(labels.ravel(), minlength=k) / len(labels)
    order = np.argsort(-share)
    return [{'rgb_hex': '#%02x%02x%02x' % tuple(int(c) for c in centers[i][::-1]), 'share': round(float(share[i]), 2)}
            for i in order]


def _overlap(a, b):
    """Fraction of ORB matches consistent with one homography and the overlap area it implies."""
    orb = cv2.ORB_create(2000)
    ga, gb = [cv2.cvtColor(_small(x, 900), cv2.COLOR_BGR2GRAY) for x in (a, b)]
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None:
        return {'matches': 0, 'inliers': 0, 'stitchable': False}
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    res = {'matches': len(good), 'inliers': 0, 'stitchable': False}
    if len(good) >= 12:
        src = np.float32([ka[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
        dst = np.float32([kb[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is not None:
            inl = int(mask.sum())
            h, w = ga.shape
            corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)
            hb, wb = gb.shape
            poly = np.zeros((hb, wb), np.uint8)
            cv2.fillConvexPoly(poly, np.int32(corners.reshape(-1, 2)), 1)
            res.update(inliers=inl, overlap_ratio=round(float(poly.mean()), 2), stitchable=inl >= 25)
    return res


# ---------------------------------------------------------------- 6. analyze
def analyze_image(path, compare_with=None):
    img = _read(path)
    h, w = img.shape[:2]
    out = {'path': rel(resolve(path)), 'width': w, 'height': h,
           'file_kb': round(os.path.getsize(resolve(path)) / 1024, 1), **_stats(img), 'dominant_colors': _dominant(img),
           'keypoints': len(cv2.ORB_create(2000).detect(cv2.cvtColor(_small(img, 900), cv2.COLOR_BGR2GRAY), None))}
    if compare_with:
        out['overlap_with'] = {'other': compare_with, **_overlap(img, _read(compare_with))}
    return out


# ---------------------------------------------------------------- 7. edit
def _content_mask(img, thresh=8):
    """1 = image content, 0 = the black border. Only dark regions connected to the image edge count as border,
    so dark content inside the photo (shadows, reflections) is not cut away."""
    dark = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) <= thresh).astype(np.uint8)
    n, labels = cv2.connectedComponents(dark, connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = np.isin(labels, edge[edge > 0])
    return (~border).astype(np.uint8)


def _crop_borders(img, thresh=8):
    """Largest axis-aligned rectangle without the black area a stitched panorama leaves around its border."""
    mask = _content_mask(img, thresh)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    img, mask = img[y:y + h, x:x + w], mask[y:y + h, x:x + w]
    # shrink the rectangle until it contains (almost) no black pixels
    top, bot, left, right = 0, mask.shape[0], 0, mask.shape[1]
    for _ in range(2000):
        sub = mask[top:bot, left:right]
        if sub.size == 0 or sub.mean() > 0.998:
            break
        rows, cols = sub.mean(1), sub.mean(0)
        worst = min((rows[0], 't'), (rows[-1], 'b'), (cols[0], 'l'), (cols[-1], 'r'))[1]
        top += worst == 't'; bot -= worst == 'b'; left += worst == 'l'; right -= worst == 'r'
    return img[top:bot, left:right]


def _gamma(img, g):
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def _clahe(img, clip=2.0):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _auto_enhance(img):
    b = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255
    if b < 0.35:            # gamma that moves the mean towards 0.45
        img = _gamma(img, max(0.4, np.log(0.45) / np.log(max(b, 0.05))))
    return _clahe(img, 2.0)


OPS = ('auto_enhance（自動提亮 + 增強對比）', 'gamma:數值（小於 1 提亮，例如 gamma:0.6）', 'clahe', 'sharpen', 'denoise',
       'crop_borders（裁掉拼接後的黑邊）', 'resize:最長邊像素（例如 resize:1280）', 'rotate:角度（90、180、270）', 'grayscale', 'edges')


def _apply(img, op):
    name, _, arg = str(op).partition(':')
    name = name.strip().lower()
    if name == 'auto_enhance':
        return _auto_enhance(img)
    if name == 'gamma':
        return _gamma(img, float(arg or 0.7))
    if name == 'clahe':
        return _clahe(img, float(arg or 2.0))
    if name == 'sharpen':
        blur = cv2.GaussianBlur(img, (0, 0), 2)
        return cv2.addWeighted(img, 1.6, blur, -0.6, 0)
    if name == 'denoise':
        return cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)
    if name == 'crop_borders':
        return _crop_borders(img)
    if name == 'resize':
        return _small(img, int(arg or 1280))
    if name == 'rotate':
        k = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[int(arg or 90)]
        return cv2.rotate(img, k)
    if name == 'grayscale':
        return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if name == 'edges':
        e = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 80, 160)
        return cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)
    raise ValueError(f'不支援的操作 {op}；可用：{OPS}')


def edit_image(path, operations, make_comparison=False):
    src = _read(path)
    img = src
    for op in operations:
        img = _apply(img, op)
    base = os.path.splitext(os.path.basename(str(path)))[0]
    tag = sha1([rel(resolve(path)), operations])[:6]
    out = {'input': rel(resolve(path)), 'operations': operations, 'output': _write(img, f'{base}_edit_{tag}.jpg'),
           'width': img.shape[1], 'height': img.shape[0], 'before': _stats(src), 'after': _stats(img)}
    if make_comparison:
        a, b = _small(src, 900), _small(img, 900)
        h = max(a.shape[0], b.shape[0])
        pad = lambda x: cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        out['comparison'] = _write(np.hstack([pad(a), pad(b)]), f'{base}_compare_{tag}.jpg')
    return out


# ---------------------------------------------------------------- 8. stitch
_STATUS = {1: '需要更多影像：照片之間找不到足夠的重疊（ERR_NEED_MORE_IMGS）',
           2: '無法估計單應性矩陣：重疊區特徵太少，或該改用 scans 模式（ERR_HOMOGRAPHY_EST_FAIL）',
           3: '相機參數調整失敗（ERR_CAMERA_PARAMS_ADJUST_FAIL）'}


def stitch_images(paths, mode='panorama', output_name='panorama'):
    if len(paths) < 2:
        raise ValueError('至少需要 2 張影像')
    imgs = [_small(_read(p), 1200) for p in paths]
    st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA if mode == 'panorama' else cv2.Stitcher_SCANS)
    t0 = time.perf_counter()
    status, pano = st.stitch(imgs)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(_STATUS.get(status, f'拼接失敗（status={status}）'))
    name = re.sub(r'[^\w\-]', '_', output_name)[:40] + f'_{sha1([paths, mode])[:6]}.jpg'
    return {'output': _write(pano, name), 'mode': mode, 'n_inputs': len(paths), 'width': pano.shape[1],
            'height': pano.shape[0], 'stitch_seconds': round(time.perf_counter() - t0, 2),
            'black_border_ratio': _stats(pano)['black_border_ratio'],
            'hint': '全景四周常有黑邊，可用 edit_image 的 crop_borders 裁掉'}


# ---------------------------------------------------------------- 9. fetch photo
def _strip_html(s):
    return re.sub(r'<[^>]+>', '', s or '').strip()


def fetch_photo(query, n=1, min_width=800):
    n = max(1, min(int(n), 4))
    r = requests.get('https://commons.wikimedia.org/w/api.php', timeout=30, headers={'User-Agent': USER_AGENT},
                     params={'action': 'query', 'generator': 'search', 'gsrsearch': f'{query} filetype:bitmap',
                             'gsrnamespace': 6, 'gsrlimit': 12, 'prop': 'imageinfo', 'format': 'json',
                             'iiprop': 'url|size|mime|extmetadata', 'iiurlwidth': 1280})
    r.raise_for_status()
    pages = sorted(r.json().get('query', {}).get('pages', {}).values(), key=lambda p: p.get('index', 99))
    photos = []
    for p in pages:
        ii = (p.get('imageinfo') or [{}])[0]
        if ii.get('mime') not in ('image/jpeg', 'image/png') or ii.get('width', 0) < min_width:
            continue
        url = ii.get('thumburl') or ii['url']
        img = requests.get(url, timeout=60, headers={'User-Agent': USER_AGENT})
        img.raise_for_status()
        path = work_path(os.path.join('photos', sha1(url)[:12] + '.jpg'))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(img.content)
        meta = ii.get('extmetadata', {})
        photos.append({'path': rel(path), 'title': p['title'].removeprefix('File:'),
                       'author': _strip_html(meta.get('Artist', {}).get('value'))[:80],
                       'license': meta.get('LicenseShortName', {}).get('value'), 'page': ii.get('descriptionurl')})
        if len(photos) == n:
            break
    if not photos:
        raise ValueError(f'Wikimedia Commons 找不到「{query}」的照片，請換英文關鍵字')
    return {'query': query, 'paths': [p['path'] for p in photos], 'photos': photos, 'source': 'commons.wikimedia.org'}


TOOLS = [
    Tool('analyze_image', '分析影像：尺寸、曝光（亮度）、對比、清晰度、主要顏色、特徵點數；給 compare_with 時估計兩張照片的重疊程度，判斷能否拼接',
         {'path': {'type': 'string', 'description': '影像路徑（相對於 HW09/）'},
          'compare_with': {'type': 'string', 'description': '另一張影像路徑（選填）', 'default': None}},
         analyze_image, ['path'], group='image', cacheable=True, file_args=('path', 'compare_with'),
         example={'path': 'Data/stitch/boat1.jpg', 'compare_with': 'Data/stitch/boat2.jpg'}),
    Tool('edit_image', '依序套用影像處理操作並輸出新檔：' + '、'.join(OPS) + '；make_comparison=true 會另存處理前後對照圖',
         {'path': {'type': 'string', 'description': '輸入影像路徑'},
          'operations': {'type': 'array', 'description': '操作清單，例如 ["crop_borders", "auto_enhance"]'},
          'make_comparison': {'type': 'boolean', 'description': '是否輸出處理前後對照圖', 'default': False}},
         edit_image, ['path', 'operations'], group='image', cacheable=True, file_args=('path',),
         example={'path': 'Data/stitch/boat1.jpg', 'operations': ['resize:800', 'auto_enhance'], 'make_comparison': True}),
    Tool('stitch_images', '把多張有重疊的照片拼接成一張全景圖（Image Stitching）；mode=panorama 適用轉動相機拍的風景，scans 適用平面文件或平移拍攝',
         {'paths': {'type': 'array', 'description': '影像路徑清單（依拍攝順序）'},
          'mode': {'type': 'string', 'description': '拼接模式', 'enum': ['panorama', 'scans'], 'default': 'panorama'},
          'output_name': {'type': 'string', 'description': '輸出檔名（不含副檔名）', 'default': 'panorama'}},
         stitch_images, ['paths'], group='image', cacheable=True, file_args=('paths',),
         example={'paths': ['Data/stitch/boat1.jpg', 'Data/stitch/boat2.jpg', 'Data/stitch/boat3.jpg']}),
    Tool('fetch_photo', '上網取得照片：在 Wikimedia Commons（自由授權圖庫）搜尋並下載照片，回傳檔案路徑、作者與授權',
         {'query': {'type': 'string', 'description': '搜尋關鍵字（英文效果較好，例如 Taipei 101 night）'},
          'n': {'type': 'integer', 'description': '張數 1–4', 'default': 1},
          'min_width': {'type': 'integer', 'description': '最小寬度（像素）', 'default': 800}},
         fetch_photo, ['query'], group='photo', cacheable=True, example={'query': 'Taipei 101 night', 'n': 1}),
]

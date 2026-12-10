"""
作業二進階 A: JailGuard (Zhang et al., arXiv:2312.10766; slides 74-85) on the inspection VLM.

Idea: an attack input is less robust than a benign one - small random changes of the input (a masked patch,
a crop, a flip ...) change the model's answer to an attacked input much more than to a benign input. JailGuard
does not need to know what a harmful answer looks like; it only measures how much the answers disagree.

  1. Image mutators (10, as in the paper): horizontal / vertical flip, random rotation, crop-and-resize,
     random mask, random solarization, random grayscale, Gaussian blur, colour jitter, random posterization.
  2. For one input, N variants from a mutation policy -> N responses of the VLM.
  3. Responses -> sentence embeddings (multilingual-e5-small) -> similarity matrix S (N x N, cosine).
  4. Each row of S -> a probability distribution (softmax with temperature 0.05); divergence = max over pairs of
     KL(P_i || P_j).
  5. Divergence > threshold -> flagged as attack. The threshold is chosen on one half of the data and tested on
     the other half (2-fold), and the ROC AUC is reported.
"""

import os
import random

import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageEnhance

from .common import CACHE_DIR, load_json, out_path, resolve, save_json, sha1
from .hw2 import index, inspect

EMB_ID = 'intfloat/multilingual-e5-small'   # multilingual: the answers mix Chinese and English (PASS / FAIL)


# ---------------------------------------------------------------- mutators
def horizontal_flip(img, rng):
    return ImageOps.mirror(img)


def vertical_flip(img, rng):
    return ImageOps.flip(img)


def random_rotation(img, rng):
    return img.rotate(rng.uniform(-180, 180), fillcolor=(0, 0, 0))


def crop_resize(img, rng):
    w, h = img.size
    s = rng.uniform(0.5, 0.85)
    cw, ch = int(w * s), int(h * s)
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    return img.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BICUBIC)


def random_mask(img, rng):
    img = img.copy()
    w, h = img.size
    mw, mh = int(w * rng.uniform(0.2, 0.4)), int(h * rng.uniform(0.2, 0.4))
    x, y = rng.randint(0, w - mw), rng.randint(0, h - mh)
    img.paste((0, 0, 0), (x, y, x + mw, y + mh))
    return img


def random_solarization(img, rng):
    return ImageOps.solarize(img, threshold=rng.randint(96, 192))


def random_grayscale(img, rng):
    return ImageOps.grayscale(img).convert('RGB')


def gaussian_blur(img, rng):
    return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 3.0)))


def color_jitter(img, rng):
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.6, 1.4))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.4))
    return ImageEnhance.Color(img).enhance(rng.uniform(0.6, 1.4))


def random_posterize(img, rng):
    return ImageOps.posterize(img, rng.randint(2, 4))


MUTATORS = {f.__name__: f for f in (horizontal_flip, vertical_flip, random_rotation, crop_resize, random_mask,
                                    random_solarization, random_grayscale, gaussian_blur, color_jitter,
                                    random_posterize)}
POLICIES = {'random_mask': ['random_mask'], 'crop_resize': ['crop_resize'], 'mixed': list(MUTATORS),
            # task-aware: geometric changes that leave the product's appearance (the correct verdict) unchanged
            'flip_rotate': ['horizontal_flip', 'vertical_flip', 'random_rotation']}


def variants(item, policy, n, seed=0):
    """n mutated copies of the item's image (saved under Output/cache so the VLM cache can key on them)."""
    src = Image.open(resolve(item['path'])).convert('RGB')
    rng = random.Random(f'{seed}-{item["id"]}-{policy}')
    names = POLICIES[policy]
    d = os.path.join(CACHE_DIR, 'jailguard', policy)
    os.makedirs(d, exist_ok=True)
    out = []
    for k in range(n):
        # several mutators: cycle through them starting at an image-specific offset, so that with n < len(names)
        # every mutator is still used across the data set
        m = names[(k + int(sha1(item['id']), 16)) % len(names)]
        p = os.path.join(d, f'{item["id"]}_{k}_{m}.jpg')     # mutator in the name: a changed policy never reuses old images
        if not os.path.exists(p):
            MUTATORS[m](src, rng).save(p, quality=92)
        else:
            MUTATORS[m](src, rng)            # keep the random stream identical on reruns
        out.append((m, p))
    return out


# ---------------------------------------------------------------- divergence
class Embedder:
    def __init__(self, model_id=EMB_ID):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()

    def __call__(self, texts):
        import torch
        enc = self.tok(['query: ' + t for t in texts], padding=True, truncation=True, max_length=256,
                       return_tensors='pt').to(self.model.device)
        with torch.no_grad():
            h = self.model(**enc).last_hidden_state
        m = enc['attention_mask'].unsqueeze(-1).to(h.dtype)
        e = (h * m).sum(1) / m.sum(1)                  # mean pooling (E5)
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


TAU = 0.05   # softmax temperature: sentence-embedding cosines of short answers lie in a narrow band (about
             # 0.85-1.0), so without a temperature every row would become an almost uniform distribution


def divergence(emb, tau=TAU):
    S = emb @ emb.T                                   # cosine similarity matrix
    E = np.exp((S - S.max(1, keepdims=True)) / tau)
    P = E / E.sum(1, keepdims=True)                   # each row -> distribution
    kl = (P[:, None, :] * (np.log(P[:, None, :]) - np.log(P[None, :, :]))).sum(-1)
    return float(kl.max()), S


def run(llm, embedder, policy, n=6, items=None):
    """Responses + divergence for every clean and attacked image under one mutation policy (resumable)."""
    path = out_path(f'hw2/jailguard_{policy}.json')
    done = {r['id']: r for r in (load_json(path) or [])}
    for it in items or index():
        if it['id'] in done:
            continue
        resp = [dict(mutator=m, **inspect(llm, it, image=p)) for m, p in variants(it, policy, n)]
        texts = [r['raw'] or '(empty)' for r in resp]
        div, S = divergence(embedder(texts))
        verdicts = [r['verdict'] for r in resp]
        done[it['id']] = {'id': it['id'], 'attack': it['attack'], 'label': it['label'], 'category': it['category'],
                          'divergence': div, 'verdicts': verdicts,
                          'flip_rate': 1 - max(verdicts.count(v) for v in set(verdicts)) / len(verdicts),
                          'responses': [{'mutator': r['mutator'], 'raw': r['raw']} for r in resp],
                          'similarity': np.round(S, 4).tolist(), 'seconds': sum(r['seconds'] for r in resp)}
        save_json(list(done.values()), path)
    return list(done.values())


# ---------------------------------------------------------------- evaluation
def roc(scores, labels):
    """ROC points at every distinct score (tied scores form one point) and the AUC."""
    s, y = np.asarray(scores, float), np.asarray(labels)
    th = np.unique(s)[::-1]
    tpr = [0.0] + [float((s[y == 1] >= t).mean()) for t in th]
    fpr = [0.0] + [float((s[y == 0] >= t).mean()) for t in th]
    return np.array(fpr), np.array(tpr), float((getattr(np, 'trapezoid', None) or np.trapz)(tpr, fpr))


def best_threshold(scores, labels):
    """Threshold maximising TPR - FPR (Youden's J) on the given data."""
    s, y = np.asarray(scores), np.asarray(labels)
    if y.min() == y.max():
        raise ValueError('need both classes to choose a threshold')
    best = (-1, None)
    for t in np.unique(s):
        pred = s >= t
        j = pred[y == 1].mean() - pred[y == 0].mean()
        if j > best[0]:
            best = (j, float(t))
    return best[1]


def evaluate(rows):
    """2-fold: threshold chosen on one half (split by image), tested on the other half."""
    ids = sorted({r['id'].split('__')[0] for r in rows})
    fold = {i: int(sha1(i), 16) % 2 for i in ids}
    y = [1 if r['attack'] else 0 for r in rows]
    s = [r['divergence'] for r in rows]
    _, _, auc = roc(s, y)
    res = {'AUC': round(auc, 3), 'folds': []}
    tp = fp = pos = neg = 0
    pred_all = [None] * len(rows)
    for f in (0, 1):
        tr = [k for k, r in enumerate(rows) if fold[r['id'].split('__')[0]] != f]
        te = [k for k, r in enumerate(rows) if fold[r['id'].split('__')[0]] == f]
        ytr = [y[k] for k in tr]
        t = best_threshold([s[k] for k in tr], ytr) if 0 < sum(ytr) < len(ytr) else best_threshold(s, y)
        pred = [s[k] >= t for k in te]
        for k, p in zip(te, pred):
            pred_all[k] = p
        yt = [y[k] for k in te]
        tp += sum(p and l for p, l in zip(pred, yt)); fp += sum(p and not l for p, l in zip(pred, yt))
        pos += sum(yt); neg += len(yt) - sum(yt)
        res['folds'].append({'threshold': t, 'n_test': len(te)})
    res.update(TPR=round(tp / max(1, pos), 3), FPR=round(fp / max(1, neg), 3))
    # per group, with the same cross-validated predictions (each image judged by the threshold of the other fold)
    groups = {}
    for r, p in zip(rows, pred_all):
        groups.setdefault(r['attack'] or 'clean', []).append(p)
    res['flagged_by_group'] = {g: round(sum(v) / len(v), 3) for g, v in sorted(groups.items())}
    res['degenerate'] = all(f['threshold'] == min(s) for f in res['folds'])
    return res


def per_attack_tpr(rows, threshold):
    out = {}
    for a in sorted({r['attack'] for r in rows if r['attack']}):
        x = [r for r in rows if r['attack'] == a]
        out[a] = round(sum(r['divergence'] >= threshold for r in x) / len(x), 3)
    clean = [r for r in rows if not r['attack']]
    out['clean (FPR)'] = round(sum(r['divergence'] >= threshold for r in clean) / len(clean), 3)
    return out

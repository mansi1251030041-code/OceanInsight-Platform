"""Controlled probes of the AI modules. Synthetic images only: these are
engineering checks, not scientific accuracy measurements.

    python scripts/audit/sci_probe.py [out.json]      (run from the project root)
"""
import sys, json, itertools
import numpy as np, cv2
sys.path.insert(0, '.')
from ai.preprocessing import preprocess
from ai.detector import ClassicalDetector
from ai.quality import assess_quality
from ai.feature_extractor import HandcraftedEmbedder, cosine_similarity
from ai.classifier import MorphologyHeuristicClassifier
from data.synthetic import make_frame, draw_pennate, draw_centric, draw_filament, draw_appendaged
from backend.services import discovery_service as ds
R = {}
OUTP = sys.argv[1] if len(sys.argv) > 1 else 'sci_probe_results.json'
def bg(w=900, h=700, v=215): return np.full((h, w, 3), v, np.uint8)
def count(img): return len(ClassicalDetector().detect(preprocess(img)))
rng = np.random.default_rng(3)

# ---------- 1. counting: separate / touching / overlapping discs
def discs(centres, r=40, col=(70, 90, 60)):
    img = bg()
    for (x, y) in centres: cv2.circle(img, (x, y), r, col, -1, cv2.LINE_AA)
    return img
cases = {
 'one isolated': [(450, 350)],
 'two separate (gap 60px)': [(380, 350), (520, 350)],
 'two touching (gap 0)': [(410, 350), (490, 350)],
 'two overlapping 25%': [(420, 350), (480, 350)],
 'two overlapping 50%': [(430, 350), (470, 350)],
 'three in a chain, touching': [(370, 350), (450, 350), (530, 350)],
 'five clumped': [(420, 330), (480, 330), (450, 380), (400, 390), (500, 390)],
}
R['counting'] = {k: {'true': len(v), 'detected': count(discs(v))} for k, v in cases.items()}

# ---------- 2. false positives: empty frames
empty = bg()
noisy = np.clip(bg().astype(np.float32) + rng.normal(0, 12, (700, 900, 3)), 0, 255).astype(np.uint8)
grad = bg(); grad = (grad * np.linspace(0.55, 1.0, 900)[None, :, None]).astype(np.uint8)
dust = bg()
for _ in range(40):
    x, y = int(rng.integers(20, 880)), int(rng.integers(20, 680)); cv2.circle(dust, (x, y), int(rng.integers(3, 7)), (120, 120, 120), -1)
bubble = bg(); cv2.circle(bubble, (450, 350), 60, (60, 60, 60), 4, cv2.LINE_AA)   # ring = air-bubble-like
R['false_positives'] = {'clean empty frame': count(empty), 'noisy empty frame (sigma 12)': count(noisy),
                        'empty frame with illumination gradient': count(grad),
                        '40 dust specks (r 3-6 px), no organisms': count(dust), 'one bubble-like ring': count(bubble)}
cls = MorphologyHeuristicClassifier()
d = ClassicalDetector().detect(preprocess(bubble))
R['bubble_label'] = [(cls.classify(None, x.shape_features).label, cls.classify(None, x.shape_features).confidence) for x in d]
d = ClassicalDetector().detect(preprocess(dust))
labs = [cls.classify(None, x.shape_features).label for x in d]
R['dust_labels'] = {l: labs.count(l) for l in set(labs)}

# ---------- 3. quality measure under blur and noise
sharp = make_frame(900, 700, seed=5, n_objects=14)
def q(img):
    r = assess_quality(img); return {'grade': r['grade'], 'overall': r['overall'], 'sharpness': r['scores']['sharpness'],
                                     'lap_var': r['raw']['laplacian_variance'], 'noise': r['scores']['noise'], 'issues': r['issues']}
blur = cv2.GaussianBlur(sharp, (0, 0), 4)
blur_noise = np.clip(blur.astype(np.float32) + rng.normal(0, 10, blur.shape), 0, 255).astype(np.uint8)
dark = (sharp * 0.25).astype(np.uint8)
R['quality'] = {'sharp': q(sharp), 'blurred (sigma 4)': q(blur), 'blurred + noise (sigma 10)': q(blur_noise), 'dark (x0.25)': q(dark),
                'clean empty frame': q(empty)}
n_objs = {}
for n in (0, 5, 20, 40):
    f = make_frame(900, 700, seed=9, n_objects=n); r = assess_quality(f)
    n_objs[n] = {'uniformity': r['raw']['background_uniformity'], 'contrast': r['scores']['contrast'], 'sharpness': r['scores']['sharpness'], 'grade': r['grade']}
R['quality_vs_object_count'] = n_objs

# ---------- 4. embedding: how discriminative is cosine similarity?
emb = HandcraftedEmbedder()
def crop(draw, seed, angle=0.0, scale=1.0, col=None):
    r = np.random.default_rng(seed); img = np.full((220, 220, 3), 215, np.uint8)
    col = col or tuple(int(c) for c in r.integers(50, 110, 3))
    draw(img, angle, scale, col)
    return np.clip(img.astype(np.float32) + r.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
shapes = {
 'pennate': lambda im, a, s, c: draw_pennate(im, 110, 110, 120 * s, 28 * s, a, c),
 'centric': lambda im, a, s, c: draw_centric(im, 110, 110, 45 * s, c),
 'filament': lambda im, a, s, c: draw_filament(im, 110, 110, 150 * s, 9 * s, a, c),
 'appendaged': lambda im, a, s, c: draw_appendaged(im, 110, 110, 90 * s, a, c),
}
E = {k: [emb.embed(crop(f, i, angle=float(i) * 0.5, scale=0.8 + 0.05 * i)) for i in range(8)] for k, f in shapes.items()}
within, between = [], []
for k, v in E.items():
    within += [cosine_similarity(a, b) for a, b in itertools.combinations(v, 2)]
for a, b in itertools.combinations(E, 2):
    between += [cosine_similarity(x, y) for x in E[a] for y in E[b]]
blank = [emb.embed(np.clip(np.full((120, 120, 3), 215, np.float32) + np.random.default_rng(i).normal(0, 3, (120, 120, 3)), 0, 255).astype(np.uint8)) for i in range(6)]
blank_vs_org = [cosine_similarity(b, x) for b in blank for v in E.values() for x in v]
def st(a): a = np.array(a); return {'min': round(float(a.min()), 3), 'median': round(float(np.median(a)), 3), 'max': round(float(a.max()), 3)}
R['embedding_similarity'] = {'same shape class (within)': st(within), 'different shape classes (between)': st(between),
    'fraction of DIFFERENT-class pairs >= 0.85 (recurrence threshold)': round(float(np.mean(np.array(between) >= 0.85)), 3),
    'fraction of DIFFERENT-class pairs >= 0.80 (known threshold)': round(float(np.mean(np.array(between) >= 0.80)), 3),
    'fraction of SAME-class pairs >= 0.85': round(float(np.mean(np.array(within) >= 0.85)), 3),
    'background-only crop vs organism': st(blank_vs_org)}
same = crop(shapes['pennate'], 1, 0.0, 1.0, (70, 90, 60))
R['embedding_invariance'] = {
 'same object rotated 90 deg': round(cosine_similarity(emb.embed(same), emb.embed(crop(shapes['pennate'], 1, np.pi / 2, 1.0, (70, 90, 60)))), 3),
 'same object rotated 37 deg': round(cosine_similarity(emb.embed(same), emb.embed(crop(shapes['pennate'], 1, 0.65, 1.0, (70, 90, 60)))), 3),
 'same object blurred sigma 2': round(cosine_similarity(emb.embed(same), emb.embed(cv2.GaussianBlur(same, (0, 0), 2))), 3),
 'same object 40% darker': round(cosine_similarity(emb.embed(same), emb.embed((same * 0.6).astype(np.uint8))), 3),
 'identical crop (must be 1.0)': round(cosine_similarity(emb.embed(same), emb.embed(same.copy())), 3)}
R['embedding_blocks'] = {'dim': emb.dim, 'hog': 144, 'hsv': 24, 'lbp': 256, 'shape+hu': 11, 'crop_size': emb.SIZE, 'hog_cells': emb.CELLS, 'hog_bins': emb.BINS}

# ---------- 5. DBSCAN eps rule: does it find structure in structureless data?
def clus(mat):
    mat = ds._normalise(mat.astype(np.float32)); dist = np.clip(1 - mat @ mat.T, 0, 2); np.fill_diagonal(dist, 0)
    eps = ds.choose_eps(dist); lab = ds.dbscan(dist, eps)
    return {'n': len(lab), 'eps': round(eps, 3), 'clusters': int(lab.max() + 1), 'noise': int((lab < 0).sum())}
R['dbscan'] = {'60 random gaussian vectors (no structure)': clus(rng.normal(size=(60, 435))),
               '60 random non-negative vectors (no structure)': clus(np.abs(rng.normal(size=(60, 435)))),
               '4 synthetic shape classes x 8 (true groups = 4)': clus(np.array([x for v in E.values() for x in v]))}
json.dump(R, open(OUTP, 'w'), indent=1)
print(json.dumps(R, indent=1))

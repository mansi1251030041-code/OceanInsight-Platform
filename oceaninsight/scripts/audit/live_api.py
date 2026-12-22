"""Black-box HTTP audit of a running OceanInsight server (62 checks).

Start the server on an EMPTY scratch database and WITHOUT a registered model
(OI_MODELS_DIR set to an empty folder): this script uploads, reviews and deletes
samples, and its expectations are those of the classical engine.

    python scripts/audit/live_api.py http://127.0.0.1:8000 . audit_result.json
"""
import sys, io, json, time, hashlib
import httpx, numpy as np, cv2
BASE, PROJ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, PROJ)
from data.synthetic import make_frame
c = httpx.Client(base_url=BASE, timeout=120)
_model = c.get('/api/system/status').json()['model']
if _model['mode'] != 'DEMO':
    sys.exit(f"This script checks the classical engine, but the server at {BASE} has a trained model registered "
             f"({_model['model_name']}). Start the server with OI_MODELS_DIR set to an empty folder.")
res = []
def rec(name, ok, detail=''):
    res.append({'check': name, 'ok': bool(ok), 'detail': str(detail)[:300]}); print(('PASS ' if ok else 'FAIL ') + name, '|', str(detail)[:160])
def png(img):
    return cv2.imencode('.png', img)[1].tobytes()
def upload(data, name='frame.png', **f):
    return c.post('/api/analysis/upload', files={'file': (name, io.BytesIO(data), 'image/png')}, data={k: str(v) for k, v in f.items()})
def wait(sid, t=90):
    t0 = time.time()
    while time.time() - t0 < t:
        p = c.get(f'/api/analysis/{sid}/progress').json()
        if p['status'] in ('completed', 'failed'): return p
        time.sleep(0.4)
    return p

# --- pages and static
for path in ('/', '/app', '/favicon.ico', '/static/js/app.js', '/static/vendor/chart.umd.js', '/api/docs', '/api/openapi.json'):
    r = c.get(path); rec(f'GET {path}', r.status_code == 200, r.status_code)
r = c.get('/api/system/health'); rec('health', r.status_code == 200 and r.json()['status'] == 'ok', r.text[:120])
st = c.get('/api/system/status').json(); rec('status reports DEMO mode and no metrics', st['model']['mode'] == 'DEMO' and st['model']['metrics'] is None, st['model']['banner'])
m = c.get('/api/system/model').json()
rec('model endpoint does not expose an absolute filesystem path', not str(m.get('models_dir', '')).startswith('/') and ':\\' not in str(m.get('models_dir', '')), m.get('models_dir'))

# --- upload: happy path with environmental data
f1 = png(make_frame(900, 700, seed=11, n_objects=14))
r = upload(f1, 'station_a.png', location='Station A', latitude=18.52, longitude=73.85, temperature_c=27.5, ph=8.1, salinity_ppt=35, depth_m=2, analyst='Tester')
rec('upload accepted (202)', r.status_code == 202, r.text[:120]); sid1 = r.json()['sample_id']
p = wait(sid1); rec('analysis completes', p['status'] == 'completed', p.get('error_message'))
d1 = c.get(f'/api/samples/{sid1}').json()
rec('sample detail has detections, quality, environment', d1['total'] > 0 and d1.get('image_quality') and d1.get('environmental'), f"total={d1['total']}")
rec('fresh install: every detection UNRESOLVED (no reference library)', set((d1.get('boundary') or {}).keys()) <= {'UNRESOLVED', 'INSUFFICIENT_QUALITY'}, d1.get('boundary'))
rec('count on 14-object synthetic frame within +/-3 of ground truth', abs(d1['total'] - 14) <= 3, f"detected {d1['total']} vs 14 drawn")

# --- upload: negative paths
r = upload(b'not an image', 'x.png'); rec('corrupt image refused (400)', r.status_code == 400, r.status_code)
r = upload(f1, 'x.exe'); rec('bad extension refused (415)', r.status_code == 415, r.status_code)
r = upload(b'', 'x.png'); rec('empty file refused (400)', r.status_code == 400, r.status_code)
r = upload(png(np.zeros((20, 20, 3), np.uint8)), 't.png'); rec('tiny image refused (400)', r.status_code == 400, r.status_code)
r = upload(f1, 'a.png', ph=99); rec('out-of-range pH refused (422)', r.status_code == 422, r.status_code)
r = upload(f1, 'a.png', latitude='abc'); rec('non-numeric latitude refused (422)', r.status_code == 422, r.status_code)
r = upload(f1, '../../etc/passwd.png'); ok = r.status_code == 202
if ok:
    s = wait(r.json()['sample_id']); det = c.get(f"/api/samples/{r.json()['sample_id']}").json()
    urls = json.dumps([det['images']['original_url'], det['images']['analyzed_url']] + [x['crop_url'] for x in det['detections']]); ok = '..' not in urls
    c.delete(f"/api/samples/{r.json()['sample_id']}")
rec('path-traversal filename neutralised', ok, r.status_code)
r = c.get('/api/samples/NOPE'); rec('unknown sample 404 with error envelope', r.status_code == 404 and 'error' in r.json(), r.text[:80])
r = c.get('/api/samples?page=0'); rec('invalid page refused (422)', r.status_code == 422, r.status_code)
r = c.get('/api/reports?limit=-5'); rec('negative report limit handled (not 500)', r.status_code != 500, r.status_code)
r = c.get("/api/samples?q=' OR 1=1 --"); rec('SQL-injection style query is harmless', r.status_code == 200 and r.json()['total'] == 0, r.status_code)

# --- duplicate image: same bytes uploaded again at another "time"
r = upload(f1, 'station_a_again.png', location='Station A'); sid_dup = r.json()['sample_id']; wait(sid_dup)
dd = c.get(f'/api/samples/{sid_dup}').json()
un = [u for u in (dd.get('unknown_observations') or [])]
rec_states = [u.get('recurrence_status') for u in un]
rec('re-uploading the SAME image is not reported as recurring unknowns',
    not any(s in ('RECURRING UNKNOWN', 'POSSIBLE RECURRENCE') for s in rec_states),
    f"{sum(s != 'NEW UNKNOWN' for s in rec_states)}/{len(rec_states)} unknowns flagged recurring; duplicate_of={dd.get('duplicate_of')}")

# --- second, different sample; reviews; reference library
f2 = png(make_frame(900, 700, seed=23, n_objects=12))
sid2 = upload(f2, 'station_a_2.png', location='Station A').json()['sample_id']; wait(sid2)
q = c.get('/api/reviews/queue?limit=60').json(); rec('review queue lists items', q['total'] > 0, q['total'])
dets = c.get(f'/api/samples/{sid1}/detections').json()['detections']
did = dets[0]['id']
r = c.post('/api/reviews', json={'detection_id': did, 'action': 'relabel', 'label': 'Diatom', 'reviewer': 'Tester'})
rec('review accepted (201)', r.status_code == 201, r.text[:100])
after = c.get(f'/api/discovery/observation/{did}').json()
rec('AI label preserved after human relabel', after['label'] == dets[0]['label'] and after.get('verified_label') == 'Diatom', f"ai={after['label']} verified={after.get('verified_label')}")
rec('review history stored with previous AI values', len(after['reviews']) == 1 and after['reviews'][0]['previous_label'] == dets[0]['label'], after['reviews'][0] if after['reviews'] else None)
r = c.post('/api/reviews', json={'detection_id': did, 'action': 'confirm', 'label': 'NotAClass', 'reviewer': 'T'}); rec('invalid class label refused (422)', r.status_code == 422, r.status_code)
r = c.post('/api/reviews', json={'detection_id': 999999, 'action': 'reject', 'reviewer': 'T'}); rec('review of missing detection 404', r.status_code == 404, r.status_code)
r = c.post('/api/reviews', json={'detection_id': did, 'action': 'explode', 'reviewer': 'T'}); rec('invalid action refused (422)', r.status_code == 422, r.status_code)
ex = c.get('/api/reviews/export?fmt=json'); rec('verified dataset export (json)', ex.status_code == 200 and json.loads(ex.text)['count'] >= 1, ex.status_code)
ex = c.get('/api/reviews/export?fmt=csv'); rec('verified dataset export (csv)', ex.status_code == 200 and 'detection_id' in ex.text, ex.status_code)

# --- analytics, discovery
for path in ('/api/analytics/overview', '/api/analytics/distribution', '/api/analytics/timeseries?limit=40', '/api/analytics/confidence?bins=10',
             '/api/analytics/alerts', '/api/analytics/recurring-unknowns', '/api/analytics/what-changed', '/api/analytics/compare',
             '/api/discovery/map', '/api/discovery/clusters', '/api/gallery', '/api/unknowns', '/api/locations', '/api/reviews',
             '/api/samples?status=completed&page_size=50', '/api/system/settings', f'/api/analysis/batch/none'):
    r = c.get(path); rec(f'GET {path}', r.status_code in (200,) or (path.endswith('none') and r.status_code == 404) or (path.endswith('compare') and r.status_code in (200, 422)), r.status_code)

# --- settings
r = c.put('/api/system/settings', json={'confidence_threshold': 0.6}); rec('settings update', r.status_code == 200 and r.json()['confidence_threshold'] == 0.6, r.status_code)
r = c.put('/api/system/settings', json={'confidence_threshold': 5}); rec('out-of-range setting refused (422)', r.status_code == 422, r.status_code)
c.put('/api/system/settings', json={'confidence_threshold': 0.5})

# --- report
r = c.post(f'/api/reports/{sid1}'); rec('PDF report generated (201)', r.status_code == 201, r.text[:100])
rid = r.json().get('report_id') if r.status_code == 201 else None
if rid:
    pdf = c.get(f'/api/reports/{rid}/download'); rec('PDF downloads and is a PDF', pdf.status_code == 200 and pdf.content[:5] == b'%PDF-', len(pdf.content))
    open(OUT.replace('.json', '_report.pdf'), 'wb').write(pdf.content)
    rec('report listing', any(x['report_id'] == rid for x in c.get('/api/reports?limit=10').json()['items']), '')
r = c.post('/api/reports/NOPE'); rec('report for missing sample 404', r.status_code == 404, r.status_code)

# --- deletion and audit history
n_rev_before = len(c.get('/api/reviews?limit=500').json()['items'])
r = c.delete(f'/api/samples/{sid1}')
n_rev_after = len(c.get('/api/reviews?limit=500').json()['items'])
rec('deleting a reviewed sample does not erase human verification history', n_rev_after >= n_rev_before, f"delete status {r.status_code}; reviews {n_rev_before} -> {n_rev_after}")
r = c.delete(f'/api/samples/{sid2}'); rec('unreviewed sample can be deleted', r.status_code == 200, r.status_code)
r = c.get(f'/api/samples/{sid2}'); rec('deleted sample is gone (404)', r.status_code == 404, r.status_code)
json.dump(res, open(OUT, 'w'), indent=1)
print(f"\n{sum(x['ok'] for x in res)}/{len(res)} checks passed")

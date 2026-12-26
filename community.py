"""Community graded sales: adds up what collectors reported cards selling for (app: card page > "I saw this sell").

Reads Firestore `sales` with the Firebase service key (GitHub secret FIREBASE_SA) and writes public/community.json:
  { "updated": "...", "cards": { "<pid>": { "PSA 10": [price, reports] } }, "pending": { "<pid>": { "BGS 9.5": reports } } }

A price is published for a card and grade only when at least 3 different people reported a sale within the last
90 days. Each person counts once (their latest report). Reports far from the others (under half or over double
the middle price) are left out, and a report with a listing link counts double. The published price is the
weighted middle (median), which one fake report can't move much.

Usage: python community.py public
"""
import json
import os
import sys
import time
import urllib.request

PROJECT = 'card-binder-59f19'
DAYS = 90
NEED = 3


def fetch_sales():
    sa = os.environ.get('FIREBASE_SA', '').strip()
    if not sa:
        print('Community sales: no FIREBASE_SA secret, skipped')
        return None
    from google.oauth2 import service_account
    import google.auth.transport.requests
    cred = service_account.Credentials.from_service_account_info(json.loads(sa), scopes=['https://www.googleapis.com/auth/datastore'])
    cred.refresh(google.auth.transport.requests.Request())
    base = f'https://firestore.googleapis.com/v1/projects/{PROJECT}/databases/(default)/documents/sales?pageSize=1000'
    out, token = [], ''
    while True:
        req = urllib.request.Request(base + (f'&pageToken={token}' if token else ''), headers={'Authorization': f'Bearer {cred.token}'})
        page = json.load(urllib.request.urlopen(req, timeout=60))
        for d in page.get('documents', []):
            f = d.get('fields', {})
            try:
                num = lambda k: float(f[k].get('integerValue', f[k].get('doubleValue')))
                out.append({
                    'uid': f['uid']['stringValue'], 'pid': int(f['pid']['integerValue']),
                    'grader': f['grader']['stringValue'], 'grade': f['grade']['stringValue'],
                    'price': num('price'), 'sold': num('sold'), 'link': 'link' in f,
                })
            except Exception:
                continue
        token = page.get('nextPageToken')
        if not token or len(out) > 1_000_000:
            break
    return out


def weighted_median(pairs):
    pairs = sorted(pairs)
    total = sum(w for _, w in pairs)
    run = 0
    for v, w in pairs:
        run += w
        if run >= total / 2:
            return v
    return pairs[-1][0]


def aggregate(sales, now_ms):
    cutoff = now_ms - DAYS * 86400000
    latest = {}  # (pid, label, uid) -> report
    for s in sales:
        if s['sold'] < cutoff or s['price'] <= 0:
            continue
        label = 'Raw' if s['grader'] == 'Raw' else f"{s['grader']} {s['grade']}"
        key = (s['pid'], label, s['uid'])
        if key not in latest or s['sold'] > latest[key]['sold']:
            latest[key] = s
    groups = {}
    for (pid, label, _), s in latest.items():
        groups.setdefault((pid, label), []).append(s)
    cards, pending = {}, {}
    for (pid, label), rs in groups.items():
        mid = weighted_median([(r['price'], 1) for r in rs])
        kept = [r for r in rs if mid * 0.5 <= r['price'] <= mid * 2]
        if len(kept) >= NEED:
            price = weighted_median([(r['price'], 2 if r['link'] else 1) for r in kept])
            cards.setdefault(str(pid), {})[label] = [round(price, 2), len(kept)]
        else:
            pending.setdefault(str(pid), {})[label] = len(kept)
    return cards, pending


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else 'public'
    sales = fetch_sales()
    path = os.path.join(out_dir, 'community.json')
    if sales is None:
        if not os.path.exists(path):
            json.dump({'updated': None, 'cards': {}, 'pending': {}}, open(path, 'w'))
        return
    cards, pending = aggregate(sales, time.time() * 1000)
    json.dump({'updated': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'cards': cards, 'pending': pending},
              open(path, 'w'), separators=(',', ':'))
    print(f'Community sales: {len(sales)} reports, {sum(len(v) for v in cards.values())} prices published, '
          f'{sum(len(v) for v in pending.values())} waiting for more reports')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        now = 100 * 86400000
        day = 86400000
        S = [dict(uid=u, pid=1, grader='PSA', grade='10', price=p, sold=now - day, link=l) for u, p, l in
             [('a', 200, False), ('b', 210, True), ('c', 205, False), ('d', 5000, False), ('a', 190, False)]]
        S += [dict(uid='x', pid=2, grader='BGS', grade='9.5', price=50, sold=now - day, link=False)]
        S += [dict(uid=u, pid=3, grader='Raw', grade='', price=10, sold=now - 200 * day, link=False) for u in 'pqr']
        c, p = aggregate(S, now)
        print(c, p)
        assert c == {'1': {'PSA 10': [205.0, 3]}}, c
        assert p == {'2': {'BGS 9.5': 1}}, p
        print('ok')
    else:
        main()

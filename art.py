# Card art fingerprints for Card Binder's camera scanner.
#
# For every card in a game, this downloads the card's picture and turns it into a "fingerprint" with an
# image model. The phone runs the very same model file (model.tflite) on the camera picture and finds the
# closest fingerprints, all offline.
#
# The model is DINOv3 (small) by Meta, further trained on card pictures against rough phone-photo imitations and
# blended half and half with the original (Dec 2026). On real scans it finds the right card far more often than the
# DINOv2 one before it. Built with DINOv3; its license is published next to the model (DINOv3-LICENSE.md).
# The model and the first full set of fingerprints live in this repo's release "scanner-model-5" (made once by
# build5.py). Fingerprints made with different models can't be compared, so they're kept in their own folder, art5.
# The old folder, art, is copied along unchanged for phones still on an app from before January 2027.
#
# A fingerprint has two parts: 128 numbers for a quick first pass over every card, then 768 numbers to
# rank the closest few hundred exactly. Each daily run only adds new cards (up to a cap). Previous files are
# read back from the live site.
#
# Usage: python art.py <public dir> [--games a,b] [--cap N] [--selftest N]

import argparse, io, json, os, re, struct, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

PROJ, FULL = 128, 768  # quick-pass part, exact part
DIM = PROJ + FULL       # fingerprint length (int8 each)
COARSE = 64             # numbers the phone's quick pass uses (the most telling ones come first)
SIZE = 256              # model input size (square, RGB, values -1..1)
VERSION = 5           # which model made the fingerprints (a new model needs a new folder and release)
FOLDER, OLD = 'art5', 'art'
SEED = 'https://github.com/Taz-Gaming/card-prices/releases/download/scanner-model-5/'
IMG = 'https://tcgplayer-cdn.tcgplayer.com/product/{}_200w.jpg'
UA = 'CardBinderArt/1.0 (personal collection app)'


# ---------- pictures ----------

# Clean pictures some games use instead of TCGplayer's (One Piece: Bandai's official card list, without
# the SAMPLE stamp). Filled in by main() from each game's file: product id -> picture address.
CLEAN = {}


def fetch(pid):
    data = None
    for attempt in range(3):  # busy servers sometimes refuse; only a real "not found" counts as no picture
        try:
            req = urllib.request.Request(CLEAN.get(pid) or IMG.format(pid), headers={'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410): return pid, None
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    if data is None:
        return pid, None
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        if img.width < 60 or img.height < 60:
            return pid, None
        img = img.convert('RGB')
        img.thumbnail((320, 448))  # big official pictures (One Piece) would fill the runner's memory
        return pid, img
    except Exception:
        return pid, None


def fetch_many(pids):
    with ThreadPoolExecutor(16) as ex:
        return [(p, im) for p, im in ex.map(fetch, pids) if im is not None]


def prepare(img):
    # The phone does exactly this: whole card, squeezed to 256 x 256, RGB, values scaled to -1..1.
    img = img.convert('RGB').resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 127.5 - 1.0


def jitter(img, rng):
    # A rough imitation of a phone photo: slight tilt, imperfect crop, lighting, glare, blur and compression.
    w, h = img.size
    img = img.convert('RGB').rotate(rng.uniform(-6, 6), resample=Image.BILINEAR, expand=False, fillcolor=tuple(int(x) for x in rng.integers(0, 90, 3)))
    img = img.crop((int(w * rng.uniform(0, 0.06)), int(h * rng.uniform(0, 0.06)), w - int(w * rng.uniform(0, 0.06)), h - int(h * rng.uniform(0, 0.06))))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.65, 1.35))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.7, 1.3))
    if rng.random() < 0.4:  # a patch of glare
        a = np.asarray(img).astype(np.float32)
        cy, cx = rng.uniform(0, a.shape[0]), rng.uniform(0, a.shape[1])
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
        g = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (a.shape[1] * rng.uniform(0.08, 0.2)) ** 2)))
        a = a + g[..., None] * rng.uniform(60, 160)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
    b = io.BytesIO(); img.save(b, 'JPEG', quality=int(rng.uniform(35, 75))); b.seek(0)
    return Image.open(b)


def card_base(name):
    # "Ampharos - 029/086 (Cosmos Holo)" -> "ampharos": drops the printing label and a repeated card number.
    n = re.sub(r'\([^)]*\)', '', str(name).lower())
    n = re.sub(r'\s-\s*[a-z0-9]*\d+/\d+', '', n)
    return re.sub(r'[^a-z0-9]', '', n)


# ---------- model ----------

# model.onnx: pictures (n x 3 x 256 x 256, 0..1) -> 768 numbers scaled to length 1. The phone's model.tflite is the
# same network with the quick part (768 -> 128 numbers, proj.npy) built in.

def embedder(onnx_path, W):
    import onnxruntime as ort
    net = ort.InferenceSession(onnx_path)
    def run(arrays, bs=32):
        out = []
        for i in range(0, len(arrays), bs):
            f = net.run(None, {'x': (np.stack(arrays[i:i + bs]).transpose(0, 3, 1, 2) + 1) / 2})[0]
            p = f @ W
            out.append(np.concatenate([p / np.linalg.norm(p, axis=1, keepdims=True), f / np.linalg.norm(f, axis=1, keepdims=True)], 1))
        return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)
    return run


# ---------- index files ----------
# uint32 count, uint16 dim, count x int32 product ids, count x dim int8 values (fingerprint x 256).

def to_codes(v):
    return np.clip(np.round(v * 256), -127, 127).astype(np.int8)


def read_index(buf):
    n, dim = struct.unpack_from('<IH', buf, 0)
    pids = np.frombuffer(buf, dtype='<i4', count=n, offset=6)
    codes = np.frombuffer(buf, dtype=np.int8, count=n * dim, offset=6 + 4 * n).reshape(n, dim)
    return pids.copy(), codes.copy()


# ---------- shared phone scans ----------
# People who leave Settings › Help improve scanning on share the fingerprint of each scan that found a card
# (numbers only, never the photo). They're read here with the Firebase service key (GitHub secret FIREBASE_SA)
# and blended into each card's fingerprint: real phone photos (glare, tilt, lighting) make matches better for
# everyone, and cards with no picture at all (brand-new sets) become scannable once 2 people have scanned them.
FIREBASE_PROJECT = 'card-binder-59f19'

def load_scans():
    sa = os.environ.get('FIREBASE_SA', '').strip()
    if not sa:
        print('Shared scans: no FIREBASE_SA secret yet, skipped')
        return {}
    try:
        import base64
        from google.oauth2 import service_account
        import google.auth.transport.requests
        cred = service_account.Credentials.from_service_account_info(json.loads(sa), scopes=['https://www.googleapis.com/auth/datastore'])
        cred.refresh(google.auth.transport.requests.Request())
        base = f'https://firestore.googleapis.com/v1/projects/{FIREBASE_PROJECT}/databases/(default)/documents/scans?pageSize=1000'
        out, token, n = {}, '', 0
        while True:
            req = urllib.request.Request(base + (f'&pageToken={token}' if token else ''), headers={'Authorization': f'Bearer {cred.token}'})
            page = json.load(urllib.request.urlopen(req, timeout=60))
            for d in page.get('documents', []):
                f = d.get('fields', {})
                try:
                    if int(f['v']['integerValue']) != VERSION: continue
                    pid = int(f['pid']['integerValue'])
                    fp = np.frombuffer(base64.b64decode(f['fp']['stringValue']), dtype=np.int8)
                    if fp.size != DIM: continue
                    out.setdefault(pid, []).append(fp.astype(np.float32) / 256.0)
                    n += 1
                except Exception:
                    continue
            token = page.get('nextPageToken')
            if not token or n > 500000: break
        print(f'Shared scans: {n} scans of {len(out)} cards')
        return out
    except Exception as e:
        print('Shared scans skipped:', e)
        return {}

def unit_parts(v):
    v = v.copy()
    for a, b in ((0, PROJ), (PROJ, DIM)):
        v[a:b] /= max(np.linalg.norm(v[a:b]), 1e-6)
    return v

def blend_scans(pids, codes, scans):
    # Each card: its picture's fingerprint plus the average of people's scans of it (up to equal weight after 3).
    # A scan that looks nothing like the card's picture (someone picked the wrong card) is left out.
    if not scans: return pids, codes, 0, 0
    codes = codes.copy()
    where = {int(p): i for i, p in enumerate(pids.tolist())}
    blended, added, new_p, new_c = 0, 0, [], []
    for pid, fps in scans.items():
        fps = np.stack(fps)
        i = where.get(pid)
        if i is not None:
            base = unit_parts(codes[i].astype(np.float32) / 256.0)
            ok = fps[(fps[:, PROJ:] @ base[PROJ:]) >= 0.6]
            if not len(ok): continue
            mean = unit_parts(ok.mean(axis=0))
            codes[i] = to_codes(unit_parts(base + mean * min(len(ok), 3) / 3.0))
            blended += 1
        elif len(fps) >= 2:
            # No picture to start from: needs two people's scans that agree with each other.
            mean = unit_parts(fps.mean(axis=0))
            ok = fps[(fps[:, PROJ:] @ mean[PROJ:]) >= 0.7]
            if len(ok) < 2: continue
            new_p.append(pid); new_c.append(to_codes(unit_parts(ok.mean(axis=0))))
            added += 1
    if new_p:
        pids = np.concatenate([pids, np.array(new_p, np.int32)])
        codes = np.concatenate([codes, np.stack(new_c)])
    return pids, codes, blended, added


def write_index(path, pids, codes):
    with open(path, 'wb') as f:
        f.write(struct.pack('<IH', len(pids), DIM))
        f.write(np.asarray(pids, dtype='<i4').tobytes())
        f.write(np.asarray(codes, dtype=np.int8).tobytes())


def split_pics(d, g, pic_pids, pic_codes, pids, codes):
    # {g}.bin is what phones use. Only for cards that people's scans changed, the picture-only fingerprint is kept too
    # ({g}.pics.bin), plus the list of those cards ({g}.scanned): a second full copy would push the site to GitHub's 1 GB limit.
    pic = {int(p): i for i, p in enumerate(pic_pids.tolist())}
    ch = [i for i, p in enumerate(pids.tolist()) if p not in pic or not np.array_equal(codes[i], pic_codes[pic[p]])]
    keep = [pic[int(pids[i])] for i in ch if int(pids[i]) in pic]
    np.asarray(pids[ch], '<i4').tofile(os.path.join(d, f'{g}.scanned'))
    write_index(os.path.join(d, f'{g}.pics.bin'), pic_pids[keep], pic_codes[keep])
    return len(ch)


def join_pics(get, g, scanned):
    # The other way round. scanned None: an older full {g}.pics.bin.
    none = (np.zeros(0, np.int32), np.zeros((0, DIM), np.int8))
    pics = get(f'{g}.pics.bin')
    if scanned is None: return read_index(pics) if pics else none
    b, lst = get(f'{g}.bin'), get(f'{g}.scanned') if scanned else b''
    if not b or not pics or (scanned and not lst): return none
    pids, codes = read_index(b)
    keep = ~np.isin(pids, np.frombuffer(lst, '<i4'))
    pp, pc = read_index(pics)
    return np.concatenate([pids[keep], pp]), np.concatenate([codes[keep], pc])


def get_previous(url):
    if not url:
        return None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': UA}), timeout=120) as r:
            return r.read()
    except Exception:
        return None


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--games', default='')
    ap.add_argument('--cap', type=int, default=30000, help='new cards per run (all games together)')
    ap.add_argument('--selftest', type=int, default=0, help='check accuracy on N photo-like copies per game')
    args = ap.parse_args()

    pages = os.environ.get('PAGES_URL', '').rstrip('/') + '/' if os.environ.get('PAGES_URL') else ''
    art_dir = os.path.join(args.out, FOLDER)
    os.makedirs(art_dir, exist_ok=True)
    keep_old(args.out, pages)
    meta = json.load(open(os.path.join(args.out, 'meta.json')))
    games = [g for g in (args.games.split(',') if args.games else meta['games'].keys()) if g in meta['games'] and meta['games'][g].get('cards', 1) > 0]
    games.sort(key=lambda g: meta['games'][g].get('cards', 0))  # small games first, so they finish on day one
    files = {g: json.load(open(os.path.join(args.out, f'{g}.json'))) for g in games}
    cards = {g: files[g].get('cards', []) for g in games}
    for g in games:
        img = files[g].get('img')
        if img:
            for pid, iid in img['map'].items():
                CLEAN[int(pid)] = iid if iid.startswith('http') else img['url'].replace('{id}', iid)
    want = {g: [c[0] for c in cards[g]] for g in games}

    # Yesterday's files from the live site; the very first time, the ones made by build5.py (in the release).
    prev_meta, prev = None, ''
    for base in ([pages + FOLDER + '/'] if pages else []) + [SEED]:
        raw = get_previous(base + 'meta.json')
        try: m = json.loads(raw) if raw else None
        except Exception: m = None
        if m and m.get('version') == VERSION:
            prev_meta, prev = m, base
            break
    if not prev_meta:
        raise RuntimeError("Couldn't read yesterday's fingerprints")
    for name in ('model.tflite', 'proj.npy', 'DINOv3-LICENSE.md'):
        b = get_previous(prev + name) or get_previous(SEED + name)
        if not b: raise RuntimeError(f"Couldn't download {name}")
        open(os.path.join(art_dir, name), 'wb').write(b)
    onnx = get_previous(SEED + 'model.onnx')
    if not onnx: raise RuntimeError("Couldn't download the model")
    open('model5.onnx', 'wb').write(onnx)
    del onnx

    rng = np.random.default_rng(7)
    test = {g: list(rng.choice(want[g], size=min(args.selftest, len(want[g])), replace=False)) if args.selftest else [] for g in games}

    model = embedder('model5.onnx', np.load(os.path.join(art_dir, 'proj.npy')))
    budget = args.cap
    out_meta = {'version': VERSION, 'dim': DIM, 'size': SIZE, 'scale': '-1..1', 'model': 'model.tflite',
                # The phone's quick pass uses the first COARSE numbers; the score is the exact part (from PROJ on).
                'parts': {'coarse': COARSE, 'fine': PROJ},
                # Score rules for this model (from real scans): sure when the best card scores this and leads by gap.
                'tune': {'sure': 0.68, 'gap': 0.06, 'same': 0.04, 'seen': 0.50},
                'games': {}}
    scans = load_scans()
    for g in games:
        pids, codes = np.zeros(0, np.int32), np.zeros((0, DIM), np.int8)
        # Picture-only fingerprints, before shared scans were blended in (see split_pics).
        pids, codes = join_pics(lambda name: get_previous(prev + name), g, prev_meta.get('games', {}).get(g, {}).get('scanned'))
        if len(pids):
            pass
        elif prev_meta.get('games', {}).get(g, {}).get('count'):
            raise RuntimeError(f"Couldn't download yesterday's {g} fingerprints")
        live = set(want[g])
        # Cards that now have a clean picture but were fingerprinted from the stamped one get redone.
        done_clean = set()
        if any(p in CLEAN for p in want[g]):
            b = get_previous(prev + f'{g}.clean')
            if b: done_clean = set(np.frombuffer(b, dtype='<i4').tolist())
        # Cards with no TCGplayer picture (often special printings like Cosmos holos or jumbo cards): show and
        # fingerprint the picture of the same card number in the same set, or the same card elsewhere.
        nopic = set()
        # Kept even when the model changes: it's about pictures, not fingerprints (losing it blanked pictures, Dec 24).
        b = get_previous(prev + f'{g}.nopic')
        if b: nopic = set(np.frombuffer(b, dtype='<i4').tolist())
        by_num, by_name = {}, {}
        def num_of(c):
            n = str(c[3] or '').strip().lower()
            if not n:
                m = re.search(r'\b([a-z]*\d+/[a-z]*\d+)\b', str(c[1]).lower())
                n = m.group(1) if m else ''
            return n
        for c in cards[g]:
            num = num_of(c)
            if not num: continue
            by_num.setdefault((c[2], num), []).append(c[0])
            by_name.setdefault((num, card_base(c[1])), []).append(c[0])
        info = {c[0]: c for c in cards[g]}
        def sibling(pid):
            c = info.get(pid)
            if not c: return None
            num = num_of(c)
            base = card_base(c[1])
            for cand in by_num.get((c[2], num), []) + by_name.get((num, base), []):
                if cand != pid and cand not in nopic: return cand
            return None
        subs = {}
        def use_sibling(pid):
            sib = sibling(pid)
            if sib is None: return False
            subs[pid] = CLEAN.get(sib) or IMG.format(sib)
            CLEAN[pid] = subs[pid]
            return True
        # Cards using a borrowed picture: each day, check a batch to see if TCGplayer now has their own picture.
        # When it does, the card shows its real picture and is fingerprinted again from it.
        recovered = set()
        recheck = sorted(p for p in nopic if p in live and p not in CLEAN)
        if recheck:
            n = min(len(recheck), 1500)
            start = (int(time.time() // 86400) * n) % len(recheck)
            batch = (recheck + recheck)[start:start + n]
            recovered = set(p for p, _ in fetch_many(batch))
            if recovered:
                nopic -= recovered
                print(f'  {g}: {len(recovered)} cards now have their own picture (checked {len(batch)} of {len(recheck)})')
        stuck = set(p for p in nopic if p in live and not use_sibling(p))
        keep = np.array([p in live and p not in recovered and (p not in CLEAN or p in done_clean) for p in pids], dtype=bool)
        pids, codes = pids[keep], codes[keep]
        have = set(pids.tolist())
        # Cards that had no picture last time are tried again too (a picture may have been added since).
        todo = [p for p in want[g] if p not in have and p not in stuck][:max(0, budget)]
        todo += [p for p in want[g] if p in stuck and p not in have][:2000]
        t0 = time.time()
        new_p, new_c = [], []
        for i in range(0, len(todo), 512):
            chunk = todo[i:i + 512]
            got = fetch_many(chunk)
            ok = set(p for p, _ in got)
            missing = [p for p in chunk if p not in ok and p not in subs]
            if missing:
                nopic.update(missing)
                retry = [p for p in missing if use_sibling(p)]
                got += fetch_many(retry)
            if got:
                new_p += [p for p, _ in got]
                new_c.append(to_codes(model([prepare(im) for _, im in got])))
        budget -= len(todo)
        if new_p:
            pids = np.concatenate([pids, np.array(new_p, np.int32)])
            codes = np.concatenate([codes] + new_c)
        pic_pids, pic_codes = pids, codes
        pids, codes, nb, na = blend_scans(pids, codes, {p: v for p, v in scans.items() if p in live})
        if nb or na: print(f'  {g}: shared scans improved {nb} cards and made {na} picture-less cards scannable')
        write_index(os.path.join(art_dir, f'{g}.bin'), pids, codes)
        scanned = split_pics(art_dir, g, pic_pids, pic_codes, pids, codes)
        np.array(sorted(p for p in nopic if p in live), dtype='<i4').tofile(os.path.join(art_dir, f'{g}.nopic'))
        if subs:
            img = files[g].setdefault('img', {'url': '', 'map': {}})
            for pid, url in subs.items(): img['map'][str(pid)] = url
            json.dump(files[g], open(os.path.join(args.out, f'{g}.json'), 'w', encoding='utf-8'), separators=(',', ':'), ensure_ascii=False)
            print(f'  {len(subs)} cards without a TCGplayer picture use a matching card\'s picture')
        if any(p in CLEAN for p in want[g]):
            np.array([p for p in pids.tolist() if p in CLEAN], dtype='<i4').tofile(os.path.join(art_dir, f'{g}.clean'))
        out_meta['games'][g] = {'count': int(len(pids)), 'of': len(want[g]), 'scanned': scanned, 'bytes': 6 + len(pids) * (4 + DIM)}
        print(f'{g}: {len(pids)}/{len(want[g])} cards fingerprinted (+{len(new_p)} in {time.time() - t0:.0f}s)')

    json.dump(out_meta, open(os.path.join(art_dir, 'meta.json'), 'w'), indent=1)

    if args.selftest:
        # Cards the model never trained on, as photo-like copies: does the right card come back?
        trng = np.random.default_rng(1)
        for g in games:
            pids, codes = read_index(open(os.path.join(art_dir, f'{g}.bin'), 'rb').read())
            if len(pids) < 50: continue
            name = {c[0]: c[1] for c in cards[g]}
            have = set(pids.tolist())
            got = fetch_many([p for p in test[g] if p in have])
            t0 = time.time()
            q = model([prepare(jitter(im, trng)) for _, im in got])
            ms = (time.time() - t0) / max(1, len(got)) * 1000
            scores = (to_codes(q)[:, PROJ:].astype(np.int32) @ codes[:, PROJ:].astype(np.int32).T) / 65536.0
            order = np.argsort(-scores, axis=1)[:, :3]
            truth = np.array([p for p, _ in got])
            ok = pids[order[:, 0]] == truth
            top3 = np.mean([(pids[o] == t).any() for o, t in zip(order, truth)])
            same = np.mean([name.get(int(pids[o[0]])) == name.get(int(t)) for o, t in zip(order, truth)])
            s1 = scores[np.arange(len(order)), order[:, 0]]; s2 = scores[np.arange(len(order)), order[:, 1]]
            pct = lambda v: ' '.join(f'{x:.2f}' for x in np.percentile(v, [10, 50, 90])) if len(v) else '-'
            print(f'SELFTEST {g}: exact card top-1 {ok.mean():.1%}, top-3 {top3:.1%}; right card name top-1 {same:.1%} '
                  f'(over {len(got)} photo-like copies; {ms:.0f} ms per picture on this server)')
            print(f'  scores right: {pct(s1[ok])} | wrong: {pct(s1[~ok])} | gap right: {pct((s1 - s2)[ok])} | gap wrong: {pct((s1 - s2)[~ok])}')
            for th in (0.75, 0.8, 0.85):
                for gap in (0.02, 0.03, 0.05):
                    sure = (s1 >= th) & (s1 - s2 >= gap)
                    if sure.any():
                        print(f'  sure at score>={th} gap>={gap}: {sure.mean():.0%} of scans, {ok[sure].mean():.1%} of those right')


def keep_old(out, pages):
    # The fingerprints for apps from before January 2027, unchanged (they can't use the new model).
    # Once nobody has those apps, delete this function and its call.
    if not pages: return
    raw = get_previous(f'{pages}{OLD}/meta.json')
    if not raw:
        print('Old fingerprints: not found, skipped')
        return
    os.makedirs(os.path.join(out, OLD), exist_ok=True)
    m = json.loads(raw)
    for name in ['model.tflite'] + [f'{g}.bin' for g in m.get('games', {})]:
        b = get_previous(f'{pages}{OLD}/{name}') or get_previous(f'{pages}{OLD}/{name}')
        if not b:
            print(f'Old fingerprints: {name} missing')
            continue
        open(os.path.join(out, OLD, name), 'wb').write(b)
    open(os.path.join(out, OLD, 'meta.json'), 'wb').write(raw)


def keep_previous(out):
    # Something went wrong: publish yesterday's files unchanged, so phones keep working and tomorrow's
    # run carries on where it left off (instead of starting over).
    pages = os.environ.get('PAGES_URL', '').rstrip('/') + '/'
    if not os.path.exists(os.path.join(out, OLD, 'meta.json')): keep_old(out, pages)
    art_dir = os.path.join(out, FOLDER)
    os.makedirs(art_dir, exist_ok=True)
    base, raw = pages + FOLDER + '/', get_previous(pages + FOLDER + '/meta.json')
    if not raw:
        return
    m = json.loads(raw)
    for name in ['model.tflite', 'proj.npy', 'DINOv3-LICENSE.md'] + [f'{g}.{x}' for g in m.get('games', {}) for x in ('bin', 'pics.bin', 'scanned', 'clean', 'nopic')]:
        b = get_previous(base + name)
        if b: open(os.path.join(art_dir, name), 'wb').write(b)
    open(os.path.join(art_dir, 'meta.json'), 'wb').write(raw)


if __name__ == '__main__':
    import sys, traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        if len(sys.argv) > 1 and os.environ.get('PAGES_URL'):
            keep_previous(sys.argv[1])
            print('Kept yesterday\'s art fingerprints.')
        sys.exit(0)  # never block the daily price update

# Card art fingerprints for Card Binder's camera scanner.
#
# For every card in a game, this downloads the card's picture and turns it into a compact 128-number
# "fingerprint" with a small image model. The phone runs the very same model file (model.tflite) on the
# camera picture and finds the closest fingerprints, all offline.
#
# The model is MobileNetV2 (ImageNet) plus a final layer trained here to ignore what phone photos get
# wrong (tilt, glare, blur, imperfect cropping) while keeping what tells cards apart. It's trained once,
# then kept: fingerprints made with different models can't be compared. Each daily run only adds new
# cards (up to a cap, so the first fill-in is spread over a few days). Previous files are read back from
# the live site.
#
# Usage: python art.py <public dir> [--games a,b] [--cap N] [--selftest N] [--retrain]

import argparse, io, json, os, re, struct, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DIM = 128             # fingerprint length
SIZE = 224            # model input size (square, RGB, values -1..1)
VERSION = 3           # bump if the model, the picture preparation or the format changes (forces a rebuild)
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
    # The phone does exactly this: whole card, squeezed to 224 x 224, RGB, values scaled to -1..1.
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

def base_model():
    # MobileNetV2 picture features, kept with a rough 2x2 layout (plus the overall average) so the model
    # knows where things are on the card, not just what's in it: 1280 + 4 x 1280 = 6400 numbers.
    import tensorflow as tf
    L = tf.keras.layers
    m = tf.keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False, weights='imagenet')
    x = m.output  # 7 x 7 x 1280
    g = L.GlobalAveragePooling2D()(x)
    grid = L.Flatten()(L.AveragePooling2D(pool_size=4, strides=3)(x))
    return tf.keras.Model(m.input, L.Concatenate()([g, grid]))


def run_keras(model, arrays, bs=64):
    out = []
    for i in range(0, len(arrays), bs):
        out.append(model(np.stack(arrays[i:i + bs]), training=False).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.output_shape[-1]), np.float32)


def train_head(feats_clean, feats_views, rng):
    # Start from a whitened projection, then teach it that a photo and the scan of the same card belong
    # together and different cards don't (contrastive learning on the in-batch cards).
    import tensorflow as tf
    mean = feats_clean.mean(0)
    u, s, vt = np.linalg.svd(feats_clean - mean, full_matrices=False)
    W0 = (vt[:DIM].T / np.sqrt(s[:DIM] / np.sqrt(len(feats_clean)) + 1e-3)).astype(np.float32)
    b0 = (-(mean @ W0)).astype(np.float32)
    dense = tf.keras.layers.Dense(DIM)
    dense.build((None, feats_clean.shape[1]))
    dense.set_weights([W0, b0])
    opt = tf.keras.optimizers.Adam(5e-4)
    n = len(feats_clean)
    A = tf.constant(feats_clean); V = [tf.constant(v) for v in feats_views]
    temp = 0.05
    for epoch in range(40):
        order = rng.permutation(n)
        total = 0.0
        for i in range(0, n - 255, 256):
            idx = order[i:i + 256]
            v = V[rng.integers(len(V))]
            with tf.GradientTape() as tape:
                a = tf.math.l2_normalize(dense(tf.gather(A, idx)), 1)
                p = tf.math.l2_normalize(dense(tf.gather(v, idx)), 1)
                logits = tf.matmul(p, a, transpose_b=True) / temp
                labels = tf.range(len(idx))
                loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)) \
                     + tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, tf.transpose(logits), from_logits=True))
            g = tape.gradient(loss, dense.trainable_variables)
            opt.apply_gradients(zip(g, dense.trainable_variables))
            total += float(loss)
        if epoch % 10 == 9:
            print(f'  training round {epoch + 1}: loss {total / max(1, n // 256):.3f}')
    return dense


def final_model(base, dense):
    import tensorflow as tf
    x = dense(base.output)
    x = tf.keras.layers.UnitNormalization()(x)
    return tf.keras.Model(base.input, x)


def to_tflite(model, path):
    import tensorflow as tf
    open(path, 'wb').write(tf.lite.TFLiteConverter.from_keras_model(model).convert())


class Lite:
    # Runs model.tflite, exactly like the phone does.
    def __init__(self, path):
        import tensorflow as tf
        self.it = tf.lite.Interpreter(model_path=path, num_threads=os.cpu_count())
        self.it.allocate_tensors()

    def __call__(self, arrays):
        if not arrays:
            return np.zeros((0, DIM), np.float32)
        out = []
        for i in range(0, len(arrays), 32):
            batch = np.stack(arrays[i:i + 32])
            inp = self.it.get_input_details()[0]
            if tuple(inp['shape']) != batch.shape:
                self.it.resize_tensor_input(inp['index'], batch.shape)
                self.it.allocate_tensors()
                inp = self.it.get_input_details()[0]
            self.it.set_tensor(inp['index'], batch)
            self.it.invoke()
            out.append(self.it.get_tensor(self.it.get_output_details()[0]['index']).reshape(len(batch), -1).copy())
        return np.concatenate(out)


# ---------- index files ----------
# uint32 count, uint16 dim, count x int32 product ids, count x dim int8 values (fingerprint x 256).

def to_codes(v):
    return np.clip(np.round(v * 256), -127, 127).astype(np.int8)


def read_index(buf):
    n, dim = struct.unpack_from('<IH', buf, 0)
    pids = np.frombuffer(buf, dtype='<i4', count=n, offset=6)
    codes = np.frombuffer(buf, dtype=np.int8, count=n * dim, offset=6 + 4 * n).reshape(n, dim)
    return pids.copy(), codes.copy()


def write_index(path, pids, codes):
    with open(path, 'wb') as f:
        f.write(struct.pack('<IH', len(pids), DIM))
        f.write(np.asarray(pids, dtype='<i4').tobytes())
        f.write(np.asarray(codes, dtype=np.int8).tobytes())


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
    ap.add_argument('--train', type=int, default=3000, help='cards per game used to train the model')
    ap.add_argument('--retrain', action='store_true')
    args = ap.parse_args()

    pages = os.environ.get('PAGES_URL', '').rstrip('/') + '/' if os.environ.get('PAGES_URL') else ''
    art_dir = os.path.join(args.out, 'art')
    os.makedirs(art_dir, exist_ok=True)
    meta = json.load(open(os.path.join(args.out, 'meta.json')))
    games = [g for g in (args.games.split(',') if args.games else meta['games'].keys()) if g in meta['games'] and meta['games'][g].get('cards', 1) > 0]
    games.sort(key=lambda g: meta['games'][g].get('cards', 0))  # small games first, so they finish on day one
    files = {g: json.load(open(os.path.join(args.out, f'{g}.json'))) for g in games}
    cards = {g: files[g].get('cards', []) for g in games}
    for g in games:
        img = files[g].get('img')
        if img:
            for pid, iid in img['map'].items():
                CLEAN[int(pid)] = img['url'].replace('{id}', iid)
    want = {g: [c[0] for c in cards[g]] for g in games}

    prev_meta = None
    raw = get_previous(pages + 'art/meta.json' if pages else '')
    if raw:
        try: prev_meta = json.loads(raw)
        except Exception: prev_meta = None
    model_path = os.path.join(art_dir, 'model.tflite')
    fresh = args.retrain or not prev_meta or prev_meta.get('version') != VERSION
    if not fresh:
        b = get_previous(pages + 'art/model.tflite')
        if not b:
            raise RuntimeError("Couldn't download yesterday's model; keeping yesterday's files instead of starting over")
        open(model_path, 'wb').write(b)

    rng = np.random.default_rng(7)
    test = {g: list(rng.choice(want[g], size=min(args.selftest, len(want[g])), replace=False)) if args.selftest else [] for g in games}

    if fresh:
        t0 = time.time()
        held = set(p for g in games for p in test[g])
        train_ids = []
        for g in games:
            ids = [p for p in want[g] if p not in held]
            train_ids += list(rng.choice(ids, size=min(len(ids), args.train), replace=False))
        base = base_model()
        # Pictures are fetched and turned into features 512 at a time, so only the features stay in memory.
        clean, views, n = [], [[], []], 0
        for i in range(0, len(train_ids), 512):
            got = fetch_many(train_ids[i:i + 512])
            n += len(got)
            clean.append(run_keras(base, [prepare(im) for _, im in got]))
            for v in views:
                v.append(run_keras(base, [prepare(jitter(im, rng)) for _, im in got]))
            del got
        clean = np.concatenate(clean).astype(np.float32)
        views = [np.concatenate(v).astype(np.float32) for v in views]
        print(f'Training on {n} cards ({time.time() - t0:.0f}s to prepare)')
        dense = train_head(clean, views, rng)
        to_tflite(final_model(base, dense), model_path)
        print(f'Model ready ({os.path.getsize(model_path) / 1e6:.1f} MB, {time.time() - t0:.0f}s)')

    model = Lite(model_path)
    budget = args.cap
    out_meta = {'version': VERSION, 'dim': DIM, 'size': SIZE, 'scale': '-1..1', 'model': 'model.tflite', 'games': {}}
    for g in games:
        pids, codes = np.zeros(0, np.int32), np.zeros((0, DIM), np.int8)
        if not fresh:
            b = get_previous(pages + f'art/{g}.bin')
            if b:
                pids, codes = read_index(b)
            elif prev_meta.get('games', {}).get(g, {}).get('count'):
                raise RuntimeError(f"Couldn't download yesterday's {g} fingerprints")
        live = set(want[g])
        # Cards that now have a clean picture but were fingerprinted from the stamped one get redone.
        done_clean = set()
        if not fresh and any(p in CLEAN for p in want[g]):
            b = get_previous(pages + f'art/{g}.clean')
            if b: done_clean = set(np.frombuffer(b, dtype='<i4').tolist())
        # Cards with no TCGplayer picture (often special printings like Cosmos holos or jumbo cards): show and
        # fingerprint the picture of the same card number in the same set, or the same card elsewhere.
        nopic = set()
        b = get_previous(pages + f'art/{g}.nopic') if not fresh else None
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
        stuck = set(p for p in nopic if p in live and not use_sibling(p))
        keep = np.array([p in live and (p not in CLEAN or p in done_clean) for p in pids], dtype=bool)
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
        write_index(os.path.join(art_dir, f'{g}.bin'), pids, codes)
        np.array(sorted(p for p in nopic if p in live), dtype='<i4').tofile(os.path.join(art_dir, f'{g}.nopic'))
        if subs:
            img = files[g].setdefault('img', {'url': '', 'map': {}})
            for pid, url in subs.items(): img['map'][str(pid)] = url
            json.dump(files[g], open(os.path.join(args.out, f'{g}.json'), 'w', encoding='utf-8'), separators=(',', ':'), ensure_ascii=False)
            print(f'  {len(subs)} cards without a TCGplayer picture use a matching card\'s picture')
        if any(p in CLEAN for p in want[g]):
            np.array([p for p in pids.tolist() if p in CLEAN], dtype='<i4').tofile(os.path.join(art_dir, f'{g}.clean'))
        out_meta['games'][g] = {'count': int(len(pids)), 'of': len(want[g]), 'bytes': 6 + len(pids) * (4 + DIM)}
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
            scores = (to_codes(q).astype(np.int32) @ codes.astype(np.int32).T) / 65536.0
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
            for th in (0.6, 0.7, 0.8):
                for gap in (0.05, 0.1):
                    sure = (s1 >= th) & (s1 - s2 >= gap)
                    if sure.any():
                        print(f'  sure at score>={th} gap>={gap}: {sure.mean():.0%} of scans, {ok[sure].mean():.1%} of those right')


def keep_previous(out):
    # Something went wrong: publish yesterday's files unchanged, so phones keep working and tomorrow's
    # run carries on where it left off (instead of starting over).
    pages = os.environ.get('PAGES_URL', '').rstrip('/') + '/'
    art_dir = os.path.join(out, 'art')
    os.makedirs(art_dir, exist_ok=True)
    raw = get_previous(pages + 'art/meta.json')
    if not raw:
        return
    m = json.loads(raw)
    for name in ['model.tflite'] + [f'{g}.bin' for g in m.get('games', {})] + [f'{g}.clean' for g in m.get('games', {})] + [f'{g}.nopic' for g in m.get('games', {})]:
        b = get_previous(pages + 'art/' + name)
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

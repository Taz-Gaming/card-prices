# One-off comparison of picture models for the scanner. Doesn't touch the live site.
#   python modeltest.py pics DIR            download the Pokemon card pictures once
#   python modeltest.py run NAME DIR OUT    NAME: v2 | v3 | v3plus | v2ft | v3ft
import io, json, os, sys, time, math
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageFilter
import art
QUICK = os.environ.get('QUICK') == '1'
TRAIN_MIN = float(os.environ.get('TRAIN_MIN', '200'))
PAGES = 'https://taz-gaming.github.io/card-prices/'

def pics(d):
    os.makedirs(d, exist_ok=True)
    raw = art.get_previous(PAGES + 'pokemon.json'); open(f'{d}/pokemon.json', 'wb').write(raw)
    j = json.loads(raw); cards = j['cards']
    if QUICK: cards = cards[:600]
    def one(c):
        p, im = art.fetch(c[0])
        if im is None: return 0
        im.save(f'{d}/{p}.jpg', quality=92); return 1
    with ThreadPoolExecutor(16) as ex: n = sum(ex.map(one, cards))
    print('pictures', n, 'of', len(cards), 'keys', list(j.keys()), 'sample', cards[0])

def hard(img, rng):
    # Tougher phone-photo imitation than art.jitter: table background, perspective, off-centre, fingers,
    # glare bars, foil tint, dim light with noise, motion blur.
    import cv2
    a = np.asarray(img.convert('RGB').resize((250, 350)), np.uint8)
    S = 320
    bg = np.zeros((S * 7 // 5, S, 3), np.uint8); H, W = bg.shape[:2]
    if rng.random() < .5: bg[:] = rng.integers(0, 255, 3)
    else:
        t = rng.integers(0, 255, (int(rng.integers(2, 9)), int(rng.integers(2, 9)), 3)).astype(np.uint8)
        bg = cv2.resize(t, (W, H), interpolation=cv2.INTER_CUBIC if rng.random() < .5 else cv2.INTER_NEAREST)
    s = rng.uniform(.80, 1.10); cw, ch = W * s, H * s
    cx, cy = W / 2 + rng.uniform(-.06, .06) * W, H / 2 + rng.uniform(-.06, .06) * H
    th = math.radians(rng.normal(0, 4)); p = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        x, y = sx * cw / 2 * (1 + rng.uniform(-.05, .05)), sy * ch / 2 * (1 + rng.uniform(-.05, .05))
        p.append((cx + x * math.cos(th) - y * math.sin(th), cy + x * math.sin(th) + y * math.cos(th)))
    M = cv2.getPerspectiveTransform(np.float32([(0, 0), (250, 0), (250, 350), (0, 350)]), np.float32(p))
    o = cv2.warpPerspective(a, M, (W, H), dst=bg.copy(), borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_LINEAR)
    if rng.random() < .3:  # a finger or thumb over an edge
        c = tuple(int(v) for v in np.array([205, 150, 125]) * rng.uniform(.4, 1.15))
        e = rng.integers(0, 4); q = rng.uniform(0, 1)
        pt = [(0, q * H), (W, q * H), (q * W, 0), (q * W, H)][e]
        cv2.ellipse(o, (int(pt[0]), int(pt[1])), (int(rng.uniform(.08, .28) * W), int(rng.uniform(.06, .14) * W)), float(rng.uniform(0, 180)), 0, 360, c, -1, cv2.LINE_AA)
    f = o.astype(np.float32)
    if rng.random() < .5:  # glare: blob or streak, sometimes coloured like foil
        yy, xx = np.mgrid[:H, :W].astype(np.float32); an = rng.uniform(0, math.pi)
        u = (xx - rng.uniform(0, W)) * math.cos(an) + (yy - rng.uniform(0, H)) * math.sin(an)
        v = -(xx - W / 2) * math.sin(an) + (yy - H / 2) * math.cos(an)
        g = np.exp(-(u / (W * rng.uniform(.04, .2))) ** 2 - (v / (W * rng.uniform(.15, 1.5))) ** 2)
        f += g[..., None] * rng.uniform(50, 190) * (rng.uniform(.5, 1, 3) if rng.random() < .4 else 1)
    f = (f - 128) * rng.uniform(.6, 1.2) + 128
    f = f * rng.uniform(.85, 1.15, 3) * (rng.uniform(.2, .6) if rng.random() < .25 else rng.uniform(.65, 1.3))
    f += rng.normal(0, rng.uniform(0, 9), f.shape)
    o = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < .3:
        k = int(rng.integers(3, 10)); K = np.zeros((k, k), np.float32); K[k // 2] = 1 / k
        o = cv2.filter2D(o, -1, cv2.warpAffine(K, cv2.getRotationMatrix2D((k / 2, k / 2), float(rng.uniform(0, 180)), 1), (k, k)))
    im = Image.fromarray(o).filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.6)))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=int(rng.uniform(35, 85))); b.seek(0)
    return Image.open(b).convert('RGB')

def run(name, d, out):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_num_threads(os.cpu_count() or 4); torch.manual_seed(0)
    os.makedirs(out, exist_ok=True)
    base, ft = name[:-2] if name.endswith('ft') else name, name.endswith('ft')
    if base == 'v2':
        net = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14'); size = 224
    else:
        import timm
        net = timm.create_model({'v3': 'vit_small_patch16_dinov3.lvd1689m', 'v3plus': 'vit_small_plus_patch16_dinov3.lvd1689m'}[base], pretrained=True, num_classes=0)
        size = 256  # 16-pixel patches: 256 gives the same amount of work as DINOv2's 224
    class Net(nn.Module):  # picture 0..1 NCHW -> 768 numbers, length 1 (main token + average of the patches)
        def __init__(s):
            super().__init__(); s.b = net
            s.register_buffer('m', torch.tensor(art.MEAN).view(1, 3, 1, 1)); s.register_buffer('sd', torch.tensor(art.STD).view(1, 3, 1, 1))
        def forward(s, x):
            x = (x - s.m) / s.sd
            if base == 'v2':
                o = s.b.forward_features(x); c, p = o['x_norm_clstoken'], o['x_norm_patchtokens'].mean(1)
            else:
                o = s.b.forward_features(x); c, p = o[:, 0], o[:, s.b.num_prefix_tokens:].mean(1)
            return F.normalize(torch.cat([c, p], 1), dim=1)
    model = Net().eval()
    prep = lambda im: np.asarray(im.convert('RGB').resize((size, size), Image.BILINEAR), np.uint8).transpose(2, 0, 1)
    cards = json.load(open(f'{d}/pokemon.json'))['cards']; info = {c[0]: c for c in cards}
    pids = np.array([c[0] for c in cards if os.path.exists(f'{d}/{c[0]}.jpg')]); load = lambda p: Image.open(f'{d}/{p}.jpg').convert('RGB')
    ex = ThreadPoolExecutor(4)
    def embed(ims, bs=64):
        r = []
        with torch.inference_mode():
            for i in range(0, len(ims), bs):
                r.append(model(torch.from_numpy(np.stack(list(ex.map(lambda q: prep(load(q)) if not isinstance(q, Image.Image) else prep(q), ims[i:i + bs])))).float() / 255).numpy())
        return np.concatenate(r)
    # Never trained on: the 4 newest sets (as if just released) and 1 card in 10 of the rest.
    rng = np.random.default_rng(3); sets = sorted({c[2] for c in cards}); ng = set(sets[-4:])
    rest = [p for p in pids if info[p][2] not in ng]; held = set(rng.choice(rest, len(rest) // 10, replace=False).tolist())
    heldnew = [p for p in pids if info[p][2] in ng]
    tr = np.array([p for p in rest if p not in held])
    q_old = rng.choice(sorted(held), min(500, len(held)), replace=False); q_new = rng.choice(heldnew, min(250, len(heldnew)), replace=False)
    r1 = np.random.default_rng(11); tests = {
        'light': [(p, art.jitter(load(p), r1).convert('RGB')) for p in q_old], 'hard': [(p, hard(load(p), r1)) for p in q_old],
        'newset': [(p, hard(load(p), r1)) for p in q_new]}
    norm = lambda p: art.card_base(info[p][1])
    def evaluate(tag, I):
        res = {}
        for k, t in tests.items():
            S = embed([im for _, im in t]) @ I.T; o = np.argsort(-S, 1)[:, :50]; truth = [p for p, _ in t]
            top = pids[o[:, 0]]; ok = top == truth; nm = np.array([norm(a) == norm(b) for a, b in zip(top, truth)])
            # lead over the best DIFFERENT card (same-name printings don't count as rivals)
            gap = np.array([S[i, o[i, 0]] - next((S[i, j] for j in o[i] if norm(pids[j]) != norm(pids[o[i, 0]])), S[i, o[i, -1]]) for i in range(len(t))])
            order = np.argsort(-gap); acc = np.cumsum(nm[order]) / np.arange(1, len(order) + 1); g = np.where(acc >= .99)[0]
            res[k] = dict(n=len(t), exact=float(ok.mean()), name=float(nm.mean()), top5=float(np.mean([p in pids[x[:5]] for p, x in zip(truth, o)])), sure99=float((g[-1] + 1) / len(t)) if len(g) else 0.)
        print('RESULT', tag, json.dumps(res), flush=True); return res
    def save(tag, I):
        np.savez(f'{out}/{tag}.npz', pids=pids, codes=np.clip(np.round(I * 512), -127, 127).astype(np.int8))
        torch.onnx.export(model, torch.zeros(1, 3, size, size), f'{out}/{tag}.onnx', input_names=['x'], output_names=['f'], dynamic_axes={'x': {0: 'n'}, 'f': {0: 'n'}}, opset_version=17, dynamo=False)
    results = {'size': size}
    t0 = time.time(); I0 = embed(list(pids)); print('index', len(pids), f'{time.time() - t0:.0f}s', flush=True)
    results[base] = evaluate(base, I0)
    if not ft: save(name, I0)
    else:
        start = {k: v.clone() for k, v in model.state_dict().items()}
        for p in model.parameters(): p.requires_grad = False
        for m in list(net.blocks[-4:]) + [net.norm]:
            for p in m.parameters(): p.requires_grad = True
        par = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(par, lr=0, weight_decay=.02); peak = 4e-5
        ix = {p: i for i, p in enumerate(pids)}; T = I0[[ix[p] for p in tr]]
        G, K = (4, 4) if QUICK else (10, 5); mins = 3 if QUICK else TRAIN_MIN
        t0 = time.time(); step = 0; hist = []; r = np.random.default_rng(5)
        while (el := (time.time() - t0) / 60) < mins:
            lr = peak * min(1, (step + 1) / 40) * (.5 + .5 * math.cos(math.pi * el / mins))
            for g in opt.param_groups: g['lr'] = lr
            ids = []  # each batch: groups of look-alike cards, so it learns to tell those apart
            for a in r.integers(0, len(tr), G):
                s = T @ T[a]; near = np.argsort(-s)[:40]; near = [x for x in near if x != a]
                ids += [a] + list(r.choice(near, K - 1, replace=False))
            ids = list(dict.fromkeys(ids)); P = [tr[i] for i in ids]; seeds = r.integers(0, 2 ** 31, len(P))
            clean = list(ex.map(lambda p: prep(load(p)), P)); ph = list(ex.map(lambda z: prep(hard(load(z[0]), np.random.default_rng(z[1]))), zip(P, seeds)))
            e = model(torch.from_numpy(np.stack(clean + ph)).float() / 255); c, q = e[:len(P)], e[len(P):]
            sim = torch.from_numpy(T[ids] @ T[ids].T); names = [norm(p) for p in P]
            # the same artwork on another printing isn't "wrong": leave those pairs out
            skip = torch.tensor([[i != j and (names[i] == names[j] and sim[i, j] > .85 or sim[i, j] > .96) for j in range(len(P))] for i in range(len(P))])
            L = (q @ c.T / .05).masked_fill(skip, -1e4); y = torch.arange(len(P))
            loss = (F.cross_entropy(L, y) + F.cross_entropy(L.T, y)) / 2
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(par, 1.); opt.step(); step += 1; hist.append(loss.item())
            if step % (5 if QUICK else 50) == 0: print(f'step {step} {el:.0f}min loss {np.mean(hist[-50:]):.3f}', flush=True)
        end = {k: v.clone() for k, v in model.state_dict().items()}
        for tag, w in ((name, 1.), (name + 'mix', .5)):  # fully trained, and halfway between original and trained
            model.load_state_dict({k: start[k] + (end[k] - start[k]) * w if v.is_floating_point() else v for k, v in end.items()})
            I = embed(list(pids)); results[tag] = evaluate(tag, I); save(tag, I)
        results['steps'] = step
    json.dump(results, open(f'{out}/{name}.json', 'w'))
    import shutil; shutil.copy(f'{d}/pokemon.json', out)
    for f in os.listdir(out):
        if f.endswith('.onnx'): os.system(f'cd {out} && split -b 45m {f} {f}. && rm {f}')

if __name__ == '__main__': pics(sys.argv[2]) if sys.argv[1] == 'pics' else run(*sys.argv[2:])

# One-off: current model vs the trained+blended DINOv3 on the other games. Doesn't touch the live site.
import json, os, sys, numpy as np, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import art; from modeltest import hard, PAGES
g = sys.argv[1]; cards = json.loads(art.get_previous(PAGES + g + '.json'))['cards']; r = np.random.default_rng(1)
total = len(cards)
if total > 12000: cards = [cards[i] for i in sorted(r.choice(total, 12000, replace=False))]
info = {c[0]: c for c in cards}
with ThreadPoolExecutor(16) as ex: ims = {p: im.convert('RGB').resize((200, 280)) for p, im in ex.map(lambda c: art.fetch(c[0]), cards) if im is not None}
pids = np.array(sorted(ims)); q = r.choice(pids, min(400, len(pids)), replace=False)
T = {'light': [(p, art.jitter(ims[p], r).convert('RGB')) for p in q], 'hard': [(p, hard(ims[p], r)) for p in q]}
nm = lambda p: art.card_base(info[p][1])
print('RESULT', g, 'cards', total, 'compared against', len(pids), flush=True)
for tag in ('v2', 'v3ftmix'):
    s = ort.InferenceSession(f'm/{tag}.onnx'); z = s.get_inputs()[0].shape[-1]
    def emb(L):
        out = []
        for i in range(0, len(L), 32): out.append(s.run(None, {'x': np.stack([np.asarray(m.resize((z, z), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 255 for m in L[i:i + 32]])})[0])
        return np.concatenate(out)
    I = emb([ims[p] for p in pids])
    for k, t in T.items():
        S = emb([m for _, m in t]) @ I.T; top = pids[S.argmax(1)]
        print('RESULT', g, tag, k, f'name {np.mean([nm(a) == nm(p) for a, (p, _) in zip(top, t)]):.3f} exact {np.mean([a == p for a, (p, _) in zip(top, t)]):.3f}', flush=True)

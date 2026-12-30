# Made once (Dec 30, 2026): sets up the DINOv3 scanner model and fingerprints every card with it.
#   python build5.py base            model.onnx -> proj.npy, model.tflite
#   python build5.py shard I N       fingerprints for every N-th card, starting at I
#   python build5.py merge DIR OUT   joins the shards into the files art.py reads
import glob, json, os, re, sys, time
import numpy as np
import art
PAGES = 'https://taz-gaming.github.io/card-prices/'
GAMES = ['naruto', 'lorcana', 'onepiece', 'pokemon', 'yugioh', 'magic']

def load():
    out = {}
    for g in GAMES:
        j = json.loads(art.get_previous(PAGES + g + '.json')); out[g] = [c[0] for c in j['cards']]
        img = j.get('img')
        if img:
            for pid, iid in img['map'].items(): art.CLEAN[int(pid)] = iid if iid.startswith('http') else img['url'].replace('{id}', iid)
    return out

def base():
    import torch, timm, onnx, litert_torch, onnxruntime as ort
    from onnx import numpy_helper
    want = load(); rng = np.random.default_rng(7); ids = []
    for g in GAMES: ids += [int(p) for p in rng.choice(want[g], min(700, len(want[g])), replace=False)]
    f = art.embedder('model.onnx', np.eye(art.FULL, art.PROJ, dtype=np.float32))([art.prepare(im) for _, im in art.fetch_many(ids)])[:, art.PROJ:]
    W = np.linalg.svd(f, full_matrices=False)[2][:art.PROJ].T.astype(np.float32); np.save('proj.npy', W)
    o = onnx.load('model.onnx'); w = {i.name: numpy_helper.to_array(i) for i in o.graph.initializer}
    sd = {k[2:]: v for k, v in w.items() if k.startswith('b.')}
    for x in o.graph.node:
        k = re.match(r'/blocks\.(\d+)/(attn|mlp)/(\w+)/MatMul$', x.name)
        if k: sd[f'blocks.{k[1]}.{k[2]}.{k[3]}.weight'] = w[[i for i in x.input if i in w][0]].T
    net = timm.create_model('vit_small_patch16_dinov3.lvd1689m', pretrained=False, num_classes=0, img_size=art.SIZE).eval()
    net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in sd.items()}, strict=True)
    # The position pattern never changes for a fixed picture size: work it out once instead of on every look.
    get = net.rope.get_embed; memo = {}
    with torch.no_grad(): net.forward_features(torch.zeros(1, 3, art.SIZE, art.SIZE))
    def once(*a, **k):
        if 'v' not in memo: memo['v'] = get(*a, **k).detach().clone()
        return memo['v']
    net.rope.get_embed = once
    with torch.no_grad(): net.forward_features(torch.zeros(1, 3, art.SIZE, art.SIZE))
    print('RESULT position pattern fixed', 'v' in memo and tuple(memo['v'].shape))
    m = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); s = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    class Phone(torch.nn.Module):  # picture (1 x 256 x 256 x 3, -1..1) -> [quick part 128, exact part 768], each length 1
        def __init__(q): super().__init__(); q.b = net; q.register_buffer('W', torch.from_numpy(W))
        def forward(q, x):
            t = q.b.forward_features((((x + 1) / 2).permute(0, 3, 1, 2) - m) / s)
            f = torch.cat([t[:, 0], t[:, q.b.num_prefix_tokens:].mean(1)], 1); f = f / torch.linalg.norm(f, dim=1, keepdim=True)
            p = f @ q.W
            return torch.cat([p / torch.linalg.norm(p, dim=1, keepdim=True), f], 1)
    x = art.prepare(art.fetch(ids[-1])[1])[None]
    litert_torch.convert(Phone().eval(), (torch.from_numpy(x),)).export('model.tflite')
    from ai_edge_litert.interpreter import Interpreter
    i = Interpreter('model.tflite', num_threads=2); i.allocate_tensors(); i.set_tensor(i.get_input_details()[0]['index'], x); i.invoke()
    t = time.time(); [i.invoke() for _ in range(10)]; c = i.get_tensor(i.get_output_details()[0]['index'])[0]
    a = art.embedder('model.onnx', W)([x[0]])[0]
    q, e = float(a[:128] @ c[:128]), float(a[128:] @ c[128:])
    print('RESULT phone file vs job: quick', q, 'exact', e, 'size', c.shape, 'MB', os.path.getsize('model.tflite') >> 20, 'ms', round((time.time() - t) * 100))
    print('RESULT ops', sorted({z['op_name'] for z in i._get_ops_details()}))
    assert q > .999 and e > .999 and c.shape == (896,)

def shard(i, n):
    want = load(); model = art.embedder('model.onnx', np.load('proj.npy'))
    allc = [(g, p) for g in GAMES for p in want[g]][i::n]; P, C, miss = [], [], []
    for k in range(0, len(allc), 512):
        ch = [p for _, p in allc[k:k + 512]]; got = art.fetch_many(ch)
        if got: P += [p for p, _ in got]; C.append(art.to_codes(model([art.prepare(im) for _, im in got])))
        have = {p for p, _ in got}; miss += [p for p in ch if p not in have]
        print(k + len(ch), 'of', len(allc), 'missing', len(miss), flush=True)
    os.makedirs('out', exist_ok=True); np.savez(f'out/s{i}.npz', pids=np.array(P, np.int32), codes=np.concatenate(C), miss=np.array(miss, np.int32))

def merge(d, out):
    want = load(); os.makedirs(out, exist_ok=True); z = [np.load(f) for f in glob.glob(f'{d}/**/s*.npz', recursive=True)]
    P, C = np.concatenate([x['pids'] for x in z]), np.concatenate([x['codes'] for x in z]); meta = {'version': art.VERSION, 'dim': art.DIM, 'size': art.SIZE, 'games': {}}
    for g in GAMES:
        k = np.isin(P, want[g]); live = set(want[g])
        with open(f'{out}/{g}.pics.bin', 'wb') as f: pass
        art.write_index(f'{out}/{g}.pics.bin', P[k], C[k])
        np.array([p for p in P[k].tolist() if p in art.CLEAN], '<i4').tofile(f'{out}/{g}.clean')
        b = art.get_previous(PAGES + f'art/{g}.nopic'); old = np.frombuffer(b, '<i4') if b else []
        np.array(sorted(p for p in map(int, old) if p in live), '<i4').tofile(f'{out}/{g}.nopic')
        meta['games'][g] = {'count': int(k.sum()), 'of': len(want[g])}; print('RESULT', g, meta['games'][g], 'nopic', len(old))
    assert len(P) == len(set(P.tolist())) and len(P) > .97 * sum(map(len, want.values()))
    json.dump(meta, open(f'{out}/meta.json', 'w'))

if __name__ == '__main__':
    a = sys.argv; base() if a[1] == 'base' else shard(int(a[2]), int(a[3])) if a[1] == 'shard' else merge(a[2], a[3])

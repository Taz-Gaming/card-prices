# One-off: can the new model become the phone's file format, and does it still give the same numbers?
import numpy as np, torch, onnx, onnxruntime as ort, os, re, time, timm, litert_torch
from onnx import numpy_helper
import art
o = onnx.load('m/v3ftmix.onnx'); w = {i.name: numpy_helper.to_array(i) for i in o.graph.initializer}
sd = {k[2:]: v for k, v in w.items() if k.startswith('b.')}
for x in o.graph.node:
    k = re.match(r'/blocks\.(\d+)/(attn|mlp)/(\w+)/MatMul$', x.name)
    if k: sd[f'blocks.{k[1]}.{k[2]}.{k[3]}.weight'] = w[[i for i in x.input if i in w][0]].T
net = timm.create_model('vit_small_patch16_dinov3.lvd1689m', pretrained=False, num_classes=0, img_size=256).eval()
print('RESULT load', net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in sd.items()}, strict=False))
m = torch.tensor(art.MEAN).view(1, 3, 1, 1); s = torch.tensor(art.STD).view(1, 3, 1, 1)
class Phone(torch.nn.Module):
    def __init__(q): super().__init__(); q.b = net
    def forward(q, x):
        f = q.b.forward_features((((x + 1) / 2).permute(0, 3, 1, 2) - m) / s)
        f = torch.cat([f[:, 0], f[:, q.b.num_prefix_tokens:].mean(1)], 1)
        return f / torch.linalg.norm(f, dim=1, keepdim=True)
p = Phone().eval(); x = np.random.default_rng(0).random((1, 256, 256, 3), np.float32) * 2 - 1
a = ort.InferenceSession('m/v3ftmix.onnx').run(None, {'x': ((x + 1) / 2).transpose(0, 3, 1, 2)})[0]
with torch.no_grad(): b = p(torch.from_numpy(x)).numpy()
print('RESULT rebuilt vs trained', float((a * b).sum()), flush=True)
e = litert_torch.convert(p, (torch.from_numpy(x),)); e.export('new.tflite')
from ai_edge_litert.interpreter import Interpreter
i = Interpreter('new.tflite', num_threads=2); i.allocate_tensors(); d = i.get_input_details()[0]; i.set_tensor(d['index'], x); i.invoke()
t = time.time(); [i.invoke() for _ in range(10)]; c = i.get_tensor(i.get_output_details()[0]['index'])
print('RESULT phone file vs trained', float((a * c).sum()), 'MB', round(os.path.getsize('new.tflite') / 2**20), 'ms', round((time.time() - t) * 100))
print('RESULT ops', sorted({z['op_name'] for z in i._get_ops_details()}))

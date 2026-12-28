# One-off: can the new model become the phone's file format, and does it still give the same numbers?
import numpy as np, torch, onnx, onnxruntime as ort, os, time
from onnx2torch import convert
import litert_torch
s = ort.InferenceSession('m/v3ftmix.onnx'); x = np.random.default_rng(0).random((1, 3, 256, 256), np.float32); a = s.run(None, {'x': x})[0]
n = convert(onnx.load('m/v3ftmix.onnx')).eval()
with torch.no_grad(): b = n(torch.from_numpy(x)).numpy()
print('RESULT torch vs onnx cosine', float((a * b).sum()))
e = litert_torch.convert(n, (torch.from_numpy(x),)); c = np.asarray(e(torch.from_numpy(x))); e.export('new.tflite')
print('RESULT phone file vs original cosine', float((a * c).sum()), 'MB', os.path.getsize('new.tflite') / 2**20)

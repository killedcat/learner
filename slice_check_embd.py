import gguf, numpy as np, os
from gguf import GGUFReader
from gguf.quants import dequantize

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
for path in [os.path.join(REPO_DIR, "crack", "models", "Qwen3-30B-A3B-Instruct-Q4_K_M.gguf"),
             os.path.join(REPO_DIR, "crack", "models", "qwen3-30b-slice2.gguf")]:
    r = GGUFReader(path)
    t = None
    for x in r.tensors:
        if x.name == "token_embd.weight":
            t = x
            break
    print(path.split("\\")[-1], t.name, t.tensor_type, t.shape, t.data.shape, t.data.dtype)
    data = t.data
    row_bytes = data[279]
    ne0 = int(t.shape[0])
    q = dequantize(row_bytes, t.tensor_type)
    print("  row279 dequant first5:", q[:5], "norm:", float(np.sqrt((q.astype(np.float64)**2).sum())))

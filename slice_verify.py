import gguf, numpy as np, os
from gguf import GGUFReader

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
src = GGUFReader(os.path.join(REPO_DIR, "crack", "models", "Qwen3-30B-A3B-Instruct-Q4_K_M.gguf"))
dst = GGUFReader(os.path.join(REPO_DIR, "crack", "models", "qwen3-30b-slice2.gguf"))

def get(r, name):
    for t in r.tensors:
        if t.name == name:
            return t
    return None

for nm in ["token_embd.weight", "blk.0.attn_k.weight", "blk.0.attn_q.weight", "output.weight"]:
    a = get(src, nm)
    b = get(dst, nm)
    if a is None or b is None:
        print(nm, "MISSING", a is None, b is None)
        continue
    same = a.data.shape == b.data.shape and np.array_equal(np.asarray(a.data), np.asarray(b.data))
    print(nm, "shape", a.data.shape, b.data.shape, "identical:", same)

import gguf, numpy as np, os
from gguf import GGUFValueType as VT

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(REPO_DIR, "crack", "models", "Qwen3-30B-A3B-Instruct-Q4_K_M.gguf")
dst = os.path.join(REPO_DIR, "crack", "models", "qwen3-30b-slice2.gguf")
KEEP = 2

r = gguf.GGUFReader(src)
arch = r.fields["general.architecture"].parts[r.fields["general.architecture"].data[0]].tobytes().decode()
w = gguf.GGUFWriter(dst, arch)

_added = []
def kv(name, val, t, sub=None):
    _added.append(name)
    w.add_key_value(name, val, t, sub_type=sub)

for name, field in r.fields.items():
    if name.startswith("general.") or name.startswith("GGUF."):
        continue
    typ = field.types[0]
    parts = [field.parts[i] for i in field.data]
    if typ == VT.STRING:
        kv(name, parts[0].tobytes().decode(), VT.STRING)
    elif len(parts) == 1:
        v = parts[0][0]
        if typ in (VT.FLOAT32, VT.FLOAT64):
            kv(name, float(v), typ)
        elif typ == VT.BOOL:
            kv(name, bool(v), typ)
        elif typ in (VT.INT32, VT.UINT32, VT.INT64, VT.UINT64, VT.INT16, VT.UINT16, VT.INT8, VT.UINT8):
            kv(name, int(v), typ)
        else:
            raise SystemExit(f"unhandled scalar type {typ} for {name}")
    elif typ == VT.ARRAY:
        kinds = set(field.types[1:])
        try:
            if kinds == {VT.STRING}:
                arr = [p.tobytes().decode() for p in parts]
                kv(name, arr, VT.ARRAY, sub=VT.STRING)
            else:
                arr = [p[0].item() for p in parts]
                kv(name, arr, VT.ARRAY, sub=list(kinds)[0])
        except Exception as e:
            print("ARRAY FAIL", _added[-1], e)
            raise
    else:
        raise SystemExit(f"unhandled metadata {name} type {typ}")

for name in {k for k in r.fields if k.endswith("block_count")}:
    kv(name, KEEP, VT.UINT32)
    print("patched", name, "->", KEEP)

n_kept = 0
for t in r.tensors:
    if t.name.startswith("blk.") and int(t.name.split(".")[1]) >= KEEP:
        continue
    if int(t.tensor_type) >= 1 and t.tensor_type != gguf.GGMLQuantizationType.F16 and t.tensor_type != gguf.GGMLQuantizationType.BF16:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    else:
        w.add_tensor(t.name, t.data)
    n_kept += 1
print("tensors kept:", n_kept)

try:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
except Exception as e:
    print("WRITE FAIL at key:", _added[-1] if _added else None, e)
    raise
print("wrote", dst, round(os.path.getsize(dst)/2**30, 2), "GiB")

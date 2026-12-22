import gguf, os

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(REPO_DIR, "crack", "models", "Qwen3-30B-A3B-Instruct-Q4_K_M.gguf")
dst = os.path.join(REPO_DIR, "crack", "models", "qwen3-30b-slice2.gguf")
KEEP = 2

r = gguf.GGUFReader(src)
print("fields:", len(r.fields))
nblk = None
for name, field in r.fields.items():
    if name.endswith("block_count"):
        nblk = int(field.parts[field.data[0]][0])
        print("block_count key:", name, nblk)
keep_keys = set()
for name, field in r.fields.items():
    if not name.startswith("blk."):
        keep_keys.add(name)
for i in range(KEEP):
    keep_keys.add(f"blk.{i}.")
print("meta keys kept:", len([k for k in keep_keys if not k.endswith('.')]))

import importlib.util, importlib.machinery, os

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MEMBRANE_MODEL",
    os.path.join(REPO_DIR, "crack", "models", "Qwen3-30B-A3B-Instruct-Q4_K_M.gguf"))
spec = importlib.util.spec_from_loader("veil",
    importlib.machinery.SourceFileLoader("veil", os.path.join(REPO_DIR, "veil")))
v = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(v)
except SystemExit:
    print("veil is running; stop it first")
    raise SystemExit(1)

print("tokens loaded:", len(v.TOKENS))
ids = v.encode_text("the quick brown fox jumps over the lazy dog")
print("encode:", ids[:8], "...")
lines = v.pairs_to_lines([(i, None) for i in ids])
print("glyph lines:", lines)
back = [v.decode_line(x, True) for x in lines]
print("decode:", " ".join(x for x in back if x))
assert "quick" in " ".join(back), "roundtrip lost words"

coin_word, coin = "telescope", None
ledger = v.gloss_module.CoinLedger(os.path.join(os.path.dirname(v.__file__), "gloss.coins"))
coin = ledger.lookup_or_mint(coin_word)
print("coin:", coin_word, "->", coin, "->", ledger.coin_to_word.get(coin))
line = v.decode_line(coin, True)
print("coin decode:", line)
assert coin_word in line
print("ROUNDTRIP PASS")

import argparse, json, os, random, struct, sys, urllib.request

import numpy as np

CAL_ALPHABET = "⌁⊙⊃⊂∿⁂⋯∅✓⌇∙"
POOL_WORDS = [" the", " and", " of", " to", " in", " is", " was", " for", " on", " that",
              " with", " as", " it", " at", " by", " from", " or", " an", " be", " this"]


def post(url, body, timeout=120):
    rq = urllib.request.Request(url.rstrip("/"), data=json.dumps(body).encode("utf-8"),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def props(url):
    d = get(url.rstrip("/") + "/props")
    return str(d.get("model_path") or "")


def tokenize(url, content):
    return post(url + "/tokenize", {"content": content})["tokens"]


def mint(url, piece, sources):
    return post(url + "/mint", {"piece": piece, "sources": [int(s) for s in sources]})


def save(url):
    try:
        post(url + "/save", {})
    except Exception:
        pass


class Ledger:
    pass


def read_ledger(path):
    L = Ledger()
    with open(path, "rb") as f:
        buf = f.read()
    o = 0
    def take(fmt):
        nonlocal o
        n = struct.calcsize(fmt)
        v = struct.unpack_from(fmt, buf, o)
        o += n
        return v
    magic = take("<4s")[0]
    if magic != b"MRW1":
        raise ValueError("bad magic in " + path)
    L.n_base, L.n_embd = take("<I")[0], take("<q")[0]
    L.count, L.birth_rows, L.n_retired, L.n_woken, L.n_sources = take("<IIIII")
    pieces = []
    for _ in range(L.count):
        ln = take("<I")[0]
        pieces.append(buf[o:o + ln].decode("utf-8"))
        o += ln
    L.pieces = pieces
    L.piece_of = {L.n_base + k: p for k, p in enumerate(pieces)}
    L.rows = np.frombuffer(buf, dtype="<f4", count=L.count * L.n_embd, offset=o).reshape(
        L.count, L.n_embd).astype(np.float64) if L.count else np.zeros((0, L.n_embd))
    o += L.count * L.n_embd * 4
    L.births = np.frombuffer(buf, dtype="<f4", count=L.birth_rows * L.n_embd, offset=o).reshape(
        L.birth_rows, L.n_embd).astype(np.float64) if L.birth_rows else np.zeros((0, L.n_embd))
    o += L.birth_rows * L.n_embd * 4
    L.retired = set()
    for _ in range(L.n_retired):
        L.retired.add(take("<I")[0])
    L.woken = {}
    for _ in range(L.n_woken):
        b, c = take("<II")
        L.woken[b] = c
    L.sources = {}
    for _ in range(L.n_sources):
        i, n = take("<II")
        L.sources[i] = list(struct.unpack_from("<" + "I" * n, buf, o)) if n else []
        o += n * 4
    vit = take("<I")[0]
    L.ages = {}
    if vit == 1:
        for k in range(L.count):
            has_m = take("<I")[0]
            if has_m:
                o += L.n_embd * 4
            L.ages[L.n_base + k] = take("<I")[0]
    n_dead = take("<I")[0]
    L.dead = {}
    for _ in range(n_dead):
        ln = take("<I")[0]
        p = buf[o:o + ln].decode("utf-8")
        o += ln
        L.dead[p] = take("<I")[0]
    if o != len(buf):
        raise ValueError("trailing bytes in " + path)
    return L


def birth_row(L, ident):
    k = ident - L.n_base
    if 0 <= k < L.birth_rows:
        return L.births[k]
    return None


def calibrate(tutor, main, n, pool_k, tled):
    tp = tokenize(tutor, " the")
    mp = tokenize(main, " the")
    if not tp or not mp or tp[-1] != mp[-1]:
        raise SystemExit("tokenizer mismatch: tutor " + str(tp[-1:]) + " vs main " + str(mp[-1:]))
    w2 = tokenize(tutor, " and")
    if not w2 or w2[-1] != tokenize(main, " and")[-1]:
        raise SystemExit("tokenizer mismatch on second probe")
    pool = []
    for w in POOL_WORDS:
        t = tokenize(tutor, w)
        if t and t[-1] == tokenize(main, w)[-1]:
            pool.append(t[-1])
        if len(pool) >= pool_k:
            break
    if len(pool) < 2:
        raise SystemExit("shared source pool too small")
    rng = random.Random()
    cohort = []
    for _ in range(n):
        piece = "".join(rng.choice(CAL_ALPHABET) for _ in range(5))
        srcs = rng.sample(pool, 2)
        ti = mint(tutor, piece, srcs)["id"]
        mi = mint(main, piece, srcs)["id"]
        cohort.append(piece)
    state = tled + ".apprentice.json"
    try:
        with open(state, encoding="utf-8") as f:
            prev = json.load(f).get("calibration", [])
    except (OSError, ValueError):
        prev = []
    try:
        with open(state, "w", encoding="utf-8") as f:
            json.dump({"calibration": list(dict.fromkeys(prev + cohort))}, f, ensure_ascii=False)
    except OSError:
        pass
    save(tutor)
    save(main)
    return cohort


def is_calibration(piece, state_path):
    try:
        with open(state_path, encoding="utf-8") as f:
            return piece in json.load(f).get("calibration", [])
    except (OSError, ValueError):
        return False


def cosines(A, B):
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    ok = (na > 0) & (nb > 0)
    return np.sum(A[ok] * B[ok], axis=1) / (na[ok] * nb[ok])


def top1(A, Ball, pos):
    hits = 0
    for a, j in zip(A, pos):
        d = cosines(np.repeat(a[None, :], Ball.shape[0], axis=0), Ball)
        if len(d) and int(d.argmax()) == int(j):
            hits += 1
    return hits / max(1, len(A))


def fit(tled, mled, cal_state):
    T = read_ledger(tled)
    M = read_ledger(mled)
    both = [p for p in T.pieces if p in set(M.pieces)]
    A, B, used = [], [], []
    for p in both:
        kT = T.n_base + T.pieces.index(p)
        kM = M.n_base + M.pieces.index(p)
        at, bt = birth_row(T, kT), birth_row(M, kM)
        if at is None or bt is None:
            continue
        A.append(at)
        B.append(bt)
        used.append(p)
    A, B = np.array(A), np.array(B)
    if A.shape[0] < 4:
        raise SystemExit("cohort too small to fit (" + str(A.shape[0]) + " shared births)")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(A))
    cut = max(1, int(len(A) * 0.8))
    tr, he = order[:cut], order[cut:]
    At, Bt, Ah, Bh = A[tr], B[tr], A[he], B[he]
    H = At.T @ Bt
    U, S, Vt = np.linalg.svd(H, full_matrices=False)
    R = U @ Vt
    s = np.linalg.norm(Bt, axis=1).sum() / max(1e-12, np.linalg.norm(At @ R, axis=1).sum())
    pad = M.n_embd - T.n_embd
    zeropad = lambda X: np.pad(X, ((0, 0), (0, pad))) if pad > 0 else X[:, :M.n_embd]
    before = cosines(zeropad(Ah), Bh)
    after = cosines((Ah @ R) * s, Bh)
    Q, _ = np.linalg.qr(rng.standard_normal((T.n_embd, T.n_embd)))
    Rc = Q @ R
    sc = np.linalg.norm(Bt, axis=1).sum() / max(1e-12, np.linalg.norm(At @ Rc, axis=1).sum())
    ctrl = cosines((Ah @ Rc) * sc, Bh)
    Ball = B
    t_before = top1(zeropad(Ah), Ball, he)
    t_after = top1((Ah @ R) * s, Ball, he)
    t_ctrl = top1((Ah @ Rc) * sc, Ball, he)
    print("cohort: " + str(len(A)) + " shared births (" + str(len(tr)) + " train, "
          + str(len(he)) + " held out), tutor n_embd " + str(T.n_embd)
          + ", main n_embd " + str(M.n_embd))
    print("held-out paired cosine  before rotation: " + f"{before.mean():.4f}"
          + "  after rotation: " + f"{after.mean():.4f}"
          + "  shuffled control: " + f"{ctrl.mean():.4f}")
    print("held-out top-1 retrieval before: " + f"{t_before:.2f}"
          + "  after: " + f"{t_after:.2f}"
          + "  control: " + f"{t_ctrl:.2f}")
    print("scale s: " + f"{s:.4f}" + "  control s: " + f"{sc:.4f}")
    return T, M, R, s, used


def plant(tutor, main, tled, mled, R, s, cal_state):
    T = read_ledger(tled)
    M = read_ledger(mled)
    living_main = set(M.pieces)
    planted, skipped = 0, 0
    for k in range(T.count):
        ident = T.n_base + k
        piece = T.pieces[k]
        row = T.rows[k]
        why = None
        if ident in T.retired:
            why = "retired"
        elif is_calibration(piece, cal_state):
            why = "calibration"
        elif np.linalg.norm(row) <= 1e-6:
            why = "empty"
        elif piece in living_main:
            why = "already living in main"
        if why:
            skipped += 1
            print("skip " + piece[:16] + " (" + why + ")")
            continue
        srcs = T.sources.get(ident, [])
        out = (row @ R) * s
        print("plant " + piece[:16] + " id " + str(ident) + " sources " + str(len(srcs))
              + " norm " + f"{np.linalg.norm(out):.3f}")
        if ARGS.yes:
            post(main + "/plant", {"piece": piece, "row": [float(x) for x in out],
                                   "sources": [int(x) for x in srcs]})
        planted += 1
    print("planted: " + str(planted) + (" (dry run, use --yes)" if not ARGS.yes else "")
          + "  skipped: " + str(skipped))
    if ARGS.yes:
        save(main)


def ledger_for(url, override):
    if override:
        return override
    p = props(url)
    if not p:
        raise SystemExit("no model_path from " + url + "/props; pass --ledger")
    return p + ".marrow"


ARGS = None


def main():
    global ARGS
    ap = argparse.ArgumentParser(description="transplant the tutor tongue into the main vessel via procrustes")
    ap.add_argument("--tutor", default="http://127.0.0.1:8479")
    ap.add_argument("--main", default="http://127.0.0.1:8477")
    ap.add_argument("--ledger", help="tutor ledger path (default <tutor model path>.marrow)")
    ap.add_argument("--calibrate", type=int, nargs="?", const=64, default=0, metavar="N",
                    help="mint N identical glyphs in both vessels first (default 64)")
    ap.add_argument("--check", action="store_true", help="fit + report only, no writes")
    ap.add_argument("--plant", action="store_true", help="plant tutor living rows into main")
    ap.add_argument("--yes", action="store_true", help="required with --plant to actually write")
    ap.add_argument("--sources", type=int, default=10, metavar="K",
                    help="size of the shared source-token pool for calibration")
    ARGS = ap.parse_args()
    tled = ledger_for(ARGS.tutor, ARGS.ledger)
    mled = ledger_for(ARGS.main, None)
    print("tutor ledger: " + tled)
    print("main  ledger: " + mled)
    if not os.path.isfile(tled) or not os.path.isfile(mled):
        raise SystemExit("missing ledger file")
    if ARGS.calibrate > 0:
        calibrate(ARGS.tutor, ARGS.main, ARGS.calibrate, ARGS.sources, tled)
        print("calibrated " + str(ARGS.calibrate) + " glyphs in both vessels")
    T, M, R, s, used = fit(tled, mled, tled + ".apprentice.json")
    if ARGS.plant:
        plant(ARGS.tutor, ARGS.main, tled, mled, R, s, tled + ".apprentice.json")


if __name__ == "__main__":
    main()

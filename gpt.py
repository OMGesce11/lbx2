"""Sifirdan mini-GPT: karakter duzeyinde Transformer, NumPy disinda
hicbir ML kutuphanesi yok.

GPT'nin temel bilesenleri elle yazilmistir:
  - Coklu-bas dikkat (multi-head self-attention) + nedensel maske
  - LayerNorm (ileri + geri yasilim)
  - Ileri beslemeli blok (MLP), artik baglantilar (residual)
  - Adam optimizasyonu, gradyan kirpilma (clipping)

Kullanim:
    python gpt.py gradcheck                       # backprop dogrulamasi
    python gpt.py train --steps 3000              # egitim
    python gpt.py sample --prompt "yapay zeka"    # metin uretimi
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

CONFIG = {"d_model": 64, "n_heads": 4, "n_layers": 2, "block_size": 64}

WIKI_TITLES = [
    "Yapay zeka", "Sinir ağı", "Bilgisayar", "Matematik", "Türkiye",
    "İstanbul", "Uzay", "Müzik", "Futbol", "Kitap", "Deniz", "Ağaç",
]

EPS = 1e-5

# Buyuk derlem hedefi: ~9M karakter ≈ 1.3M kelime
BIG_CORPUS_CHARS = 9_000_000


# ---------------------------------------------------------------- corpus

def _wiki_request(url: str) -> dict:
    import urllib.request
    req = urllib.request.Request(url, headers={
        "User-Agent": "lbx2-mini-gpt/1.0 (egitim amacli derlem indirme)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_texts(data: dict) -> dict:
    return {page["pageid"]: page.get("extract", "")
            for page in data.get("query", {}).get("pages", {}).values()}


def fetch_corpus(path: Path) -> str:
    if path.exists() and path.stat().st_size > 1000:
        return path.read_text(encoding="utf-8")
    import re
    import urllib.parse

    api = "https://tr.wikipedia.org/w/api.php"
    chunks = []
    for i in range(0, len(WIKI_TITLES), 5):
        titles = "|".join(WIKI_TITLES[i:i + 5])
        url = (f"{api}?action=query&prop=extracts&explaintext=1&format=json"
               f"&redirects=1&titles={urllib.parse.quote(titles)}")
        for text in _extract_texts(_wiki_request(url)).values():
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                chunks.append(text)
    corpus = "\n\n".join(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(corpus, encoding="utf-8")
    return corpus


CIRRUS_URL = ("https://dumps.wikimedia.org/other/cirrussearch/"
              "20251229/trwiki-20251229-cirrussearch-content.json.gz")


def fetch_big_corpus(path: Path, target_chars: int = BIG_CORPUS_CHARS,
                     max_bytes: int = 250_000_000) -> str:
    """CirrusSearch dump'inin ilk bolumunu akis halinde indirip duz metinleri
    suzer. Mevcut derleme ekler; hedefe ulasinca durur."""
    import gzip
    import re
    import time
    import urllib.request

    path.parent.mkdir(parents=True, exist_ok=True)
    seen_path = path.with_suffix(".seen.json")
    seen = set()
    if seen_path.exists():
        seen = set(json.loads(seen_path.read_text(encoding="utf-8")))
    corpus = path.read_text(encoding="utf-8") if path.exists() else ""
    print(f"Mevcut derlem: {len(corpus):,} karakter, hedef {target_chars:,}")
    if len(corpus) >= target_chars:
        return corpus
    need = target_chars - len(corpus)

    req = urllib.request.Request(CIRRUS_URL, headers={
        "User-Agent": "lbx2-mini-gpt/1.0 (egitim amacli derlem indirme)",
        "Range": f"bytes=0-{max_bytes}"})
    collected = 0
    articles = 0
    started = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp, \
            open(path, "a", encoding="utf-8") as fh:
        gz = gzip.GzipFile(fileobj=resp)
        try:
            for line in gz:
                if collected >= need:
                    break
                try:
                    doc = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                text = doc.get("text", "")
                pageid = doc.get("page_id")
                if not text or len(text) < 500 or pageid in seen:
                    continue
                seen.add(pageid)
                text = re.sub(r"\n{3,}", "\n\n", text).strip()
                if not text:
                    continue
                fh.write("\n\n" + text)
                corpus += "\n\n" + text
                collected += len(text)
                articles += 1
                if articles % 500 == 0:
                    fh.flush()
                    print(f"  {articles} makale, +{collected:,} karakter "
                          f"({time.time() - started:.0f}s)")
        except (EOFError, OSError):
            pass
    seen_path.write_text(json.dumps(sorted(seen)), encoding="utf-8")
    print(f"Derlem hazir: {len(corpus):,} karakter, {articles} makale eklendi")
    return corpus


# ---------------------------------------------------------------- model

class MiniGPT:
    def __init__(self, vocab_size: int, d_model=None, n_heads=None,
                 n_layers=None, block_size=None, rng=None):
        cfg = CONFIG
        self.V = vocab_size
        self.d = d_model or cfg["d_model"]
        self.H = n_heads or cfg["n_heads"]
        self.L = n_layers or cfg["n_layers"]
        self.T = block_size or cfg["block_size"]
        self.dh = self.d // self.H
        self.rng = rng or np.random.default_rng(0)
        self.p = {}
        self._init()

    def _init(self):
        r = self.rng
        p = self.p
        p["tok"] = r.normal(0, 0.02, (self.V, self.d))
        p["pos"] = r.normal(0, 0.02, (self.T, self.d))
        for l in range(self.L):
            pre = f"l{l}_"
            p[pre + "ln1_g"] = np.ones(self.d)
            p[pre + "ln1_b"] = np.zeros(self.d)
            p[pre + "ln2_g"] = np.ones(self.d)
            p[pre + "ln2_b"] = np.zeros(self.d)
            for w in ("Wq", "Wk", "Wv", "Wo"):
                p[pre + w] = r.normal(0, 0.02, (self.d, self.d))
                p[pre + w.lower() + "b"] = np.zeros(self.d)
            p[pre + "fc1"] = r.normal(0, 0.02, (self.d, 4 * self.d))
            p[pre + "b1"] = np.zeros(4 * self.d)
            p[pre + "fc2"] = r.normal(0, 0.02, (4 * self.d, self.d))
            p[pre + "b2"] = np.zeros(self.d)
        p["lnf_g"] = np.ones(self.d)
        p["lnf_b"] = np.zeros(self.d)
        p["head"] = r.normal(0, 0.02, (self.d, self.V))

    # ---- bilesenler ----

    @staticmethod
    def layernorm(x, g, b, cache=None, use_cache=False):
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        xhat = (x - mu) / np.sqrt(var + EPS)
        y = g * xhat + b
        if use_cache:
            cache.update(x=x, xhat=xhat, std=np.sqrt(var + EPS))
        return y

    @staticmethod
    def layernorm_backward(dy, g, cache):
        x, xhat, std = cache["x"], cache["xhat"], cache["std"]
        dg = (dy * xhat).sum(axis=(0, 1))
        db = dy.sum(axis=(0, 1))
        dxhat = dy * g
        dx = (dxhat - dxhat.mean(-1, keepdims=True)
              - xhat * (dxhat * xhat).mean(-1, keepdims=True)) / std
        return dx, dg, db

    def attention(self, x, p, pre, cache, use_cache=False):
        B, T, d = x.shape
        H, dh = self.H, self.dh
        Q = x @ p[pre + "Wq"] + p[pre + "wqb"]
        K = x @ p[pre + "Wk"] + p[pre + "wkb"]
        V = x @ p[pre + "Wv"] + p[pre + "wvb"]
        Qh = Q.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        Kh = K.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        Vh = V.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        scores = Qh @ Kh.transpose(0, 1, 3, 2) / math.sqrt(dh)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
        scores -= scores.max(-1, keepdims=True)
        e = np.exp(scores)
        A = e / e.sum(-1, keepdims=True)
        Yh = A @ Vh
        Y = Yh.transpose(0, 2, 1, 3).reshape(B, T, d)
        out = Y @ p[pre + "Wo"] + p[pre + "wob"]
        if use_cache:
            cache.update(Qh=Qh, Kh=Kh, Vh=Vh, A=A, x=x)
        return out

    def attention_backward(self, dout, p, pre, cache):
        B, T, d = dout.shape
        H, dh = self.H, self.dh
        x, Qh, Kh, Vh, A = cache["x"], cache["Qh"], cache["Kh"], cache["Vh"], cache["A"]

        g = {}
        Yr = (A @ Vh).transpose(0, 2, 1, 3).reshape(B, T, d)
        g[pre + "Wo"] = Yr.reshape(-1, d).T @ dout.reshape(-1, d)
        g[pre + "wob"] = dout.sum((0, 1))
        dY = (dout @ p[pre + "Wo"].T).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

        dA = dY @ Vh.transpose(0, 1, 3, 2)
        dVh = A.transpose(0, 1, 3, 2) @ dY
        # softmax geri yasilimi: dS = A * (dA - satir toplami(A*dA))
        dS = A * (dA - (dA * A).sum(-1, keepdims=True))
        dQh = dS @ Kh / math.sqrt(dh)
        dKh = dS.transpose(0, 1, 3, 2) @ Qh / math.sqrt(dh)

        dQ = dQh.transpose(0, 2, 1, 3).reshape(B, T, d)
        dK = dKh.transpose(0, 2, 1, 3).reshape(B, T, d)
        dV = dVh.transpose(0, 2, 1, 3).reshape(B, T, d)

        xr = x.reshape(-1, d)
        for name, dv in (("Wq", dQ), ("Wk", dK), ("Wv", dV)):
            g[pre + name] = xr.T @ dv.reshape(-1, d)
            g[pre + name.lower() + "b"] = dv.sum((0, 1))
        dx = dQ @ p[pre + "Wq"].T + dK @ p[pre + "Wk"].T + dV @ p[pre + "Wv"].T
        return dx, g

    def mlp(self, x, p, pre, cache, use_cache=False):
        h = x @ p[pre + "fc1"] + p[pre + "b1"]
        a = np.tanh(h)
        out = a @ p[pre + "fc2"] + p[pre + "b2"]
        if use_cache:
            cache.update(x=x, a=a)
        return out

    def mlp_backward(self, dout, p, pre, cache):
        x, a = cache["x"], cache["a"]
        g = {}
        g[pre + "fc2"] = a.reshape(-1, a.shape[-1]).T @ dout.reshape(-1, dout.shape[-1])
        g[pre + "b2"] = dout.sum((0, 1))
        da = dout @ p[pre + "fc2"].T
        dh = da * (1.0 - a ** 2)
        g[pre + "fc1"] = x.reshape(-1, x.shape[-1]).T @ dh.reshape(-1, dh.shape[-1])
        g[pre + "b1"] = dh.sum((0, 1))
        dx = dh @ p[pre + "fc1"].T
        return dx, g

    # ---- ileri yasilim ----

    def forward(self, idx: np.ndarray) -> np.ndarray:
        """Logitleri doner (B, T, V). Ornek uretiminde kullanilir."""
        p = self.p
        T = idx.shape[1]
        h = p["tok"][idx] + p["pos"][:T]
        for l in range(self.L):
            pre = f"l{l}_"
            a_in = self.layernorm(h, p[pre + "ln1_g"], p[pre + "ln1_b"])
            h_mid = h + self.attention(a_in, p, pre, {})
            m_in = self.layernorm(h_mid, p[pre + "ln2_g"], p[pre + "ln2_b"])
            h = h_mid + self.mlp(m_in, p, pre, {})
        f_in = self.layernorm(h, p["lnf_g"], p["lnf_b"])
        return f_in @ p["head"]

    def loss_and_grads(self, idx: np.ndarray, targets: np.ndarray):
        """idx, targets: (B, T) tam sayi dizileri. Kayip + gradyanlar doner."""
        B, T = idx.shape
        p = self.p
        caches = [{} for _ in range(self.L)]

        h = p["tok"][idx] + p["pos"][:T]
        h_prevs = []
        for l in range(self.L):
            pre = f"l{l}_"
            c = caches[l]
            c["ln1"], c["attn"], c["ln2"], c["mlp"] = {}, {}, {}, {}
            h_prevs.append(h)
            a_in = self.layernorm(h, p[pre + "ln1_g"], p[pre + "ln1_b"],
                                  c["ln1"], use_cache=True)
            attn = self.attention(a_in, p, pre, c["attn"], use_cache=True)
            h_mid = h + attn
            c["h_mid"] = h_mid
            m_in = self.layernorm(h_mid, p[pre + "ln2_g"], p[pre + "ln2_b"],
                                  c["ln2"], use_cache=True)
            ff = self.mlp(m_in, p, pre, c["mlp"], use_cache=True)
            h = h_mid + ff

        f_in = self.layernorm(h, p["lnf_g"], p["lnf_b"],
                              caches[-1].setdefault("lnf", {}), use_cache=True)
        logits = f_in @ p["head"]

        flat_logits = logits.reshape(-1, self.V)
        flat_targets = targets.reshape(-1)
        shifted = flat_logits - flat_logits.max(-1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
        loss = -log_probs[np.arange(len(flat_targets)), flat_targets].mean()

        dlogits = np.exp(log_probs)
        dlogits[np.arange(len(flat_targets)), flat_targets] -= 1.0
        dlogits /= len(flat_targets)

        grads = {}
        grads["head"] = f_in.reshape(-1, self.d).T @ dlogits
        dh = (dlogits @ p["head"].T).reshape(B, T, self.d)

        dx, dg, db = self.layernorm_backward(dh, p["lnf_g"], caches[-1]["lnf"])
        grads["lnf_g"], grads["lnf_b"] = dg, db
        dh = dx

        for l in reversed(range(self.L)):
            pre = f"l{l}_"
            c = caches[l]
            # h_out = h_mid + ff(h_mid): once MLP yolu, sonra LN2
            d_ff, g_mlp = self.mlp_backward(dh, p, pre, c["mlp"])
            grads.update(g_mlp)
            dm_in, dg2, db2 = self.layernorm_backward(
                d_ff, p[pre + "ln2_g"], c["ln2"])
            grads[pre + "ln2_g"], grads[pre + "ln2_b"] = dg2, db2
            # dh_mid = kimlik (residual) + ln2 -> mlp yolu
            dh_mid = dh + dm_in
            # h_mid = h_prev + attn(ln1(h_prev)): dikkat yolu, sonra LN1
            d_attn_out, g_attn = self.attention_backward(dh_mid, p, pre, c["attn"])
            grads.update(g_attn)
            da_in, dg1, db1 = self.layernorm_backward(
                d_attn_out, p[pre + "ln1_g"], c["ln1"])
            grads[pre + "ln1_g"], grads[pre + "ln1_b"] = dg1, db1
            dh = dh_mid + da_in

        d_tok = np.zeros_like(p["tok"])
        np.add.at(d_tok, idx.reshape(-1), dh.reshape(-1, self.d))
        grads["tok"] = d_tok
        grads["pos"] = np.zeros_like(p["pos"])
        grads["pos"][:T] = dh.sum(axis=0)
        return loss, grads


# ---------------------------------------------------------------- optimizasyon

class Adam:
    def __init__(self, params: dict, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        for k, g in grads.items():
            np.clip(g, -1.0, 1.0, out=g)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------- egitim / uretim

def save_checkpoint(model: MiniGPT, stoi: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **model.p)
    meta = {"stoi": stoi, "V": model.V, "d": model.d, "H": model.H,
            "L": model.L, "T": model.T}
    path.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_checkpoint(path: Path) -> MiniGPT:
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    model = MiniGPT(meta["V"], meta["d"], meta["H"], meta["L"], meta["T"])
    data = np.load(path)
    model.p = {k: data[k] for k in data.files}
    return model, meta["stoi"]


def encode(text: str, stoi: dict) -> np.ndarray:
    return np.array([stoi[c] for c in text if c in stoi], dtype=np.int64)


def sample(model: MiniGPT, stoi: dict, prompt: str, n_chars=300,
           temperature=0.8, rng=None) -> str:
    rng = rng or np.random.default_rng()
    itos = {i: c for c, i in stoi.items()}
    ids = list(encode(prompt, stoi))
    if not ids:
        ids = [rng.integers(model.V)]
    out = list(ids)
    for _ in range(n_chars):
        ctx = np.array(out[-model.T:], dtype=np.int64).reshape(1, -1)
        logits = model.forward(ctx)
        probs = np.exp(logits[0, -1, :] / temperature)
        probs /= probs.sum()
        nxt = int(rng.choice(model.V, p=probs))
        out.append(nxt)
    text = "".join(itos.get(i, "") for i in out)
    return text


def cmd_train(args) -> None:
    import re

    rng = np.random.default_rng(args.seed)
    data_dir = Path(__file__).resolve().parent / "data"
    big_path = data_dir / "wiki_tr_big.txt"
    if big_path.exists() and big_path.stat().st_size > 1_000_000:
        corpus = big_path.read_text(encoding="utf-8")
    else:
        print("Buyuk derlem yok, kucuk derlem kullaniliyor "
              "(buyutmek icin: python gpt.py fetchdata)")
        corpus = fetch_corpus(data_dir / "wiki_tr.txt")
    print(f"Derlem: {len(corpus):,} karakter, "
          f"{len(re.findall(r'[^\s]+', corpus)):,} kelime")

    chars = sorted(set(corpus))
    stoi = {c: i for i, c in enumerate(chars)}
    tokens = np.array([stoi[c] for c in corpus], dtype=np.int64)
    print(f"Kelime dagarcigi: {len(chars)} karakter")

    model = MiniGPT(len(chars), rng=rng)
    n_params = sum(v.size for v in model.p.values())
    print(f"Model: d={model.d} H={model.H} L={model.L} T={model.T} "
          f"({n_params:,} parametre)")

    opt = Adam(model.p, lr=args.lr)
    key = rng.integers(0, len(tokens) - model.T - 1)
    print(f"Egitim basliyor: {args.steps} adim (batch {args.batch})...")
    running = []
    for step in range(1, args.steps + 1):
        ix = rng.integers(0, len(tokens) - model.T - 1, size=args.batch)
        idx = np.stack([tokens[i:i + model.T] for i in ix])
        tgt = np.stack([tokens[i + 1:i + model.T + 1] for i in ix])
        loss, grads = model.loss_and_grads(idx, tgt)
        opt.step(model.p, grads)
        running.append(loss)
        if step % 100 == 0 or step == 1:
            print(f"adim {step:5d}/{args.steps}  kayip {np.mean(running):.4f}")
            running = []

    ckpt = Path(__file__).resolve().parent / "models" / "mini_gpt.npz"
    save_checkpoint(model, stoi, ckpt)
    print(f"\nModel kaydedildi: {ckpt}")

    print("\n--- ornek uretim ---")
    print(sample(model, stoi, "yapay zeka", 300, 0.8, rng))


def cmd_sample(args) -> None:
    ckpt = Path(__file__).resolve().parent / "models" / "mini_gpt.npz"
    if not ckpt.exists():
        raise SystemExit("Once egitim gerekli: python gpt.py train")
    model, stoi = load_checkpoint(ckpt)
    print(sample(model, stoi, args.prompt, args.chars, args.temperature))


def cmd_fetchdata(args) -> None:
    path = Path(__file__).resolve().parent / "data" / "wiki_tr_big.txt"
    fetch_big_corpus(path, target_chars=args.target_chars)


def cmd_gradcheck(_args) -> None:
    rng = np.random.default_rng(3)
    model = MiniGPT(vocab_size=11, d_model=8, n_heads=2, n_layers=2,
                    block_size=6, rng=rng)
    B, T = 2, 5
    idx = rng.integers(0, model.V, size=(B, T))
    tgt = rng.integers(0, model.V, size=(B, T))
    loss, grads = model.loss_and_grads(idx, tgt)

    eps = 1e-6
    max_rel = 0.0
    worst = ""
    for key in sorted(model.p):
        param = model.p[key]
        num = np.zeros_like(param)
        sampled = []
        it = np.nditer(param, flags=["multi_index"])
        count = 0
        while not it.finished and count < 20:
            i = it.multi_index
            orig = param[i]
            param[i] = orig + eps
            lp, _ = model.loss_and_grads(idx, tgt)
            param[i] = orig - eps
            lm, _ = model.loss_and_grads(idx, tgt)
            param[i] = orig
            num[i] = (lp - lm) / (2 * eps)
            sampled.append(i)
            it.iternext()
            count += 1
        an = np.array([grads[key][i] for i in sampled])
        nm = np.array([num[i] for i in sampled])
        denom = max(np.abs(nm).max(), np.abs(an).max(), 1e-8)
        rel = np.abs(nm - an).max() / denom
        if rel > max_rel:
            max_rel, worst = rel, key
    print(f"en buyuk bagil gradyan hatasi: {max_rel:.2e} ({worst})")
    assert max_rel < 1e-4, "gradyan kontrolu basarisiz"
    print("gradyan kontrolu OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sifirdan mini-GPT")
    sub = parser.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="modeli egit")
    tr.add_argument("--steps", type=int, default=3000)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--seed", type=int, default=0)

    sa = sub.add_parser("sample", help="metin uret")
    sa.add_argument("--prompt", type=str, default="yapay zeka")
    sa.add_argument("--chars", type=int, default=300)
    sa.add_argument("--temperature", type=float, default=0.8)

    fd = sub.add_parser("fetchdata", help="buyuk derlem indir")
    fd.add_argument("--target-chars", type=int, default=BIG_CORPUS_CHARS)

    sub.add_parser("gradcheck", help="backprop'u dogrula")
    args = parser.parse_args()
    {"train": cmd_train, "sample": cmd_sample, "gradcheck": cmd_gradcheck,
     "fetchdata": cmd_fetchdata}[args.cmd](args)


if __name__ == "__main__":
    main()

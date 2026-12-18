"""Character-level decoder-only transformer with post-training and quantization-aware training.
Usage: train.py <places|names> <ctx> <cfg: a|b|c> <tied|untied> [steps] [qat_steps]
The loss is taken at the last window position only, like an n-gram: ctx tokens -> next token."""
import sys, json, math, time, random
import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call
from common import *

torch.set_num_threads(1)
# (layers, d_model, heads, multi-query attention, mlp width)
CFG = {"a": (1, 32, 4, False, 128), "b": (2, 32, 4, True, 128), "c": (2, 48, 4, True, 128)}

class RMS(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * s.g

class Block(nn.Module):
    def __init__(s, d, h, mqa, m):
        super().__init__(); s.h, s.hd = h, d // h; s.kvh = 1 if mqa else h
        s.n1, s.n2 = RMS(d), RMS(d)
        s.q = nn.Linear(d, d, bias=False); s.k = nn.Linear(d, s.kvh * s.hd, bias=False)
        s.v = nn.Linear(d, s.kvh * s.hd, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.f1 = nn.Linear(d, m, bias=False); s.f2 = nn.Linear(m, d, bias=False)
    def forward(s, x):
        B, T, _ = x.shape; y = s.n1(x)
        q = s.q(y).view(B, T, s.h, s.hd).transpose(1, 2)
        k = s.k(y).view(B, T, s.kvh, s.hd).transpose(1, 2).expand(B, s.h, T, s.hd)
        v = s.v(y).view(B, T, s.kvh, s.hd).transpose(1, 2).expand(B, s.h, T, s.hd)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1)
        x = x + s.o(a)
        return x + s.f2(F.relu(s.f1(s.n2(x))))

class LM(nn.Module):
    def __init__(s, cfg, ctx, tied):
        super().__init__(); L, d, h, mqa, m = CFG[cfg]; s.tied = tied
        s.tok = nn.Embedding(V, d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.ModuleList(Block(d, h, mqa, m) for _ in range(L)); s.nf = RMS(d)
        if not tied: s.head = nn.Linear(d, V, bias=False)
        for p in s.parameters():
            if p.dim() > 1: nn.init.normal_(p, std=0.02 if p.shape[0] == V or p.shape[0] == ctx else d ** -.5)
    def forward(s, x):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1]))
        for b in s.blocks: h = b(h)
        h = s.nf(h)[:, -1]
        return h @ s.tok.weight.T if s.tied else s.head(h)

def nparams(m): return sum(p.numel() for p in m.parameters())  # tied weights are counted once

# Symmetric fake quantization. Scale is a power of two (pow2) or a float (rowf); rows are dim 0.
def fq(w, bits, mode):
    qm = 2 ** (bits - 1) - 1
    amax = (w.abs().amax() if mode == "tensor" or w.dim() < 2 else w.abs().amax(1, keepdim=True)).clamp_min(1e-8)
    sc = amax / qm
    if mode != "rowf": sc = 2 ** torch.ceil(torch.log2(sc))  # rounding the scale up means no clipping
    return (w / sc).round().clamp(-qm - 1, qm) * sc

SCHEMES = {"int8_pow2": (8, "tensor"), "int8_row": (8, "rowf"), "int4_row_pow2": (4, "row")}

def qparams(m, scheme, ste=False):
    bits, mode = SCHEMES[scheme]; out = {}
    for n, p in m.named_parameters():
        q = fq(p, bits, mode); out[n] = p + (q - p).detach() if ste else q.detach()
    return out

@torch.no_grad()
def evaluate(m, X, Y, params=None):
    f = (lambda x: functional_call(m, params, (x,))) if params else m
    return sum(F.cross_entropy(f(X[i:i + 4096]), Y[i:i + 4096], reduction="sum").item() for i in range(0, len(X), 4096)) / len(X)

def fit(m, X, Y, Xv, Yv, steps, lr, scheme=None, bs=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05 if not scheme else .01)
    best, bs_ = 9, None
    for t in range(steps):
        i = torch.randint(len(X), (bs,), generator=g)
        out = functional_call(m, qparams(m, scheme, True), (X[i],)) if scheme else m(X[i])
        loss = F.cross_entropy(out, Y[i]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (t + 1) % 250 == 0 or t + 1 == steps:
            v = evaluate(m, Xv, Yv, qparams(m, scheme) if scheme else None)
            if v < best: best, bs_ = v, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(bs_); return best

@torch.no_grad()
def sample(m, ctx, n, rng, params=None, T=1.0):
    f = (lambda x: functional_call(m, params, (x,))) if params else m
    out = []
    while len(out) < n:
        h, s = [0] * ctx, []
        while len(s) < 20:
            p = F.softmax(f(torch.tensor([h])) / T, -1)[0].tolist(); i = rng.choices(range(V), p)[0]
            if i == 0: break
            s.append(i); h = h[1:] + [i]
        out.append(dec(s))
    return out

if __name__ == "__main__":
    ds, ctx, cfg, tie = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4] == "tied"
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 6000; qsteps = int(sys.argv[6]) if len(sys.argv) > 6 else 1500
    torch.manual_seed(0); tag = f"{ds}_c{ctx}_{cfg}_{'tied' if tie else 'untied'}"
    T = lambda s: [torch.tensor(a) for a in windows(load(ds, s), ctx)]
    (X, Y), (Xv, Yv) = T("train"), T("val")
    m = LM(cfg, ctx, tie); t0 = time.time(); res = {"tag": tag, "params": nparams(m), "steps": steps, "qat_steps": qsteps, "seed": 0}
    res["float"] = fit(m, X, Y, Xv, Yv, steps, 3e-3)
    flt = {k: v.clone() for k, v in m.state_dict().items()}; ck = {"float": flt}
    for s in SCHEMES: res[s] = evaluate(m, Xv, Yv, qparams(m, s))
    for s in ("int8_pow2", "int4_row_pow2"):  # QAT starts from the float weights
        m.load_state_dict(flt); res["qat_" + s] = fit(m, X, Y, Xv, Yv, qsteps, 5e-4, s); ck["qat_" + s] = {k: v.clone() for k, v in m.state_dict().items()}
    res["sec"] = round(time.time() - t0); torch.save({"cfg": cfg, "ctx": ctx, "tied": tie, **ck}, D.parent / "runs" / f"{tag}.pt")
    json.dump(res, open(D.parent / "results" / f"{tag}.json", "w")); print(json.dumps(res))

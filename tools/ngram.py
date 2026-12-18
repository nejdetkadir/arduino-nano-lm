"""n-gram baselines: additive smoothing and interpolated Kneser-Ney, full and count-pruned to the
transformer's weight size (smoothing settings picked on the validation set). Usage: ngram.py <places|names>"""
import sys, json, math, random
from collections import defaultdict, Counter
from common import *

def counts(names, k):
    c = defaultdict(lambda: [0] * V)
    X, Y = windows(names, k)
    for x, y in zip(X, Y): c[tuple(x)][y] += 1
    return c

def nll(c, names, k, a):
    X, Y = windows(names, k); t = 0
    for x, y in zip(X, Y):
        r = c.get(tuple(x), [0] * V); t -= math.log((r[y] + a) / (sum(r) + a * V))
    return t / len(X)

def sample(c, k, a, n, rng):
    out = []
    while len(out) < n:
        h, s = [0] * k, []
        while len(s) < 20:
            r = c.get(tuple(h), [0] * V); i = rng.choices(range(V), [x + a for x in r])[0]
            if i == 0: break
            s.append(i); h = (h + [i])[1:]
        out.append(dec(s))
    return out

def kn(names, N, keep=1):
    """Interpolated Kneser-Ney tables: raw counts at order N, continuation counts below.
    n-grams of order 2..N seen fewer than `keep` times in training are dropped (count pruning)."""
    X, Y = windows(names, N - 1)
    raw = [Counter() for _ in range(N + 1)]
    for x, y in zip(X, Y):
        g = tuple(x) + (y,)
        for n in range(1, N + 1): raw[n][g[N - n:]] += 1
    tab = [None] * (N + 1)
    for n in range(N, 0, -1):
        val = raw[n] if n == N else Counter(g[1:] for g in raw[n + 1])
        tab[n] = {g: c for g, c in val.items() if n == 1 or raw[n][g] >= keep}
    tot, typ = [None], [None]
    for n in range(1, N + 1):
        t, k = Counter(), Counter()
        for g, c in tab[n].items(): t[g[:-1]] += c; k[g[:-1]] += 1
        tot.append(t); typ.append(k)
    return {"N": N, "tab": tab, "tot": tot, "typ": typ, "entries": sum(len(t) for t in tab[1:])}

def kn_probs(m, h, d):
    """Next-token distribution after history h (the last N-1 tokens)."""
    p = [1 / V] * V
    for n in range(1, m["N"] + 1):
        hh = tuple(h[len(h) - n + 1:]) if n > 1 else ()
        t = m["tot"][n].get(hh)
        if t:
            tab, w = m["tab"][n], d * m["typ"][n][hh] / t
            p = [max(tab.get(hh + (y,), 0) - d, 0) / t + w * p[y] for y in range(V)]
    return p

def kn_nll(m, names, d):
    X, Y = windows(names, m["N"] - 1)
    assert all(abs(sum(kn_probs(m, x, d)) - 1) < 1e-9 for x in X[::997])
    return sum(-math.log(kn_probs(m, x, d)[y]) for x, y in zip(X, Y)) / len(X)

def kn_sample(m, d, n, rng):
    out = []
    while len(out) < n:
        h, s = [0] * (m["N"] - 1), []
        while len(s) < 20:
            i = rng.choices(range(V), kn_probs(m, h, d))[0]
            if i == 0: break
            s.append(i); h = (h + [i])[1:]
        out.append(dec(s))
    return out

BUDGET = 13600  # bytes of int8 transformer weights

def best_kn(tr, va, orders, keeps):
    """(val loss, N, keep, d, entries) with the lowest validation loss among the given settings."""
    best = None
    for N in orders:
        for keep in keeps:
            m = kn(tr, N, keep)
            # shortcut: 3 bytes per stored n-gram, a lower bound that ignores lookup structures
            if keep > 1 and m["entries"] * 3 > BUDGET: continue
            for d in (.6, .75, .9):
                r = (round(kn_nll(m, va, d), 4), N, keep, d, m["entries"])
                if best is None or r < best: best = r
    return best

if __name__ == "__main__":
    ds = sys.argv[1]; tr, va = load(ds, "train"), load(ds, "val"); res = {}
    for k in range(1, 7):
        c = counts(tr, k)
        a, l = min(((a, nll(c, va, k, a)) for a in (.003, .01, .03, .05, .1, .2, .3, .5, 1)), key=lambda t: t[1])
        res[f"{k+1}gram"] = {"alpha": a, "val": round(l, 4)}
        if k == 2: res["trigram_samples"] = sample(c, k, a, 20, random.Random(0))
    for N in range(3, 7):
        l, N, _, d, e = best_kn(tr, va, [N], [1])
        res[f"kn_{N}gram"] = {"d": d, "val": l, "entries": e}
    l, N, keep, d, e = best_kn(tr, va, (3, 4, 5), (2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 400, 600, 800))
    res["kn_pruned"] = {"order": N, "min_count": keep, "d": d, "val": l, "entries": e, "bytes": e * 3}
    print(ds, json.dumps(res, ensure_ascii=False))
    json.dump(res, open(D.parent / f"results/ngram_{ds}.json", "w"), ensure_ascii=False, indent=1)

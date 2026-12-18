"""Board benchmark. Flashes the model, then measures on the board:
  1) bit-exactness: edge-case settings and 500 samples, board output == PC integer reference
  2) the board's own validation loss on 400 random validation names (`l`): every probability == reference
  3) lowest free RAM (`m`) and replies to malformed input
  4) novelty, uniqueness, length and vowel harmony: board vs real validation names vs Kneser-Ney n-grams (full and pruned) vs unigram
  .venv/bin/python tools/bench.py <places|names>   -> results/bench_<dataset>.json"""
import sys, json, math, random, time, torch
import ui, export as E, ngram
from common import load, windows, LET

BACK, FRONT = set("aıou"), set("eiöü")


def harmony(w):
    v = [c for c in w if c in BACK | FRONT]
    return set(v) <= BACK or set(v) <= FRONT


def one_edit(w, tr):
    """Is w one deletion, insertion or substitution away from a training name?"""
    for i in range(len(w) + 1):
        a, b = w[:i], w[i:]
        edits = [a + c + b for c in LET] + ([a + b[1:]] + [a + c + b[1:] for c in LET] if b else [])
        if any(e != w and e in tr for e in edits): return True
    return False


def stats(names, tr, va):
    n = len(names)
    unseen = [x for x in names if x not in tr]
    r = lambda f: round(sum(map(f, names)) / n, 4)
    return {"n": n, "in_train": r(lambda x: x in tr), "only_in_val": r(lambda x: x in va and x not in tr),
            "new": r(lambda x: x not in tr and x not in va), "unique": round(len(set(names)) / n, 4),
            "mean_length": r(len), "vowel_harmony": r(harmony),
            "unseen_one_edit_from_train": round(sum(one_edit(x, tr) for x in unseen) / max(len(unseen), 1), 4)}


def main(ds):
    port, tag = ui.first_port(), ui.MODELS[ds]
    tr, va = load(ds, "train"), load(ds, "val")
    trs, vas = set(tr), set(va)
    out = {"model": tag}
    t0 = time.time()
    f = ui.flash(port, ds)
    assert f["ok"], f["log"]
    print("flashed", tag, f"{time.time() - t0:.0f}s", flush=True)

    # 1) bit-exactness on edge-case settings
    cfgs = [(10, t, s, "") for t in (1, 30, 70, 100, 150, 300) for s in (0, 4294967295)]
    cfgs += [(5, 100, 7, c) for c in "çğıiöşüab"] + [(3, 100, 3, "ğ" * 19), (3, 100, 3, "a" * 20), (3, 300, 5, "kara")]
    bad = []
    for c in cfgs:
        r = ui.generate(port, *c, True)
        if not r["match"]: bad.append([c, r["ref"], [x["name"] for x in r["names"]]])
    out["edge_cases"] = {"settings": len(cfgs), "mismatched": bad}
    print("edge cases", len(cfgs), "mismatched", len(bad), flush=True)

    # 1b) 500 samples at temperature 1: bit-exactness, novelty and speed
    samp, ms, miss = [], 0, 0
    for seed in range(1, 11):
        r = ui.generate(port, 50, 100, seed, "", True)
        miss += not r["match"]
        samp += [x["name"] for x in r["names"]]; ms += sum(x["ms"] for x in r["names"])
    chars = sum(len(x) + 1 for x in samp)
    out["samples_500"] = {"mismatched_commands": miss, "ms_per_char": round(ms / chars, 2), "ms_per_name": round(ms / len(samp), 1)}
    print("500 samples", out["samples_500"], flush=True)

    # 2) the board's validation loss: (target weight, sum) == reference in every window
    p = E.load_q(tag)
    vs = random.Random(0).sample(va, 400)  # shortcut: scores 400 validation names (~4 min); the full set takes ~25 min
    X, Y = windows(vs, 8)
    KS, VS = E.calibrate(p, torch.tensor(X))
    e = E.lut_probs(E.logits(p, torch.tensor(X), KS, VS), 16)
    ref = list(zip(e[torch.arange(len(Y)), torch.tensor(Y)].tolist(), e.sum(-1).tolist()))
    got = []
    for i, w in enumerate(vs):
        line = ui.board.cmd(port, "l " + w, b"\n", 10).strip()
        got += [tuple(map(int, x.split("/"))) for x in line.split()]
        if i % 100 == 0: print(" l", i, "/", len(vs), flush=True)
    assert len(got) == len(ref), (len(got), len(ref))
    nll = lambda pr: -sum(math.log(max(a, 1) / b) for a, b in pr) / len(pr)
    out["board_val_loss"] = {"names": len(vs), "windows": len(ref), "mismatched_windows": sum(a != b for a, b in zip(got, ref)),
                             "board": round(nll(got), 4), "reference": round(nll(ref), 4),
                             "zero_prob": sum(a == 0 for a, _ in got),
                             "float": json.load(open(E.ROOT / "results" / f"{tag}.json"))["float"]}
    print("board validation loss", out["board_val_loss"], flush=True)

    # 3) stack high-water mark and malformed input
    out["min_free_ram"] = int(ui.board.cmd(port, "m", b"\n", 3).strip())
    out["malformed_input"] = {c: ui.board.cmd(port, c, b"\n", 3).strip() for c in ("g 1 100 1 x", "l q", "z", "gx", "g 1 100 1 " + "a" * 21, "l " + "a" * 70)}
    assert all(v.startswith("err") for v in out["malformed_input"].values()), out["malformed_input"]
    print("min free RAM", out["min_free_ram"], out["malformed_input"], flush=True)
    ui.board.close()

    # 4) comparison on the same number of samples
    ng = json.load(open(E.ROOT / "results" / f"ngram_{ds}.json"))
    rng = random.Random(0)
    best = min((v["val"], k) for k, v in ng.items() if k.startswith("kn_") and k != "kn_pruned")[1]
    full = ngram.kn_sample(ngram.kn(tr, int(best[3])), ng[best]["d"], len(samp), rng)
    pr = ng["kn_pruned"]
    small = ngram.kn_sample(ngram.kn(tr, pr["order"], pr["min_count"]), pr["d"], len(samp), rng)
    uni = ngram.sample(ngram.counts(tr, 0), 0, 1, len(samp), rng)
    out["comparison"] = {"board_transformer": stats(samp, trs, vas), "real_val": stats(va, trs, vas),
                         best: stats(full, trs, vas), "kn_pruned": stats(small, trs, vas), "unigram": stats(uni, trs, vas)}
    out["samples"] = {"board_transformer": samp, best: full, "kn_pruned": small}
    out["examples"] = {"new": [x for x in samp if x not in trs and x not in vas][:30],
                       "only_in_val": [x for x in samp if x in vas and x not in trs][:30]}
    for k, v in out["comparison"].items(): print(f"{k:18}", v)
    json.dump(out, open(E.ROOT / "results" / f"bench_{ds}.json", "w"), ensure_ascii=False, indent=1)
    assert not bad and not miss and out["board_val_loss"]["mismatched_windows"] == 0


if __name__ == "__main__":
    main(sys.argv[1])

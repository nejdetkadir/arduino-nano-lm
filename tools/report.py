"""Prints results/*.json as markdown tables."""
import json, glob, pathlib
R = pathlib.Path(__file__).resolve().parent.parent / "results"
for ds in ("places", "names"):
    ng = json.load(open(R / f"ngram_{ds}.json"))
    print(f"\n### {ds}: n-gram bigram/trigram/4-gram = {ng['2gram']['val']} / {ng['3gram']['val']} / {ng['4gram']['val']}\n")
    print("| ctx | cfg | emb | params | flash int8 B | flash int4 B | float | int8 pow2 | int8 row | int4 row pow2 | QAT int8 | QAT int4 | float vs trigram |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(str(R / f"{ds}_c*.json"))):
        r = json.load(open(f)); _, c, cfg, t = r["tag"].split("_"); p = r["params"]; g = lambda k: f"{r[k]:.4f}"
        print(f"| {c[1:]} | {cfg} | {t} | {p} | {p} | {p // 2} | {g('float')} | {g('int8_pow2')} | {g('int8_row')} | {g('int4_row_pow2')} | {g('qat_int8_pow2')} | {g('qat_int4_row_pow2')} | {r['float'] - ng['3gram']['val']:+.3f} |")

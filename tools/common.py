"""Shared vocabulary (0 = end/pad, 1..29 = letters), data loading and context windows."""
import pathlib
D = pathlib.Path(__file__).resolve().parent.parent / "data"
LET = "abcçdefgğhıijklmnoöprsştuüvyz"
V = len(LET) + 1
enc = {c: i + 1 for i, c in enumerate(LET)}

def load(ds, split):
    return (D / f"{ds}_{split}.txt").read_text().split()

def windows(names, ctx):
    """Every (previous ctx tokens, next token) pair; left-padded with 0, ending with the 0 end token."""
    X, Y = [], []
    for n in names:
        s = [0] * ctx + [enc[c] for c in n] + [0]
        for i in range(ctx, len(s)):
            X.append(s[i - ctx:i]); Y.append(s[i])
    return X, Y

def dec(ids): return "".join(LET[i - 1] for i in ids if i)

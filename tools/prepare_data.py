"""GeoNames populated places (class P) and TurkishNameBase first names -> data/{places,names}_{train,val}.txt (90/10 split, seed 1).

Expects data/raw/TR.zip and, for names, data/raw/TR_{Man,Woman}_Name.csv. See the README for download links."""
import csv, io, random, zipfile, pathlib
D = pathlib.Path(__file__).resolve().parent.parent / "data"
AL = set("abcçdefgğhıijklmnoöprsştuüvyz")  # the 29 letters of the Turkish alphabet

def low(s): return s.replace('İ', 'i').replace('I', 'ı').lower()
assert low("İSTANBUL") == "istanbul" and low("IĞDIR") == "ığdır"

def ok(n): return 2 <= len(n) <= 15 and all(c in AL for c in n)

def places():
    z = zipfile.ZipFile(D / "raw/TR.zip")
    out = set()
    for line in io.TextIOWrapper(z.open("TR.txt"), encoding="utf-8"):
        f = line.split("\t")
        if f[6] == "P" and ok(n := low(f[1]).strip()): out.add(n)
    return out

def names():
    out = set()
    for fn in ("TR_Man_Name.csv", "TR_Woman_Name.csv"):
        for r in csv.DictReader(open(D / "raw" / fn, encoding="utf-8-sig")):
            if int(r["Frequency"]) >= 20 and ok(n := low(r["Name"]).strip()): out.add(n)
    return out

sets = [("places", places())]
if (D / "raw/TR_Man_Name.csv").exists(): sets.append(("names", names()))
for name, s in sets:
    s = sorted(s); random.Random(1).shuffle(s); k = int(.9 * len(s))
    (D / f"{name}_train.txt").write_text("\n".join(s[:k]) + "\n")
    (D / f"{name}_val.txt").write_text("\n".join(s[k:]) + "\n")
    print(name, len(s), "train", k, "val", len(s) - k)

"""Bundle result files into page/data.json.

usage: build_page.py notes.json RUN [RUN ...] [--sweep SWEEP [SWEEP ...]]
  RUN   = results.json[::Label[::kind]]   kind is 'main' (default) or 'early'
  SWEEP = distance-sweep files written by  python -m manifold_steering.run --sweep
"""
import json, sys, datetime, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

args = sys.argv[1:]
sweeps = []
if "--sweep" in args:
    k = args.index("--sweep"); sweeps = args[k + 1:]; args = args[:k]
notes = json.load(open(args[0]))
runs = []
for spec in args[1:]:
    parts = spec.split("::")
    r = json.load(open(parts[0]))
    if len(parts) > 1 and parts[1]:
        r["model"] = parts[1]
    r["kind"] = parts[2] if len(parts) > 2 else "main"
    for t in r["tasks"]:
        t.setdefault("n_layers", r["n_layers"])
    runs.append(r)


for r in runs:                                   # a layer scan belongs to the model, not to the block chosen
    for t in r["tasks"]:
        if not t.get("layer_scan"):
            for q in runs:
                if q is not r and q.get("seed") == r.get("seed"):
                    for u in q["tasks"]:
                        if u["task"] == t["task"] and u.get("layer_scan"):
                            t["layer_scan"] = u["layer_scan"]


def c60():
    """Geometry of the sphere task for the interactive figure."""
    from manifold_steering.toy import icosahedral
    ico = icosahedral()
    mul, s1, s2, moves = ico["mul"], ico["s1"], ico["s2"], ico["moves"]
    gens = [s1, moves[4], s2]                                   # s1, its inverse (s1^4), s2
    word, q = {0: []}, [0]
    while q:                                                    # shortest generator word of every element
        g = q.pop(0)
        for gi, s in enumerate(gens):
            h = int(mul[g, s])
            if h not in word:
                word[h] = word[g] + [gi]; q.append(h)
    pent, seen = [], set()
    for g in range(60):
        if g in seen:
            continue
        cyc, cur = [], g
        for _ in range(5):
            cyc.append(int(cur)); seen.add(int(cur)); cur = int(mul[cur, s1])
        pent.append(cyc)
    return {"verts": np.round(ico["verts"], 4).tolist(), "names": list(ico["names"]),
            "edges": [[int(i), int(j)] for i, j in zip(*np.where(np.triu(ico["adj"], 1)))],
            "pent": pent, "gens": [mul[:, s].tolist() for s in gens], "words": [word[int(m)] for m in moves],
            "labels": ["stay", "s₁", "s₁²", "s₁³", "s₁⁴", "s₂", "s₁ s₂", "s₁² s₂", "s₁³ s₂", "s₁⁴ s₂", "s₂ s₁", "s₂ s₁⁴"]}


out = {"generated": datetime.date.today().isoformat(), "runs": runs, "sweep": [json.load(open(f)) for f in sweeps],
       "c60": c60(), **notes}
os.makedirs("page", exist_ok=True)
json.dump(out, open("page/data.json", "w"), separators=(",", ":"), ensure_ascii=False)
print("page/data.json", round(os.path.getsize("page/data.json") / 1e6, 2), "MB",
      [(r["model"], r["kind"], r.get("seed"), len(r["tasks"])) for r in runs], "sweeps:", len(out["sweep"]))

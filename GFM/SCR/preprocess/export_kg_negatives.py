"""Write the 50 keyed filtered negatives that ``kg_eval.py`` scores per test query to ``raw/test_negatives.tsv``,
so other models (MOTIF, ULTRA) compute Kendall-τ on exactly the same candidates.

Row: head, relation, tail, direction, then the 50 negative entity names. ``tail`` = candidates replace the tail
(score (head, relation, ?)); ``head`` = candidates replace the head (score (?, relation, tail)). The scored list is the
true entity followed by the 50 negatives, in this order (``cand_scores[:, 0|1, :]`` in SCR's scores.npz).

Same draw as kg_eval: entities = sorted names over train/valid/test (or ``candidates.txt`` if present); filter = train_queries + valid + test
(+ filter_extra); seed = sha256("50|direction|h|r|t"). The export aborts if the variants' files differ.
"""

import argparse
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kg_eval import read_named  # noqa: E402

KG = os.path.join(os.path.dirname(HERE), "kg-datasets", "FoundationNodeKG")


def negatives_for(raw, k):
    split = {s: read_named(os.path.join(raw, f"{s}.txt")) for s in ("train", "train_queries", "valid", "test")}
    extra = os.path.join(raw, "filter_extra.txt")
    known = split["train_queries"] + split["valid"] + split["test"] + (read_named(extra) if os.path.exists(extra)
                                                                       else [])
    cand = os.path.join(raw, "candidates.txt")
    if os.path.exists(cand):
        with open(cand, encoding="utf-8") as f:
            entities = sorted(line.rstrip("\n") for line in f if line.strip())
    else:
        entities = sorted({e for s in ("train", "valid", "test") for h, _, t in split[s] for e in (h, t)})
    tails, heads = {}, {}
    for h, r, t in known:
        tails.setdefault((h, r), set()).add(t)
        heads.setdefault((t, r), set()).add(h)
    rows = []
    for h, r, t in split["test"]:
        for direction, banned, name in ((0, tails[(h, r)], "tail"), (1, heads[(t, r)], "head")):
            seed = int.from_bytes(hashlib.sha256(f"{k}|{direction}|{h}|{r}|{t}".encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            picked = []
            while len(picked) < k:
                for e in rng.choice(entities, size=k * 2, replace=False):
                    e = str(e)
                    if e in banned or e in picked:
                        continue
                    picked.append(e)
                    if len(picked) == k:
                        break
            rows.append("\t".join([h, r, t, name] + picked) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["NELL_v1", "NELL_v2", "NELL_v3"])
    ap.add_argument("--num-negatives", type=int, default=50)
    ap.add_argument("--kg-root", default=KG)
    args = ap.parse_args()
    ref = None
    for ds in args.datasets:
        raw = os.path.join(args.kg_root, ds, "raw")
        rows = negatives_for(raw, args.num_negatives)
        ref = ref or rows
        assert rows == ref, f"{ds}: negatives differ from {args.datasets[0]}"
        with open(os.path.join(raw, "test_negatives.tsv"), "w", encoding="utf-8") as f:
            f.writelines(rows)
        print(f"  {ds}: {len(rows)} rows ({len(rows) // 2} test queries x 2 directions)")
    print("identical across variants")


if __name__ == "__main__":
    main()

"""Export NELL-995 (original arm, v1-v3) for SCR's KG-completion pipeline (kg_eval / kg_finetune).

Source: ``--src`` with NELL-995's ``facts.txt, train.txt, valid.txt, test.txt`` (official split). The message graph of v1 is
facts + train. Variants delete direct athlete edges that the athlete's team already implies:

    v1  original
    v2  drop (athlete, athleteplayssport, s)     when athlete -> athleteplaysforteam -> teamplayssport gives exactly {s}
    v3  drop (athlete, athleteplaysinleague, l)  when the team path (teamplaysinleague) gives exactly {l}, and
        drop (athlete, athletehomestadium, x)    when the team path (teamhomestadium) gives exactly {x}

Rebuild rule: an athlete without a direct edge of the relation inherits its team's value when that value is unique.
Every variant has the same closure under this rule and the same minimal form (v2 for sport, v3 for league/stadium);
the export aborts otherwise. Valid and test are the official files, unchanged.

Files per variant (``FoundationNodeKG/NELL_<v>/raw``):
    train.txt          the variant's message graph
    train_queries.txt  official train.txt (fine-tuning supervision, identical for every variant)
    filter_extra.txt   official facts.txt, so filtered ranking excludes every known v1 triple on every variant
    valid.txt, test.txt
"""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SCR_ROOT = os.path.dirname(HERE)
TEAM = "concept:athleteplaysforteam"
RULES = {  # athlete relation -> team relation it is implied by
    "concept:athleteplayssport": "concept:teamplayssport",
    "concept:athleteplaysinleague": "concept:teamplaysinleague",
    "concept:athletehomestadium": "concept:teamhomestadium",
}
DROPS = {"v1": (), "v2": ("concept:athleteplayssport",),
         "v3": ("concept:athleteplaysinleague", "concept:athletehomestadium")}


def read(path):
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]


def index(triples, rel):
    out = defaultdict(set)
    for h, r, t in triples:
        if r == rel:
            out[h].add(t)
    return out


def via_team(triples, rel):
    teams, team_value = index(triples, TEAM), index(triples, RULES[rel])
    return {a: set().union(*(team_value.get(x, set()) for x in ts)) for a, ts in teams.items()}


def implied(triples, rel):
    """Direct edges of ``rel`` that the team path reproduces exactly."""
    direct, derived = index(triples, rel), via_team(triples, rel)
    return {(a, rel, x) for a, xs in direct.items() for x in xs if xs == {x} and derived.get(a) == {x}}


def closure(triples):
    out = set(triples)
    for rel in RULES:
        direct, derived = index(triples, rel), via_team(triples, rel)
        out |= {(a, rel, next(iter(xs))) for a, xs in derived.items() if len(xs) == 1 and a not in direct}
    return out


def minimal(triples):
    drop = set()
    for rel in RULES:
        drop |= implied(triples, rel)
    return set(triples) - drop


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="NELL-995 directory (facts.txt, train.txt, valid.txt, test.txt)")
    ap.add_argument("--out-root", default=os.path.join(SCR_ROOT, "kg-datasets", "FoundationNodeKG"))
    args = ap.parse_args()

    split = {s: read(os.path.join(args.src, f"{s}.txt")) for s in ("facts", "train", "valid", "test")}
    base = split["facts"] + split["train"]
    assert len(set(base)) == len(base), "duplicate triples in facts + train"
    held = set(split["valid"]) | set(split["test"])
    assert not held & set(base), "a valid/test triple is in the message graph"

    graphs, removed = {}, {}
    for v, rels in DROPS.items():
        drop = set()
        for rel in rels:
            drop |= implied(base, rel)
        graphs[v] = [x for x in base if x not in drop]
        removed[v] = Counter(r.split(":")[1] for _, r, _ in drop)

    ref_closure, ref_min = closure(base), minimal(base)
    for v, g in graphs.items():
        assert closure(g) == ref_closure, f"{v}: closure differs from v1"
        assert minimal(g) == ref_min, f"{v}: minimal form differs from v1"
    query_heads = {(h, r) for h, r, _ in held}
    for v in graphs:
        gone = set(base) - set(graphs[v])
        assert not {(h, r) for h, r, _ in gone} & query_heads, f"{v}: deleted an edge of a held-out query head"
    hashes = {v: hashlib.sha256("".join("\t".join(x) + "\n" for x in sorted(g)).encode()).hexdigest()
              for v, g in graphs.items()}
    assert len(set(hashes.values())) == len(hashes), "variants are not physically different"

    for v, g in graphs.items():
        raw = os.path.join(args.out_root, f"NELL_{v}", "raw")
        if os.path.isdir(os.path.dirname(raw)):
            shutil.rmtree(os.path.dirname(raw))
        os.makedirs(raw)
        for name, rows in (("train", g), ("train_queries", split["train"]), ("filter_extra", split["facts"]),
                           ("valid", split["valid"]), ("test", split["test"])):
            with open(os.path.join(raw, f"{name}.txt"), "w", encoding="utf-8") as f:
                f.writelines("\t".join(x) + "\n" for x in rows)
        meta = dict(variant=v, arm="original", source=args.src, num_graph_facts=len(g),
                    removed=dict(removed[v]), num_train_queries=len(split["train"]),
                    num_valid=len(split["valid"]), num_test=len(split["test"]),
                    num_entities=len({e for h, _, t in g + split["valid"] + split["test"] for e in (h, t)}),
                    num_relations=len({r for _, r, _ in g}), graph_sha256=hashes[v])
        with open(os.path.join(raw, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  NELL_{v}: {len(g)} facts, removed {dict(removed[v])}")
    print("closure and minimal form identical across variants; valid/test unchanged")


if __name__ == "__main__":
    main()

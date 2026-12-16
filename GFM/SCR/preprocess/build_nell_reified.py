"""Export reified NELL-995 (v1-v3) for SCR's KG-completion pipeline, the full-reification counterpart of
build_nell.py (as ogbn-mag's reified family is to the released graph).

Every fact (h, r, t) of the message graph (official facts + train) becomes a fact node n with two edges

    h -has_<r>-> n -<r>_of-> t

except the supervision targets: the official train triples of the 12 query relations stay direct (h, r, t) edges, so
every query relation is present in the graph and a query (h, r, ?) can be asked (as DBLP / IMDb keep their target
relation direct). Targets are identical in every variant.

Variants drop fact NODES (with both edges) instead of edges, using exactly the rule of build_nell.py:

    v1  every fact node
    v2  drop the athleteplayssport fact nodes that athlete -> team -> teamplayssport reproduces
    v3  drop the athleteplaysinleague / athletehomestadium fact nodes that the team path reproduces

Rule-implied triples that are direct targets stay (they are supervision, not context). Every variant decodes back to
facts + train minus its dropped fact nodes, and has the same closure and minimal form as v1 (asserted).

Files per variant (``FoundationNodeKG/NELL_R_<v>/raw``):
    train.txt          message graph: fact-node edges + direct targets
    train_queries.txt  the direct targets (fine-tuning supervision)
    filter_extra.txt   the other facts of the query relations, so the filter equals the original NELL's
    candidates.txt     the 74,536 original entities; ranking and negatives never use fact nodes
    valid.txt, test.txt, test_negatives.tsv   copied from NELL_v1 when present (export_kg_negatives.py), identical to NELL_v*
"""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter

from build_nell import DROPS, closure, implied, minimal, read

HERE = os.path.dirname(os.path.abspath(__file__))
KG = os.path.join(os.path.dirname(HERE), "kg-datasets", "FoundationNodeKG")


def fact_node(h, r, t):
    return "fact_" + hashlib.sha1(f"{h}\t{r}\t{t}".encode()).hexdigest()[:12]


def has_rel(r):
    return f"concept:has_{r.split(':', 1)[1]}"


def of_rel(r):
    return f"concept:{r.split(':', 1)[1]}_of"


def reify(triples):
    out = []
    for h, r, t in triples:
        n = fact_node(h, r, t)
        out += [(h, has_rel(r), n), (n, of_rel(r), t)]
    return out


def decode(graph, query_rels):
    head, tail, direct = {}, {}, []
    for h, r, t in graph:
        if r in query_rels:
            direct.append((h, r, t))
        elif t.startswith("fact_"):
            assert t not in head, f"{t} has two head edges"
            head[t] = (h, "concept:" + r.split(":has_", 1)[1])
        else:
            assert h not in tail, f"{h} has two tail edges"
            tail[h] = (r.rsplit("_of", 1)[0], t)
    assert head.keys() == tail.keys(), "a fact node is missing one of its two edges"
    out = []
    for n, (h, r) in head.items():
        r2, t = tail[n]
        assert r2 == r and fact_node(h, r, t) == n, f"{n}: inconsistent fact node"
        out.append((h, r, t))
    return set(out) | set(direct)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="NELL-995 directory (facts.txt, train.txt, valid.txt, test.txt)")
    ap.add_argument("--out-root", default=KG)
    args = ap.parse_args()

    split = {s: read(os.path.join(args.src, f"{s}.txt")) for s in ("facts", "train", "valid", "test")}
    base = split["facts"] + split["train"]
    query_rels = {r for _, r, _ in split["test"] + split["valid"]}
    targets = [x for x in split["train"] if x[1] in query_rels]
    target_set = set(targets)
    context = [x for x in base if x not in target_set]
    entities = sorted({e for h, _, t in base + split["valid"] + split["test"] for e in (h, t)})
    assert not any(e.startswith("fact_") for e in entities)
    assert {r for _, r, _ in targets} == query_rels, "a query relation has no direct target edge"
    held = set(split["valid"]) | set(split["test"])
    assert not held & set(base)

    ref_closure, ref_min = closure(base), minimal(base)
    graphs, report, hashes = {}, {}, {}
    for v, rels in DROPS.items():
        rule = set()
        for rel in rels:
            rule |= implied(base, rel)
        drop = rule - target_set
        graph = targets + reify([x for x in context if x not in drop])
        sem = decode(graph, query_rels)
        assert sem == set(base) - drop, f"{v}: graph does not decode to facts + train minus the dropped facts"
        assert closure(sem) == ref_closure and minimal(sem) == ref_min, f"{v}: closure / minimal form differs"
        assert not held & sem
        graphs[v] = graph
        report[v] = dict(dropped_fact_nodes=dict(Counter(r.split(":")[1] for _, r, _ in drop)),
                         rule_implied_kept_as_targets=dict(Counter(r.split(":")[1] for _, r, _ in rule & target_set)))
        hashes[v] = hashlib.sha256("".join("\t".join(x) + "\n" for x in sorted(graph)).encode()).hexdigest()
    assert len(set(hashes.values())) == len(hashes), "variants are not physically different"

    filter_extra = [x for x in base if x[1] in query_rels and x not in target_set]
    negatives = os.path.join(args.out_root, "NELL_v1", "raw", "test_negatives.tsv")
    for v, g in graphs.items():
        raw = os.path.join(args.out_root, f"NELL_R_{v}", "raw")
        if os.path.isdir(os.path.dirname(raw)):
            shutil.rmtree(os.path.dirname(raw))
        os.makedirs(raw)
        for name, rows in (("train", g), ("train_queries", targets), ("filter_extra", filter_extra),
                           ("valid", split["valid"]), ("test", split["test"])):
            with open(os.path.join(raw, f"{name}.txt"), "w", encoding="utf-8") as f:
                f.writelines("\t".join(x) + "\n" for x in rows)
        with open(os.path.join(raw, "candidates.txt"), "w", encoding="utf-8") as f:
            f.writelines(e + "\n" for e in entities)
        if os.path.exists(negatives):
            shutil.copy(negatives, os.path.join(raw, "test_negatives.tsv"))
        n_fact = sum(1 for _, r, _ in g if r.startswith("concept:has_"))
        meta = dict(variant=v, arm="reified", source=args.src, num_entities=len(entities), num_fact_nodes=n_fact,
                    num_nodes=len(entities) + n_fact, num_edges=len(g), num_direct_targets=len(targets),
                    num_relations=len({r for _, r, _ in g}), num_filter_extra=len(filter_extra),
                    num_valid=len(split["valid"]), num_test=len(split["test"]), graph_sha256=hashes[v], **report[v])
        with open(os.path.join(raw, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  NELL_R_{v}: {meta['num_nodes']} nodes ({n_fact} fact nodes), {len(g)} edges, "
              f"{meta['num_relations']} relations; dropped {report[v]['dropped_fact_nodes']}; "
              f"rule-implied kept as targets {report[v]['rule_implied_kept_as_targets']}")
    print("every variant decodes to facts + train minus its dropped fact nodes; closure and minimal form identical")


if __name__ == "__main__":
    main()

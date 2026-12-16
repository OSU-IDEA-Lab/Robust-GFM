"""Export the Invariant arm (compiled semantic program) of NELL-995, reified NELL-995 and reified ACM for SCR.

Each physical variant is read from its own ``raw/`` folder and compiled on its own; the export aborts unless every
variant compiles to byte-identical files. Supervision, queries, filter, candidates and negatives are copied unchanged.

    NELL_inv_<v>     minimal form of NELL_<v>'s graph: every athlete sport / league / stadium edge that the
                     athlete -> team path reproduces is removed (the rule of build_nell.py). Removing, not
                     adding, keeps held-out answers out of the graph (the closure would write some test answers as
                     edges); as CMPNN's WN18RR program, the derivable edges are context, the path carries them.
    NELL_R_inv_<v>   NELL_R_<v> decoded to facts, the same minimal form, re-reified. The direct supervision targets
                     stay direct and are never removed, as in every physical variant.
    ACM_R_inv_<v>    ACM_R_<v> with the paper -> area map recovered from the variant's own placement, and Area then
                     written in all three placements (AreaAssign, Authorship, TermAssign), the union of the variants'
                     placements, as the DBLP compiled program carries Paper-, Venue- and Author-Area. Area comes from
                     the HGB paper labels, not from the paper-subject target, so no placement is label-derived.

Files are written in sorted (h, r, t) order so that SCR assigns the same ids on every variant.
"""

import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict

from build_acm_reified import decode as acm_decode
from build_nell import minimal
from build_nell_reified import decode as nell_decode
from build_nell_reified import reify

HERE = os.path.dirname(os.path.abspath(__file__))
KG = os.path.join(os.path.dirname(HERE), "kg-datasets", "FoundationNodeKG")
VARIANTS = ("v1", "v2", "v3")
COPIED = {
    "NELL_": ("train_queries.txt", "filter_extra.txt", "valid.txt", "test.txt", "test_negatives.tsv"),
    "NELL_R_": ("train_queries.txt", "filter_extra.txt", "valid.txt", "test.txt", "test_negatives.tsv",
                "candidates.txt"),
    "ACM_R_": ("valid.txt", "test.txt", "candidates.txt", "split.npz"),
}


def read(path):
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]


def compile_nell(raw):
    return sorted(minimal(read(os.path.join(raw, "train.txt"))))


def compile_nell_r(raw):
    targets = set(read(os.path.join(raw, "train_queries.txt")))
    query_rels = {r for _, r, _ in targets}
    sem = nell_decode(read(os.path.join(raw, "train.txt")), query_rels)
    assert targets <= sem, "a direct target is missing from the graph"
    return sorted(targets | set(reify(sorted(minimal(sem) - targets))))


def compile_acm_r(raw):
    graph = read(os.path.join(raw, "train.txt"))
    area, _, _, _ = acm_decode(graph)
    assert all(len(x) == 1 for x in area.values()), "a paper decodes to several areas"
    area = {p: next(iter(x)) for p, x in area.items()}
    placement = {"paper_to_areaassign", "areaassign_to_area", "authorship_to_area", "termassign_to_area"}
    shared = [x for x in graph if x[1] not in placement]
    out = set(shared)
    for h, r, t in shared:
        if r == "authorship_to_paper":
            out.add((h, "authorship_to_area", area[t]))
        elif r == "paper_to_termassign":
            out.add((t, "termassign_to_area", area[h]))
    for p, x in area.items():
        out |= {(p, "paper_to_areaassign", f"aa{p[1:]}"), (f"aa{p[1:]}", "areaassign_to_area", x)}
    return sorted(out)


COMPILERS = {"NELL_": compile_nell, "NELL_R_": compile_nell_r, "ACM_R_": compile_acm_r}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kg", default=KG)
    ap.add_argument("--families", nargs="+", default=list(COMPILERS))
    args = ap.parse_args()

    for prefix in args.families:
        programs, physical = {}, {}
        for v in VARIANTS:
            raw = os.path.join(args.kg, f"{prefix}{v}", "raw")
            with open(os.path.join(raw, "train.txt"), "rb") as f:
                physical[v] = hashlib.sha256(f.read()).hexdigest()
            programs[v] = COMPILERS[prefix](raw)
        assert len(set(physical.values())) == len(VARIANTS), f"{prefix}: physical variants are not different"
        sem = {v: hashlib.sha256("".join("\t".join(x) + "\n" for x in g).encode()).hexdigest()
               for v, g in programs.items()}
        assert len(set(sem.values())) == 1, f"{prefix}: compiled programs differ {sem}"
        for v in VARIANTS:
            src = os.path.join(args.kg, f"{prefix}{v}", "raw")
            out = os.path.join(args.kg, f"{prefix}inv_{v}")
            if os.path.isdir(out):
                shutil.rmtree(out)
            raw = os.path.join(out, "raw")
            os.makedirs(raw)
            with open(os.path.join(raw, "train.txt"), "w", encoding="utf-8") as f:
                f.writelines("\t".join(x) + "\n" for x in programs[v])
            for name in COPIED[prefix]:
                if os.path.exists(os.path.join(src, name)):
                    shutil.copy(os.path.join(src, name), os.path.join(raw, name))
            copied = {name: hashlib.sha256(open(os.path.join(raw, name), "rb").read()).hexdigest()
                      for name in COPIED[prefix] if os.path.exists(os.path.join(raw, name))}
            counts = defaultdict(int)
            for _, r, _ in programs[v]:
                counts[r] += 1
            meta = dict(variant=f"inv_{v}", arm="invariant", compiled_from=f"{prefix}{v}",
                        physical_sha256=physical[v], semantic_sha256=sem[v], copied_sha256=copied,
                        num_edges=len(programs[v]), num_nodes=len({e for h, _, t in programs[v] for e in (h, t)}),
                        num_relations=len(counts))
            if prefix == "ACM_R_":
                meta["relation_counts"] = dict(counts)
            with open(os.path.join(raw, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
        first = os.path.join(args.kg, f"{prefix}inv_v1", "raw")
        for v in VARIANTS[1:]:
            for name in os.listdir(first):
                if name == "meta.json":
                    continue
                a = open(os.path.join(first, name), "rb").read()
                b = open(os.path.join(args.kg, f"{prefix}inv_{v}", "raw", name), "rb").read()
                assert a == b, f"{prefix}inv_{v}/{name} differs from inv_v1"
        print(f"  {prefix}inv_v1..v3: {len(programs['v1'])} edges, semantic {sem['v1'][:12]}; every file identical")


if __name__ == "__main__":
    main()

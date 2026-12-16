"""Export the DBLP paper-venue Invariant arm as KG triples for SCR.

Each variant v1-v3 (Area attached to Paper / Venue / Author) is built and compiled with the functions of
``GNN/models/RGCN/preprocess_DBLP_rgcn_structural.py`` (the RGCN / CMPNN invariant pipeline), ``--mapping-scope train``:

    DBLP_LP_inv_<v>      the semantic program compiled from physical <v>; must be identical for v1-v3
    DBLP_LP_matched_<v>  physical <v> itself, on the same node universe / splits (matched Original arm)

The compile keeps the shared author / term / train-venue edges and, for every training paper, recovers its
area through the variant's own context (P-Area, P-Venue-Area or P-Author-Area, filtered by the training-only
block certificate) and emits Paper-Area, Venue-Area and Author-Area messages for that paper's block.
Papers whose authors disagree on the area are dropped by the guide (13,462 of 14,328 papers remain), so the
splits are the shared DBLP split archive restricted to that universe.

Layout and naming match ``build_dblp_lp.py`` (local per-type ids ``p<i>``, ``c<j>``; 19 negatives per
held-out paper, so every query is a 20-way venue ranking). The export aborts unless physical hashes differ,
semantic and supervision hashes match, and no held-out paper-venue pair is in any graph.
"""

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SCR_ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(SCR_ROOT))
sys.path.insert(0, os.path.join(REPO, "GNN", "models", "RGCN"))
sys.path.insert(0, os.path.join(REPO, "GNN", "common"))

import preprocess_DBLP_rgcn_structural as G  # noqa: E402
from inv_rgcn.data import ConditionalGraphData  # noqa: E402

PREFIX = {"author": "a", "paper": "p", "term": "t", "conference": "c", "area": "r"}
FORWARD = {
    "paper_to_author": "paper_has_author",
    "paper_to_term": "paper_has_term",
    "paper_to_area": "paper_in_area",
    "conference_to_area": "venue_in_area",
    "author_to_area": "author_in_area",
    "paper_to_conference": "published_in",
}


def to_facts(edges, name):
    for rel, pairs in edges.items():
        head, tail = rel.split("_to_")
        assert {(v, u) for u, v in pairs} == edges.get(f"{tail}_to_{head}", set()), f"{rel} not closed under inverse"
    graph = [(name(h), FORWARD[r], name(t)) for r in FORWARD if r != "paper_to_conference"
             for h, t in sorted(edges.get(r, ()))]
    venue = [(name(h), "published_in", name(t)) for h, t in sorted(edges["paper_to_conference"])]
    return graph + venue


def write(out, facts, splits, local, meta):
    if os.path.isdir(out):
        shutil.rmtree(out)
    raw = os.path.join(out, "raw")
    os.makedirs(raw)
    files = {"train": facts,
             "valid": [(f"p{local(p)}", "published_in", f"c{local(c)}") for p, c in splits["val_pos"].tolist()],
             "test": [(f"p{local(p)}", "published_in", f"c{local(c)}") for p, c in splits["test_pos"].tolist()]}
    for fname, lines in files.items():
        with open(os.path.join(raw, f"{fname}.txt"), "w") as f:
            f.writelines(f"{h}\t{r}\t{t}\n" for h, r, t in lines)
    neg = {k: np.array([[local(p), local(c)] for p, c in splits[k].tolist()], dtype=np.int64)
           for k in ("val_neg", "test_neg")}
    np.savez(os.path.join(raw, "negatives.npz"), **neg)
    counts = defaultdict(int)
    for _, r, _ in facts:
        counts[r] += 1
    meta.update(relation_counts=dict(counts), num_graph_facts=len(facts),
                num_valid=len(files["valid"]), num_test=len(files["test"]), candidates_per_query=20)
    with open(os.path.join(raw, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  {os.path.basename(out)}: {len(facts)} facts {dict(counts)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.path.join(SCR_ROOT, "kg-datasets", "FoundationNodeKG"))
    ap.add_argument("--raw-dir", required=True, help="raw DBLP tables (author_label.txt, paper_author.txt, ...)")
    ap.add_argument("--shared-npz", required=True, help="DBLP_pc_shared_splits.npz, the split shared with the GNNs")
    ap.add_argument("--variants", nargs="+", default=["v1", "v2", "v3"])
    args = ap.parse_args()

    al, pa, pc, pt = G.read_tables(args.raw_dir)
    raw_splits, subset = G.load_or_create_splits(args.shared_npz, pc, G.SEED, 19)
    al, pa, pc, pt = G.filter_tables(al, pa, pc, pt, subset, 0)
    pr = G.paper_area(al, pa)
    keep = set(pr["paper_id"])
    pa, pc, pt = (df[df["paper_id"].isin(keep)] for df in (pa, pc, pt))
    ids, maps, offsets, node_type = G.make_maps(pa, pc, pt, pr)
    splits = G.remap_splits(raw_splits, maps)
    base = G.build_base_edges(pa, pt, splits["train_pos"], maps)
    inverse_p = {g: r for r, g in maps["paper"].items()}
    support = {inverse_p[int(g)] for g in splits["train_pos"][:, 0].tolist()}
    cert = G.build_area_certificate(pa, pc, pr, maps, support)
    support_global = {maps["paper"][p] for p in support}
    pair_filter = G.build_paper_area_pair_filter(cert)

    type_names = list(PREFIX)
    def name(n):  # noqa: E306
        t = type_names[int(node_type[n])]
        return f"{PREFIX[t]}{int(n) - offsets[t]}"
    def local(n):  # noqa: E306
        return int(n) - offsets[type_names[int(node_type[n])]]

    held_out = {(int(p), int(c)) for k in ("val_pos", "test_pos") for p, c in splits[k].tolist()}
    for k in ("val", "test"):
        per_paper = np.bincount(splits[f"{k}_neg"][:, 0].numpy(), minlength=len(node_type))
        assert set(per_paper[splits[f"{k}_pos"][:, 0].numpy()]) == {19}, f"{k} is not a 20-way ranking"

    hashes = defaultdict(set)
    for v in args.variants:
        raw = G.build_physical(base, cert, v)
        sem, audit = G.compile_semantic_from_contexts(base, raw, support_global, v, pair_filter)
        for edges in (raw, sem):
            assert not held_out & edges["paper_to_conference"], f"{v}: held-out venue edge in the graph"
        pidx, ptyp, _ = G.to_tensors(raw)
        sidx, styp, sw = G.to_tensors(sem)
        data = ConditionalGraphData(
            variant=v, num_nodes=len(node_type), node_type=torch.tensor(node_type),
            physical_edge_index=pidx, physical_edge_type=ptyp, physical_relation_names=G.REL_NAMES,
            semantic_edge_index=sidx, semantic_edge_type=styp, semantic_edge_weight=sw,
            semantic_relation_names=G.REL_NAMES, task_data=dict(splits))
        for key in ("physical_hash", "semantic_hash", "supervision_hash"):
            hashes[key].add(getattr(data, key))
        print(f"[DBLP/{v}] physical={data.physical_hash[:12]} semantic={data.semantic_hash[:12]} "
              f"supervision={data.supervision_hash[:12]} context_matches={audit['context_matches']}")
        common = dict(variant=v, num_nodes=int(len(node_type)), nodes_per_type={k: len(ids[k]) for k in ids},
                      supervision_hash=data.supervision_hash, mapping_scope="train")
        write(os.path.join(args.out_root, f"DBLP_LP_matched_{v}"), to_facts(raw, name), splits, local,
              dict(common, graph="physical", physical_hash=data.physical_hash))
        write(os.path.join(args.out_root, f"DBLP_LP_inv_{v}"), to_facts(sem, name), splits, local,
              dict(common, graph=f"semantic program compiled from physical {v}", semantic_hash=data.semantic_hash,
                   context_audit=audit))

    if len(args.variants) > 1:
        assert len(hashes["physical_hash"]) == len(args.variants), "physical graphs are not distinct"
    assert len(hashes["semantic_hash"]) == 1, f"semantic program mismatch: {hashes['semantic_hash']}"
    assert len(hashes["supervision_hash"]) == 1, "supervision differs across variants"
    print(f"physical hashes differ; semantic {next(iter(hashes['semantic_hash']))[:12]} and supervision hashes match")


if __name__ == "__main__":
    main()

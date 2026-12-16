"""Export reified ACM paper-subject link prediction (ACM_R_v1-v3) for SCR, following the OGBN-MAG full reification.

Source: HGB ACM (``--src``: link.dat, label.dat, label.dat.test). Each paper has exactly one of
56 subjects; the query is ``(paper, paper_has_subject, subject)`` ranked over all 56 subjects. The 3-class paper label
(database / wireless communication / data mining) becomes an Area node, used as context only.

Every edge becomes a node with one edge to each endpoint (as OGBN-MAG's Authorship / Citation / TopicAssignment):

    author -author_to_authorship-> Authorship -authorship_to_paper-> paper          one per (author, paper)
    paper  -paper_to_citation->    Citation   -citation_to_paper->   paper          one per citation
    paper  -paper_to_termassign->  TermAssign -termassign_to_term->  term           one per (paper, term)

The training paper-subject triples stay direct ``paper_has_subject`` edges: they are the supervision targets, identical
in every variant (as the query relations of reified NELL). Only the place where Area is stored changes:

    v1  AreaAssign node per paper     paper -paper_to_areaassign-> AreaAssign -areaassign_to_area-> area
    v2  Area on Authorship            authorship_to_area on every Authorship; AreaAssign only for papers with no author
    v3  Area on TermAssign            termassign_to_area on every TermAssign (every paper has a term)

Each variant decodes back to the HGB paper -> area map and to the HGB citation / authorship / term edges exactly; the
export aborts otherwise. HGB's reverse link types are exact duplicates and are dropped (SCR adds inverses). The split
is paper-disjoint, stratified by subject (80 / 10 / 10, seed 1566911444), shared by every
variant; held-out paper-subject edges are never in the message graph.
"""

import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCR_ROOT = os.path.dirname(HERE)
CITE, PAPER_AUTHOR, PAPER_SUBJECT, PAPER_TERM = 0, 2, 4, 6
TARGET = "paper_has_subject"
VARIANTS = ("v1", "v2", "v3")


def read_links(path):
    edges = defaultdict(set)
    with open(path) as f:
        for line in f:
            s, t, r = line.split("\t")[:3]
            edges[int(r)].add((int(s), int(t)))
    return edges


def read_labels(*paths):
    label = {}
    for p in paths:
        with open(p) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                label[int(parts[0])] = int(parts[-1])
    return label


def split_papers(subject_of, seed, frac=(0.8, 0.1)):
    rng = np.random.default_rng(seed)
    by_subject = defaultdict(list)
    for p, s in sorted(subject_of.items()):
        by_subject[s].append(p)
    out = {"train": [], "valid": [], "test": []}
    for s in sorted(by_subject):
        ps = rng.permutation(by_subject[s]).tolist()
        n_val = int(round(len(ps) * frac[1]))
        n_test = int(round(len(ps) * (1 - frac[0] - frac[1])))
        out["valid"] += ps[:n_val]
        out["test"] += ps[n_val:n_val + n_test]
        out["train"] += ps[n_val + n_test:]
    return {k: sorted(v) for k, v in out.items()}


def area_facts(variant, papers, authors, terms, area):
    facts = []
    for p in papers:
        x = f"area{area[p]}"
        if variant == "v2" and authors.get(p):
            facts += [(f"w{p}_{a}", "authorship_to_area", x) for a in sorted(authors[p])]
        elif variant == "v3":
            facts += [(f"ta{p}_{t}", "termassign_to_area", x) for t in sorted(terms[p])]
        else:
            facts += [(f"p{p}", "paper_to_areaassign", f"aa{p}"), (f"aa{p}", "areaassign_to_area", x)]
    return facts


def decode(graph):
    """Paper -> area map and the de-reified HGB edges, read only from the variant's message graph."""
    tail = defaultdict(dict)
    for h, r, t in graph:
        tail[r][h] = t
    paper_of = {**tail["authorship_to_paper"], **{ta: p for p, ta in
                                                  ((h, t) for h, r, t in graph if r == "paper_to_termassign")}}
    area = defaultdict(set)
    inv_aa = {aa: p for p, aa in ((h, t) for h, r, t in graph if r == "paper_to_areaassign")}
    for aa, x in tail["areaassign_to_area"].items():
        area[inv_aa[aa]].add(x)
    for node, x in list(tail["authorship_to_area"].items()) + list(tail["termassign_to_area"].items()):
        area[paper_of[node]].add(x)
    cites = {(h, tail["citation_to_paper"][c]) for h, r, c in graph if r == "paper_to_citation"}
    writes = {(paper_of[w], a) for a, r, w in graph if r == "author_to_authorship"}
    has_term = {(p, tail["termassign_to_term"][ta]) for p, r, ta in graph if r == "paper_to_termassign"}
    return dict(area), cites, writes, has_term


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="HGB ACM directory (link.dat, label.dat, label.dat.test)")
    ap.add_argument("--out-root", default=os.path.join(SCR_ROOT, "kg-datasets", "FoundationNodeKG"))
    ap.add_argument("--seed", type=int, default=1566911444)
    args = ap.parse_args()

    e = read_links(os.path.join(args.src, "link.dat"))
    area = read_labels(os.path.join(args.src, "label.dat"), os.path.join(args.src, "label.dat.test"))
    subject_of = {}
    for p, s in e[PAPER_SUBJECT]:
        assert subject_of.setdefault(p, s) == s, f"paper {p} has two subjects"
    papers = sorted(subject_of)
    assert set(area) == set(papers), "every paper needs exactly one area label"
    subjects = sorted(set(subject_of.values()))
    authors, terms = defaultdict(set), defaultdict(set)
    for p, a in e[PAPER_AUTHOR]:
        authors[p].add(a)
    for p, t in e[PAPER_TERM]:
        terms[p].add(t)
    assert all(terms[p] for p in papers), "v3 needs a term on every paper"

    split = split_papers(subject_of, args.seed)
    held = {(f"p{p}", TARGET, f"s{subject_of[p]}") for p in split["valid"] + split["test"]}
    shared = []
    for p in papers:
        for a in sorted(authors.get(p, ())):
            shared += [(f"a{a}", "author_to_authorship", f"w{p}_{a}"), (f"w{p}_{a}", "authorship_to_paper", f"p{p}")]
        for t in sorted(terms[p]):
            shared += [(f"p{p}", "paper_to_termassign", f"ta{p}_{t}"), (f"ta{p}_{t}", "termassign_to_term", f"t{t}")]
    for s, t in sorted(e[CITE]):
        shared += [(f"p{s}", "paper_to_citation", f"c{s}_{t}"), (f"c{s}_{t}", "citation_to_paper", f"p{t}")]
    targets = [(f"p{p}", TARGET, f"s{subject_of[p]}") for p in split["train"]]
    want = ({f"p{p}": {f"area{area[p]}"} for p in papers},
            {(f"p{s}", f"p{t}") for s, t in e[CITE]},
            {(f"p{p}", f"a{a}") for p, a in e[PAPER_AUTHOR]},
            {(f"p{p}", f"t{t}") for p, t in e[PAPER_TERM]})

    physical = {}
    for v in VARIANTS:
        placed = area_facts(v, papers, authors, terms, area)
        graph = shared + placed + targets
        assert len(set(graph)) == len(graph), f"{v}: duplicate facts"
        assert decode(graph) == want, f"{v}: the graph does not decode to HGB ACM"
        assert not held & set(graph), f"{v}: a held-out paper-subject edge is in the message graph"
        physical[v] = hashlib.sha256("".join(f"{h}\t{r}\t{t}\n" for h, r, t in sorted(placed)).encode()).hexdigest()

        out = os.path.join(args.out_root, f"ACM_R_{v}")
        if os.path.isdir(out):
            shutil.rmtree(out)
        raw = os.path.join(out, "raw")
        os.makedirs(raw)
        files = {"train": graph,
                 "valid": [(f"p{p}", TARGET, f"s{subject_of[p]}") for p in split["valid"]],
                 "test": [(f"p{p}", TARGET, f"s{subject_of[p]}") for p in split["test"]]}
        for name, rows in files.items():
            with open(os.path.join(raw, f"{name}.txt"), "w") as f:
                f.writelines(f"{h}\t{r}\t{t}\n" for h, r, t in rows)
        with open(os.path.join(raw, "candidates.txt"), "w") as f:
            f.writelines(f"s{s}\n" for s in subjects)
        counts = defaultdict(int)
        for _, r, _ in graph:
            counts[r] += 1
        nodes = {x for h, _, t in graph for x in (h, t)}
        kinds = defaultdict(int)
        for n in nodes:
            kinds[n.rstrip("0123456789_")] += 1
        meta = dict(variant=v, arm="reified", task="paper_subject", source=args.src, split_seed=args.seed,
                    num_papers=len(papers), num_subjects=len(subjects), num_nodes=len(nodes), node_counts=dict(kinds),
                    num_edges=len(graph), relation_counts=dict(counts), num_train=len(split["train"]),
                    num_valid=len(split["valid"]), num_test=len(split["test"]), candidates_per_query=len(subjects),
                    area_placement_sha256=physical[v])
        with open(os.path.join(raw, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        np.savez(os.path.join(raw, "split.npz"), **{k: np.array(x) for k, x in split.items()})
        print(f"  ACM_R_{v}: {len(nodes)} nodes {len(graph)} edges {dict(counts)}")
    assert len(set(physical.values())) == len(physical), "variants are not physically different"
    print(f"split train/valid/test {len(split['train'])}/{len(split['valid'])}/{len(split['test'])}; "
          f"every variant decodes to HGB ACM (areas, citations, authorships, terms)")


if __name__ == "__main__":
    main()

"""Export the Invariant arm of IMDb movie-year (``IMDB_MY_inv_v1`` .. ``inv_v4``) for SCR.

Each physical export ``IMDB_MY_v1`` .. ``v4`` (from ``build_imdb_my.py``, only read here) is compiled on its
own to the semantic program, the Mechanism-B program of the IMDb GNN experiments: every director and actor context
is present on both the movie and its link node, the movie-link edge is kept, and the training
``(movie, movie_has_year, year)`` facts are copied unchanged.

    physical  movie_to_director | link_to_director     compiled  movie_to_director + link_to_director
              actor_to_movie    | actor_to_link                  movie_to_actor    + link_to_actor
              movie_to_link     | link_to_movie                  movie_to_link

Edge direction is normalised (``movie_to_*``, ``link_to_*``) so every variant writes the same bytes; SCR adds
inverses itself. The export aborts unless all four compiled ``train.txt`` files, the valid / test queries and the
candidate years are identical, and unless every compiled context edge is witnessed by a physical edge.
"""

import argparse
import hashlib
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SCR_ROOT = os.path.dirname(HERE)
KG = os.path.join(SCR_ROOT, "kg-datasets", "FoundationNodeKG")
TARGET = "movie_has_year"
CONTEXT = ("director", "actor")
COMPILED_ORDER = ("movie_to_director", "link_to_director", "movie_to_actor", "link_to_actor", "movie_to_link",
                  TARGET)
COPIED = ("valid.txt", "test.txt", "candidates.txt", "year_names.txt")


def read_facts(path):
    with open(path) as f:
        return [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]


def kind(entity):
    return {"m": "movie", "l": "link", "d": "director", "a": "actor", "y": "year"}[entity[0]]


def compile_variant(raw_dir):
    facts = read_facts(os.path.join(raw_dir, "train.txt"))
    link_of, movie_of = {}, {}
    contexts = {c: set() for c in CONTEXT}
    years = set()
    for h, r, t in facts:
        if r == TARGET:
            years.add((h, t))
            continue
        pair = {kind(h): h, kind(t): t}
        if set(pair) == {"movie", "link"}:
            m, l = pair["movie"], pair["link"]
            assert link_of.setdefault(m, l) == l and movie_of.setdefault(l, m) == m, f"movie-link not 1:1 at {m}"
            continue
        ctx = next(c for c in CONTEXT if c in pair)
        anchor = "movie" if "movie" in pair else "link"
        assert set(pair) == {anchor, ctx}, f"unexpected fact {(h, r, t)}"
        contexts[ctx].add((anchor, pair[anchor], pair[ctx]))

    compiled = {r: set() for r in COMPILED_ORDER}
    compiled["movie_to_link"] = set(link_of.items())
    compiled[TARGET] = years
    for ctx, edges in contexts.items():
        for anchor, node, other in edges:
            m = node if anchor == "movie" else movie_of[node]
            compiled[f"movie_to_{ctx}"].add((m, other))
            compiled[f"link_to_{ctx}"].add((link_of[m], other))
    for ctx in CONTEXT:
        assert len(compiled[f"movie_to_{ctx}"]) == len(compiled[f"link_to_{ctx}"]) == len(contexts[ctx]), \
            f"{ctx}: compiled contexts are not a bijection of the physical ones"
    lines = [f"{h}\t{r}\t{t}\n" for r in COMPILED_ORDER for h, t in sorted(compiled[r])]
    return "".join(lines), {r: len(e) for r, e in compiled.items()}, {c: len(e) for c, e in contexts.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kg-root", default=KG)
    ap.add_argument("--variants", nargs="+", default=["v1", "v2", "v3", "v4"])
    args = ap.parse_args()

    compiled, reference = {}, None
    for v in args.variants:
        raw = os.path.join(args.kg_root, f"IMDB_MY_{v}", "raw")
        text, counts, physical = compile_variant(raw)
        copied = {name: open(os.path.join(raw, name), "rb").read() for name in COPIED}
        semantic_hash = hashlib.sha256(text.encode()).hexdigest()
        if reference is None:
            reference = (semantic_hash, copied)
        elif semantic_hash != reference[0]:
            raise SystemExit(f"{v}: compiled program {semantic_hash[:12]} != {reference[0][:12]}")
        elif copied != reference[1]:
            raise SystemExit(f"{v}: valid/test queries or candidate years differ")
        compiled[v] = (text, counts, physical, raw)
        print(f"  {v}: physical contexts {physical} -> semantic {semantic_hash[:12]}")

    for v, (text, counts, physical, raw) in compiled.items():
        out = os.path.join(args.kg_root, f"IMDB_MY_inv_{v}", "raw")
        if os.path.isdir(os.path.dirname(out)):
            shutil.rmtree(os.path.dirname(out))
        os.makedirs(out)
        with open(os.path.join(out, "train.txt"), "w") as f:
            f.write(text)
        for name in COPIED:
            shutil.copyfile(os.path.join(raw, name), os.path.join(out, name))
        with open(os.path.join(raw, "meta.json")) as f:
            source_meta = json.load(f)
        meta = dict(variant=v, task="movie_year", view=f"inv_{v}",
                    graph=f"semantic program compiled from physical {v}", source=raw,
                    semantic_hash=reference[0], physical_contexts=physical, relation_counts=counts,
                    num_graph_facts=sum(counts.values()) - counts[TARGET],
                    num_years=source_meta["num_years"], num_train=counts[TARGET],
                    num_valid=source_meta["num_valid"], num_test=source_meta["num_test"])
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  IMDB_MY_inv_{v}: {meta['num_graph_facts']} graph facts {counts}")
    print(f"semantic hash (all views): {reference[0][:12]}")


if __name__ == "__main__":
    main()

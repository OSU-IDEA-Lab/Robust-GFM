"""Markdown tables for every SCR run under results/: performance, Kendall-tau between variants, and cost.

    python summarize.py                    # all four datasets
    python summarize.py --datasets dblp    # one of dblp imdb_my acm nell

Layout read: results/{zs,ft,ft_inv}/scr_3g/<dataset>/seed<seed>/{scores.npz,metrics.json}.
Kendall-tau is per test query, tau-b over the candidate scores of two variants at the same seed, averaged over
queries; tau@1 is the top-1 agreement rate and tau@3 is tau-b on the union of the two top-3 lists. The noise floor
compares different seeds of one variant (SCR's feature unifier is a randomized SVD).

Per dataset:
  DBLP      MAGNN-matched protocol: the true venue + 3 of the 19 stored negatives per paper, subsampled with the
            run's seed; P / R / F1 at sigmoid(score) >= 0.5, Hits / MRR over those 4 candidates. tau over all 20.
  IMDb MY   ranking over all 91 years; macro P / R / F1 of the top-1 year.
  ACM (R)   ranking over all 56 subjects; macro P / R / F1 of the top-1 subject (a tie with the truth counts as
            correct).
  NELL      filtered MRR / Hits from metrics.json (74,536 entities, both directions); P / R / F1 over the true entity
            + 50 keyed negatives at score > 0; tau over those 51 scores.
"""

import argparse
import collections
import itertools
import json
import os

import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
KG_ROOT = os.path.join(HERE, "kg-datasets", "FoundationNodeKG")

# (title, dataset prefix, variants, setting -> results subfolder)
ARMS = {
    "dblp": [
        ("DBLP original, zero-shot (matched universe)", "DBLP_LP_matched_", ("v1", "v2", "v3"), "zs"),
        ("DBLP original, zero-shot (full MAGNN universe)", "DBLP_LP_", ("v1", "v2", "v3"), "zs"),
        ("DBLP original, fine-tune (full MAGNN universe)", "DBLP_LP_", ("v1", "v2", "v3"), "ft"),
        ("DBLP invariant, zero-shot", "DBLP_LP_inv_", ("v1", "v2", "v3"), "zs"),
        ("DBLP invariant, fine-tune", "DBLP_LP_inv_", ("v1", "v2", "v3"), "ft_inv"),
    ],
    "imdb_my": [
        ("IMDb movie-year original, zero-shot", "IMDB_MY_", ("v1", "v2", "v3", "v4"), "zs"),
        ("IMDb movie-year original, fine-tune", "IMDB_MY_", ("v1", "v2", "v3", "v4"), "ft"),
        ("IMDb movie-year invariant, zero-shot", "IMDB_MY_inv_", ("v1", "v2", "v3", "v4"), "zs"),
        ("IMDb movie-year invariant, fine-tune", "IMDB_MY_inv_", ("v1", "v2", "v3", "v4"), "ft_inv"),
    ],
    "acm": [
        ("ACM reified original, zero-shot", "ACM_R_", ("v1", "v2", "v3"), "zs"),
        ("ACM reified original, fine-tune", "ACM_R_", ("v1", "v2", "v3"), "ft"),
        ("ACM reified invariant, zero-shot", "ACM_R_inv_", ("v1", "v2", "v3"), "zs"),
        ("ACM reified invariant, fine-tune", "ACM_R_inv_", ("v1", "v2", "v3"), "ft_inv"),
    ],
    "nell": [
        ("NELL-995 original, zero-shot", "NELL_", ("v1", "v2", "v3"), "zs"),
        ("NELL-995 original, fine-tune", "NELL_", ("v1", "v2", "v3"), "ft"),
        ("NELL-995 invariant, zero-shot", "NELL_inv_", ("v1", "v2", "v3"), "zs"),
        ("NELL-995 invariant, fine-tune", "NELL_inv_", ("v1", "v2", "v3"), "ft_inv"),
        ("NELL-995 reified original, zero-shot", "NELL_R_", ("v1", "v2", "v3"), "zs"),
        ("NELL-995 reified original, fine-tune", "NELL_R_", ("v1", "v2", "v3"), "ft"),
        ("NELL-995 reified invariant, zero-shot", "NELL_R_inv_", ("v1", "v2", "v3"), "zs"),
        ("NELL-995 reified invariant, fine-tune", "NELL_R_inv_", ("v1", "v2", "v3"), "ft_inv"),
    ],
}


def ms(xs, d=4):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return "n/a"
    return f"{np.mean(xs):.{d}f} ± {np.std(xs):.{d}f}" if len(xs) > 1 else f"{xs[0]:.{d}f}"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def safe_tau(a, b):
    t = kendalltau(a, b, variant="b")[0]
    return float(t) if np.isfinite(t) else np.nan


def agreement(sa, sb):
    """sa, sb: [Q, C] aligned candidate scores. Returns query-averaged (tau, tau@1, tau@3)."""
    taus, at1, at3 = [], [], []
    for a, b in zip(sa, sb):
        taus.append(safe_tau(a, b))
        at1.append(float(np.argmax(a) == np.argmax(b)))
        union = sorted(set(np.argsort(-a, kind="stable")[:3]) | set(np.argsort(-b, kind="stable")[:3]))
        at3.append(safe_tau(a[union], b[union]))
    return float(np.nanmean(taus)), float(np.mean(at1)), float(np.nanmean(at3))


def load_label_run(path):
    z = np.load(os.path.join(path, "scores.npz"), allow_pickle=True)
    order = np.argsort(z["test_node"])
    return dict(node=z["test_node"][order], label=z["test_label"][order],
                scores=z["test_scores"][order].astype(np.float64), names=z["label_names"])


def load_kg_run(path):
    z = np.load(os.path.join(path, "scores.npz"), allow_pickle=True)
    order = np.argsort(z["query"])
    return dict(node=z["query"][order], scores=z["cand_scores"][order].reshape(-1, z["cand_scores"].shape[-1]))


def subsample_test_neg_per_paper(neg_edges, k, seed):
    """Must match MAGNN's utils/dblp_lp_eval.py so every model sees the same 3 negatives per paper and seed."""
    rng = np.random.RandomState(int(seed) + 90210)
    by_paper = collections.defaultdict(list)
    for p, c in neg_edges:
        by_paper[int(p)].append((int(p), int(c)))
    out = []
    for rows in by_paper.values():
        if len(rows) <= k:
            out.extend(rows)
        else:
            out.extend(rows[i] for i in rng.choice(len(rows), size=k, replace=False))
    return np.asarray(out, dtype=np.int64)


def dblp_perf(run, meta, test_neg, seed):
    venue = np.array([int(str(n)[1:]) for n in run["names"]])
    col = {v: j for j, v in enumerate(venue)}
    row = {int(str(p)[1:]): i for i, p in enumerate(run["node"])}
    mask = np.zeros_like(run["scores"], dtype=bool)
    mask[np.arange(len(run["label"])), run["label"]] = True
    for p, c in subsample_test_neg_per_paper(test_neg, 3, seed):
        mask[row[int(p)], col[int(c)]] = True
    y = np.zeros_like(mask, dtype=int)
    y[np.arange(len(run["label"])), run["label"]] = 1
    sig = 1 / (1 + np.exp(-run["scores"][mask]))
    y, pred = y[mask], (sig >= 0.5).astype(int)
    tp, fp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), \
        int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    s = np.where(mask, run["scores"], -np.inf)
    rank = 1 + (s > s[np.arange(len(run["label"])), run["label"]][:, None]).sum(1)
    return dict(prec=prec, rec=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                h1=np.mean(rank <= 1), h3=np.mean(rank <= 3), mrr=np.mean(1.0 / rank),
                auc=roc_auc_score(y, sig), ap=average_precision_score(y, sig))


def ranking_perf(run, meta, tie_is_correct):
    s, y = run["scores"], run["label"]
    rank = 1 + (s > s[np.arange(len(y)), y][:, None]).sum(1)
    pred = np.where(rank == 1, y, s.argmax(1)) if tie_is_correct else s.argmax(1)
    kw = dict(average="macro", zero_division=0)
    return dict(prec=precision_score(y, pred, **kw), rec=recall_score(y, pred, **kw), f1=f1_score(y, pred, **kw),
                h1=np.mean(rank <= 1), h3=np.mean(rank <= 3), mrr=np.mean(1.0 / rank))


def nell_perf(run, meta):
    c = run["scores"]
    y = np.zeros(c.shape, dtype=np.int32)
    y[:, 0] = 1
    yt, yp = y.ravel(), (c > 0).astype(np.int32).ravel()
    kw = dict(average="macro", zero_division=0)
    return dict(prec=precision_score(yt, yp, **kw), rec=recall_score(yt, yp, **kw), f1=f1_score(yt, yp, **kw),
                h1=meta["hits1"], h3=meta["hits3"], mrr=meta["mrr"])


def runs_of(results, setting, prefix, variants, kg):
    out = {}
    for v in variants:
        d = os.path.join(results, setting, "scr_3g", prefix + v)
        if not os.path.isdir(d):
            continue
        rs = {}
        for r in sorted(os.listdir(d)):
            p = os.path.join(d, r)
            if r.startswith("seed") and os.path.isfile(os.path.join(p, "scores.npz")) \
                    and os.path.isfile(os.path.join(p, "metrics.json")):
                with open(os.path.join(p, "metrics.json")) as f:
                    meta = json.load(f)
                rs[r] = ((load_kg_run if kg else load_label_run)(p), meta)
        if rs:
            out[v] = rs
    return out


def report(results, kg_root, family, title, prefix, variants, setting):
    kg = family == "nell"
    runs = runs_of(results, setting, prefix, variants, kg)
    if not runs:
        return
    if family == "dblp":
        neg = np.load(os.path.join(kg_root, prefix + variants[0], "raw", "negatives.npz"))["test_neg"]
        perf = lambda run, meta, seed: dblp_perf(run, meta, neg, seed)  # noqa: E731
        keys = ("prec", "rec", "f1", "h1", "h3", "mrr", "auc", "ap")
    elif family == "nell":
        perf = lambda run, meta, seed: nell_perf(run, meta)  # noqa: E731
        keys = ("prec", "rec", "f1", "h1", "h3", "mrr")
    else:
        perf = lambda run, meta, seed: ranking_perf(run, meta, family == "acm")  # noqa: E731
        keys = ("prec", "rec", "f1", "h1", "h3", "mrr")
    names = dict(prec="Precision", rec="Recall", f1="F1", h1="Hits@1", h3="Hits@3", mrr="MRR", auc="AUC", ap="AP")

    perf_rows, tau_rows, cost_rows = [], [], []
    trained = setting != "zs"
    for v, rs in runs.items():
        p = [perf(run, meta, int(k[4:])) for k, (run, meta) in rs.items()]
        perf_rows.append([v] + [ms([x[k] for x in p]) for k in keys] + [str(len(rs))])
        metas = [meta for _, meta in rs.values()]
        steps = "/".join(sorted({str(m.get("steps")) for m in metas}))
        cost_rows.append([v, ms([m.get("train_wall_sec") for m in metas], 1) if trained else "0",
                          ("/".join(sorted({str(m.get("epochs")) for m in metas})) + f" ({steps} steps)")
                          if trained else "0",
                          ms([m.get("peak_train_gpu_mib") for m in metas], 1) if trained else "n/a",
                          ms([m.get("peak_gpu_mib") for m in metas], 1)])
    for va, vb in itertools.combinations(list(runs), 2):
        got = []
        for k in sorted(set(runs[va]) & set(runs[vb])):
            a, b = runs[va][k][0], runs[vb][k][0]
            assert (a["node"] == b["node"]).all(), f"{prefix}{va}/{vb} {k}: test queries differ"
            got.append(agreement(a["scores"], b["scores"]))
        tau_rows.append([f"{va} vs {vb}"] + [ms([g[i] for g in got]) for i in range(3)])
    got = [agreement(rs[a][0]["scores"], rs[b][0]["scores"]) for rs in runs.values()
           for a, b in itertools.combinations(rs, 2)]
    if got:
        tau_rows.append(["noise floor (same variant, different seed)"] + [ms([g[i] for g in got]) for i in range(3)])

    print(f"## {title}\n")
    table(["Variant"] + [names[k] for k in keys] + ["Runs"], perf_rows)
    table(["Comparison", "Kendall-τ", "Kendall-τ @1", "Kendall-τ @3"], tau_rows)
    table(["Variant", "Train time (s)", "Epochs", "Peak GPU train (MiB)", "Peak GPU infer (MiB)"], cost_rows)


def hash_check(results):
    root = os.path.join(results, "ft_inv", "scr_3g")
    found = collections.defaultdict(dict)
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        prefix, _, variant = d.rpartition("inv_")
        for s in sorted(os.listdir(os.path.join(root, d))):
            for f in ("train_metrics.json", "metrics.json"):
                p = os.path.join(root, d, s, f)
                if os.path.isfile(p):
                    with open(p) as fh:
                        sha = json.load(fh).get("selected_state_sha256")
                    if sha:
                        found[(prefix.rstrip("_"), s)][variant] = sha
                        break
    if not found:
        return
    print("## Invariant fine-tune: selected checkpoint sha256 per variant (same seed)\n")
    rows = []
    for (ds, s), shas in sorted(found.items()):
        same = len(set(shas.values())) == 1
        rows.append([ds, s, ", ".join(sorted(shas)), ", ".join(sorted({v[:16] for v in shas.values()})),
                     "yes" if same and len(shas) > 1 else ("only one variant" if same else "NO")])
    table(["Dataset", "Seed", "Variants", "Checkpoint sha256 (first 16)", "Bit-identical"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--kg-root", default=KG_ROOT)
    ap.add_argument("--datasets", nargs="+", choices=list(ARMS), default=list(ARMS))
    args = ap.parse_args()
    for family in args.datasets:
        for title, prefix, variants, setting in ARMS[family]:
            report(args.results, args.kg_root, family, title, prefix, variants, setting)
    hash_check(args.results)


if __name__ == "__main__":
    main()

"""SCR filtered link prediction on a multi-relation KG (NELL-995 and its reified form).

The message graph is ``raw/train.txt``. Queries are ``raw/valid.txt`` and ``raw/test.txt``. A candidate is
filtered out when the same (head, relation, tail) is a known triple in train, valid or test (plus
``raw/filter_extra.txt`` when present, e.g. NELL-995's background facts). When ``raw/candidates.txt`` exists, ranking
and negatives use only those entities (reified NELL: the original entities, never the fact nodes). Ranks follow
SCR's pessimistic convention (ties count against the answer). Both directions are scored.

To test a fine-tuned model, pass ``--ckpt <out>/_ckpt.pt`` with the fine-tune's ``--out``: the training fields of
``<out>/train_metrics.json`` are copied into ``metrics.json``.

``scores.npz`` stores, per test query, the filtered ranks and the scores of the true entity plus 50 filtered
negatives. The negatives are drawn from the official entity names with a keyed seed, so the same names are
scored on every variant.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nc_zero_shot as zs  # noqa: E402

TRAIN_KEYS = ("setting", "deterministic", "selected_state_sha256", "epochs", "steps", "train_wall_sec",
              "peak_train_gpu_mib", "lr", "batch_size", "recipe", "best_step", "best_val_mrr", "curve")


def read_named(path):
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ckpt", default=os.path.join(zs.UPSTREAM, "ckpts", "scr_3g.pth"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-negatives", type=int, default=50)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    args = ap.parse_args()
    zs.setup_paths()

    import numpy as np
    import torch
    from torch_geometric.data import Data
    from ultra import tasks

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = os.path.join(zs.KG_ROOT, "FoundationNodeKG", args.dataset, "raw")

    t0 = time.time()
    ent, rel, trip, graph, model, load_info = zs.scr_graph_and_model(
        args.dataset, raw, args.ckpt, device, None, None)
    prep = time.time() - t0

    named = {s: read_named(os.path.join(raw, f"{s}.txt")) for s in ("train_queries", "valid", "test")}
    known = named["train_queries"] + named["valid"] + named["test"]
    extra = os.path.join(raw, "filter_extra.txt")
    if os.path.exists(extra):
        known += read_named(extra)
    tails, heads = {}, {}
    for h, r, t in known:
        tails.setdefault((ent[h], rel[r]), set()).add(ent[t])
        heads.setdefault((ent[t], rel[r]), set()).add(ent[h])
    filt = Data(
        edge_index=torch.tensor([[ent[h], ent[t]] for h, _, t in known], dtype=torch.long).t(),
        edge_type=torch.tensor([rel[r] for _, r, _ in known], dtype=torch.long),
        num_nodes=len(ent),
    ).to(device)

    cand_path = os.path.join(raw, "candidates.txt")
    if os.path.exists(cand_path):
        with open(cand_path, encoding="utf-8") as f:
            entities = sorted(line.rstrip("\n") for line in f if line.strip())
    else:
        entities = sorted(ent)
    cand_mask = torch.zeros(len(ent), dtype=torch.bool, device=device)
    cand_mask[[ent[e] for e in entities]] = True
    id_of = ent
    queries = named[args.split]
    q = torch.tensor([(ent[h], ent[t], rel[r]) for h, r, t in queries], dtype=torch.long, device=device)

    def negatives(h, r, t):
        """50 filtered entity ids. Keyed on the triple text, so every variant scores the same names."""
        import hashlib
        out = []
        for direction, banned in ((0, tails[(id_of[h], rel[r])]), (1, heads[(id_of[t], rel[r])])):
            seed = int.from_bytes(hashlib.sha256(
                f"{args.num_negatives}|{direction}|{h}|{r}|{t}".encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            picked = []
            while len(picked) < args.num_negatives:
                for name in rng.choice(entities, size=args.num_negatives * 2, replace=False):
                    i = id_of[str(name)]
                    if i in banned or i in picked:
                        continue
                    picked.append(i)
                    if len(picked) == args.num_negatives:
                        break
            out.append(picked)
        return out

    ranks = np.zeros((len(queries), 2), dtype=np.int64)
    cand = np.zeros((len(queries), 2, 1 + args.num_negatives), dtype=np.float32)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    with torch.no_grad():
        for s in range(0, len(q), args.batch_size):
            batch = q[s:s + args.batch_size]
            t_batch, h_batch = tasks.all_negative(graph, batch)
            pred_t = model(graph, t_batch)
            pred_h = model(graph, h_batch)
            pred_t = pred_t[0] if isinstance(pred_t, tuple) else pred_t
            pred_h = pred_h[0] if isinstance(pred_h, tuple) else pred_h
            t_mask, h_mask = tasks.strict_negative_mask(filt, batch)
            t_mask, h_mask = t_mask & cand_mask, h_mask & cand_mask
            pos_h, pos_t, _ = batch.t()
            ranks[s:s + len(batch), 0] = tasks.compute_ranking(pred_t, pos_t, t_mask).cpu().numpy()
            ranks[s:s + len(batch), 1] = tasks.compute_ranking(pred_h, pos_h, h_mask).cpu().numpy()
            for j, (h, r, t) in enumerate(queries[s:s + len(batch)]):
                neg_t, neg_h = negatives(h, r, t)
                for d, (pred, pos, neg) in enumerate((
                    (pred_t[j], int(pos_t[j]), neg_t),
                    (pred_h[j], int(pos_h[j]), neg_h),
                )):
                    idx = torch.tensor([pos] + neg, device=device)
                    cand[s + j, d] = pred[idx].float().cpu().numpy()
            done = s + len(batch)
            if done % 200 < args.batch_size or done == len(q):
                print(f"  {args.dataset} {done}/{len(q)}", flush=True)
    elapsed = time.time() - t1

    flat = ranks.reshape(-1)
    metrics = dict(
        model="scr", dataset=args.dataset, seed=args.seed, split=args.split, setting="zero-shot",
        prep_sec=round(prep, 2), sec=round(elapsed, 2), num_queries=len(queries),
        state_dict_load=load_info,
        mrr=float(np.mean(1.0 / flat)), hits1=float(np.mean(flat <= 1)),
        hits3=float(np.mean(flat <= 3)), hits10=float(np.mean(flat <= 10)),
        peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None,
    )
    train_path = os.path.join(args.out, "train_metrics.json")
    if os.path.isfile(train_path):
        with open(train_path) as f:
            train = json.load(f)
        metrics.update({k: train[k] for k in TRAIN_KEYS if k in train})
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "scores.npz"),
                        query=np.array(["\t".join(x) for x in queries]), rank=ranks, cand_scores=cand)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"scr {args.dataset} {args.split}: MRR {metrics['mrr']:.4f} Hits@1 {metrics['hits1']:.4f} "
          f"Hits@10 {metrics['hits10']:.4f} ({metrics['sec']}s)")


if __name__ == "__main__":
    main()

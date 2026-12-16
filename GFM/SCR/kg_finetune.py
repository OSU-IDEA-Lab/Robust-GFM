"""Fine-tune SCR on one KG-completion variant (NELL-995 / reified NELL-995), then test with kg_eval.py.

  strict negatives   for a training query (h, r, t), every other known answer of (h, r, ?) and (?, r, t) is left
                     out of the loss (ULTRA's ``strict_negative_mask``). Known = ``train_queries.txt`` +
                     ``filter_extra.txt``, the original training facts, identical for every variant.
  selection          filtered validation MRR (both directions, eval mode) every ``--eval-every`` steps; the best
                     checkpoint is written to ``_ckpt.pt`` for ``kg_eval.py``, as nc_finetune selects on
                     validation MRR.

  candidates         if ``candidates.txt`` exists (reified NELL), negatives and validation ranking use only those
                     entities, never the fact nodes.
  SCR recipe         as SCR's script/train.py when continuing from scr_3g: relation_model and entity_model.layers are
                     frozen (``--no-freeze`` trains everything) and 0.2 x the MoE load-balancing loss is added.

Before every step all edges between each query's two endpoints (both directions) are removed from the graph.
Loss: self-adversarial BCE over the candidate entities.
"""

import argparse
import copy
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nc_zero_shot as zs  # noqa: E402
import kg_eval as kg  # noqa: E402

RECIPE = "strict_neg+val_mrr_select+scr_freeze+moe0.2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ckpt", default=os.path.join(zs.UPSTREAM, "ckpts", "scr_3g.pth"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--adversarial-temperature", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--no-freeze", action="store_true")
    ap.add_argument("--moe-weight", type=float, default=0.2)
    ap.add_argument("--eval-start", action="store_true", help="record the zero-shot validation MRR (step 0)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke tests only")
    ap.add_argument("--val-limit", type=int, default=0, help="smoke tests only")
    args = ap.parse_args()
    zs.setup_paths()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from ultra import tasks

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    raw = os.path.join(zs.KG_ROOT, "FoundationNodeKG", args.dataset, "raw")

    t0 = time.time()
    ent, rel, _trip, graph, model, _info = zs.scr_graph_and_model(args.dataset, raw, args.ckpt, device, None, None)
    prep = time.time() - t0
    named = {s: kg.read_named(os.path.join(raw, f"{s}.txt")) for s in ("train_queries", "valid", "test")}
    extra = os.path.join(raw, "filter_extra.txt")
    train_known = named["train_queries"] + (kg.read_named(extra) if os.path.exists(extra) else [])

    def as_tensor(rows):
        return torch.tensor([(ent[h], ent[t], rel[r]) for h, r, t in rows], dtype=torch.long)

    def filter_graph(rows):
        x = as_tensor(rows)
        return Data(edge_index=x[:, :2].t().contiguous(), edge_type=x[:, 2], num_nodes=len(ent)).to(device)

    cand_mask = torch.ones(len(ent), dtype=torch.bool, device=device)
    cand_path = os.path.join(raw, "candidates.txt")
    if os.path.exists(cand_path):
        cand_mask[:] = False
        with open(cand_path, encoding="utf-8") as f:
            cand_mask[[ent[line.rstrip("\n")] for line in f if line.strip()]] = True
    train_filt = filter_graph(train_known)
    full_filt = filter_graph(train_known + named["valid"] + named["test"])
    queries = as_tensor(named["train_queries"])
    valid = as_tensor(named["valid"][:args.val_limit] if args.val_limit else named["valid"]).to(device)

    src, dst = graph.edge_index[0].cpu(), graph.edge_index[1].cpu()
    pair_edges = defaultdict(list)
    for i, (s, d) in enumerate(zip(src.tolist(), dst.tolist())):
        pair_edges[(s, d)].append(i)
    keep = torch.ones(graph.edge_index.shape[1], dtype=torch.bool, device=device)

    if not args.no_freeze:
        for name, p in model.named_parameters():
            if "relation_model" in name or "entity_model.layers" in name:
                p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    steps_per = (len(queries) + args.batch_size - 1) // args.batch_size
    total = steps_per * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)

    def loss_of(pred, true_index, negative):
        target = torch.zeros_like(pred)
        target[torch.arange(len(true_index), device=device), true_index] = 1
        use = negative | target.bool()
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        with torch.no_grad():
            logits = (pred / args.adversarial_temperature).masked_fill(~negative, float("-inf"))
            weight = torch.softmax(logits, dim=-1) + target
        loss = loss * weight * use
        return (loss.sum(-1) / (weight * use).sum(-1)).mean()

    @torch.no_grad()
    def validate():
        model.eval()
        ranks = []
        for s in range(0, len(valid), args.eval_batch_size):
            batch = valid[s:s + args.eval_batch_size]
            t_batch, h_batch = tasks.all_negative(graph, batch)
            pred_t, pred_h = model(graph, t_batch), model(graph, h_batch)
            pred_t = pred_t[0] if isinstance(pred_t, tuple) else pred_t
            pred_h = pred_h[0] if isinstance(pred_h, tuple) else pred_h
            t_mask, h_mask = tasks.strict_negative_mask(full_filt, batch)
            t_mask, h_mask = t_mask & cand_mask, h_mask & cand_mask
            pos_h, pos_t, _ = batch.t()
            ranks += [tasks.compute_ranking(pred_t, pos_t, t_mask), tasks.compute_ranking(pred_h, pos_h, h_mask)]
        model.train()
        return float((1.0 / torch.cat(ranks).float()).mean())

    curve = []
    if args.eval_start:
        curve.append(dict(step=0, train_loss=None, val_mrr=validate()))
        print(f"step 0 val_mrr {curve[0]['val_mrr']:.4f} (zero-shot, not selectable)", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    step, losses = 0, []
    best = dict(val=-1.0, step=0, state=None)
    peak_train = 0.0
    t_train = time.time()
    for epoch in range(args.epochs):
        order = torch.randperm(len(queries), generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
        for i in range(0, len(order), args.batch_size):
            if step >= total:
                break
            batch = queries[order[i:i + args.batch_size]].to(device)
            drop = []
            for h, t, _r in batch.tolist():
                drop.extend(pair_edges[(h, t)])
                drop.extend(pair_edges[(t, h)])
            drop = torch.tensor(sorted(set(drop)), dtype=torch.long, device=device)
            keep[drop] = False
            data = copy.copy(graph)
            data.edge_index, data.edge_type = graph.edge_index[:, keep], graph.edge_type[keep]
            keep[drop] = True
            t_batch, h_batch = tasks.all_negative(data, batch)
            out_t, out_h = model(data, t_batch), model(data, h_batch)
            pred_t, moe_t = out_t if isinstance(out_t, tuple) else (out_t, 0.0)
            pred_h, moe_h = out_h if isinstance(out_h, tuple) else (out_h, 0.0)
            t_neg, h_neg = tasks.strict_negative_mask(train_filt, batch)
            t_neg, h_neg = t_neg & cand_mask, h_neg & cand_mask
            loss = loss_of(pred_t, batch[:, 1], t_neg) + loss_of(pred_h, batch[:, 0], h_neg) \
                + args.moe_weight * (moe_t + moe_h) / 2
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(float(loss))
            step += 1
            if step % args.eval_every == 0 or step == total:
                peak_train = max(peak_train, torch.cuda.max_memory_allocated() / 2 ** 20)
                val = validate()
                curve.append(dict(step=step, train_loss=float(np.mean(losses[-args.eval_every:])), val_mrr=val))
                print(f"step {step}/{total} loss {curve[-1]['train_loss']:.4f} val_mrr {val:.4f}", flush=True)
                if val > best["val"]:
                    best.update(val=val, step=step,
                                state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    torch.cuda.synchronize()
    train_sec = time.time() - t_train

    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "_ckpt.pt")
    torch.save({"model": best["state"]}, tmp)
    metrics = dict(model="scr", dataset=args.dataset, seed=args.seed, setting="finetune", recipe=RECIPE,
                   epochs=args.epochs, steps=total, batch_size=args.batch_size, lr=args.lr,
                   eval_every=args.eval_every, best_step=best["step"], best_val_mrr=best["val"],
                   frozen=not args.no_freeze, moe_weight=args.moe_weight,
                   trainable_params=int(sum(p.numel() for p in trainable)),
                   prep_sec=round(prep, 2), train_wall_sec=round(train_sec, 1), peak_train_gpu_mib=round(peak_train, 1),
                   curve=curve)
    with open(os.path.join(args.out, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"trained {args.dataset} seed {args.seed} in {train_sec:.0f}s; best step {best['step']} "
          f"val MRR {best['val']:.4f}; checkpoint {tmp}")


if __name__ == "__main__":
    main()

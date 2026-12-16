#!/bin/bash
# Original arm: SCR zero-shot and per-variant fine-tune on the physical
# variants of DBLP, IMDb movie-year, reified ACM, NELL-995 and reified NELL-995.
# Build the data first (bash scripts/build_data.sh).
#
#   bash scripts/run_original.sh                          # every stage
#   STAGES="dblp imdb_my" bash scripts/run_original.sh    # a subset
#
# Stages: dblp imdb_my acm nell nellr. A run whose metrics.json exists is
# skipped, so a rerun resumes. Run one job per GPU: two jobs on the same dataset
# both write kg-datasets/.../processed/ and collide.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if has_stage dblp; then
  need_data DBLP_LP_v1 DBLP_LP_matched_v1
  for v in v1 v2 v3; do for s in "${LP_SEEDS[@]}"; do
    label_zs "DBLP_LP_matched_$v" "$s"
    label_zs "DBLP_LP_$v" "$s"
  done; done
  for v in v1 v2 v3; do for s in "${LP_SEEDS[@]}"; do
    out="results/ft/scr_3g/DBLP_LP_$v/seed$s"
    [[ -f "$out/metrics.json" ]] && { echo "skip $out"; continue; }
    python nc_finetune.py --dataset "DBLP_LP_$v" --ckpt "$CKPT" --seed "$s" --out "$out" \
      --epochs 1 --eval-every 300 --select mrr
  done; done
fi

if has_stage imdb_my; then
  need_data IMDB_MY_v1
  for v in v1 v2 v3 v4; do for s in "${NC_SEEDS[@]}"; do
    label_zs "IMDB_MY_$v" "$s"
  done; done
  for v in v1 v2 v3 v4; do for s in "${NC_SEEDS[@]}"; do
    out="results/ft/scr_3g/IMDB_MY_$v/seed$s"
    [[ -f "$out/metrics.json" ]] && { echo "skip $out"; continue; }
    python nc_finetune.py --dataset "IMDB_MY_$v" --ckpt "$CKPT" --seed "$s" --out "$out" \
      --epochs 5 --select mrr
  done; done
fi

if has_stage acm; then
  # batch 2: the reified graph has up to 800k edges; batch 8 does not fit in 32 GB
  need_data ACM_R_v1
  for v in v1 v2 v3; do for s in "${LP_SEEDS[@]}"; do
    label_zs "ACM_R_$v" "$s" --batch-size 8
  done; done
  for v in v1 v2 v3; do for s in "${LP_SEEDS[@]}"; do
    out="results/ft/scr_3g/ACM_R_$v/seed$s"
    [[ -f "$out/metrics.json" ]] && { echo "skip $out"; continue; }
    python nc_finetune.py --dataset "ACM_R_$v" --ckpt "$CKPT" --seed "$s" --out "$out" \
      --epochs 1 --batch-size 2 --eval-every 152 --eval-batch-size 8 --select mrr --freeze-backbone
  done; done
fi

if has_stage nell; then
  need_data NELL_v1
  for v in v1 v2 v3; do for s in "${NC_SEEDS[@]}"; do kg_zs "NELL_$v" "$s"; done; done
  for v in v1 v2 v3; do for s in "${NC_SEEDS[@]}"; do
    kg_ft kg_finetune.py ft "NELL_$v" "$s" 1 1000 4
  done; done
fi

if has_stage nellr; then
  # batch 2: twice the edges of NELL; batch 4 needs ~35 GB
  need_data NELL_R_v1
  for v in v1 v2 v3; do for s in "${NC_SEEDS[@]}"; do kg_zs "NELL_R_$v" "$s"; done; done
  for v in v1 v2 v3; do for s in "${NC_SEEDS[@]}"; do
    kg_ft kg_finetune.py ft "NELL_R_$v" "$s" 5 560 2
  done; done
fi

echo "ALL DONE"

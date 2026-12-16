#!/bin/bash
# Invariant arm: SCR on the compiled graphs (*_inv_v*). Every variant compiles
# to byte-identical files, so zero-shot scores are identical across variants.
# Fine-tune adds deterministic training (det_rspmm) and, for DBLP, the
# label-derived mask, so the selected checkpoints are bit-identical across
# variants at a fixed seed (checked by summarize.py). Each dataset keeps the
# recipe of its original-arm fine-tune; only the graph differs.
# Build the data first (bash scripts/build_data.sh).
#
#   bash scripts/run_invariant.sh
#   STAGES="dblp imdb_my" bash scripts/run_invariant.sh
#
# Stages: dblp imdb_my acm nell nellr. Finished runs are skipped. The
# deterministic backward is about 1.3x slower than the stock one.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

inv_ft() {  # dataset seed extra-args...
  local ds=$1 s=$2; shift 2
  local out="results/ft_inv/scr_3g/$ds/seed$s"
  [[ -f "$out/metrics.json" ]] && { echo "skip $out"; return 0; }
  python nc_finetune_inv.py --dataset "$ds" --ckpt "$CKPT" --seed "$s" --out "$out" "$@"
}

if has_stage dblp; then
  need_data DBLP_LP_inv_v1
  for v in v1 v2 v3; do for s in "${LP_SEEDS[@]}"; do label_zs "DBLP_LP_inv_$v" "$s"; done; done
  for v in v1 v2 v3; do for s in "${LP_SEEDS[@]}"; do
    inv_ft "DBLP_LP_inv_$v" "$s" --epochs 1 --eval-every 300 --select mrr --label-derived paper_in_area
  done; done
fi

if has_stage imdb_my; then
  need_data IMDB_MY_inv_v1
  for v in v1 v2 v3 v4; do for s in "${NC_SEEDS[@]}"; do label_zs "IMDB_MY_inv_$v" "$s"; done; done
  for v in v1 v2 v3 v4; do for s in "${NC_SEEDS[@]}"; do
    inv_ft "IMDB_MY_inv_$v" "$s" --epochs 5 --select mrr
  done; done
fi

if has_stage acm; then
  need_data ACM_R_inv_v1
  for v in v1 v2 v3; do for s in "${LP_SEEDS[@]}"; do label_zs "ACM_R_inv_$v" "$s" --batch-size 8; done; done
  for v in v1 v2 v3; do for s in "${LP_SEEDS[@]}"; do
    inv_ft "ACM_R_inv_$v" "$s" --epochs 1 --batch-size 2 --eval-every 152 --eval-batch-size 8 --select mrr \
      --freeze-backbone
  done; done
fi

if has_stage nell; then
  need_data NELL_inv_v1
  for v in v1 v2 v3; do for s in "${NC_SEEDS[@]}"; do kg_zs "NELL_inv_$v" "$s"; done; done
  for v in v1 v2 v3; do for s in "${NC_SEEDS[@]}"; do
    kg_ft kg_finetune_inv.py ft_inv "NELL_inv_$v" "$s" 1 1000 4
  done; done
fi

if has_stage nellr; then
  need_data NELL_R_inv_v1
  for v in v1 v2 v3; do for s in "${NC_SEEDS[@]}"; do kg_zs "NELL_R_inv_$v" "$s"; done; done
  for v in v1 v2 v3; do for s in "${NC_SEEDS[@]}"; do
    kg_ft kg_finetune_inv.py ft_inv "NELL_R_inv_$v" "$s" 5 560 2
  done; done
fi

echo "ALL DONE"

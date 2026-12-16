# Sourced by the runners. Sets HERE (the SCR folder), CKPT, seeds, and the
# helpers that skip a run whose metrics.json already exists.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
CKPT="${CKPT:-$HERE/upstream/ckpts/scr_3g.pth}"
[[ -f "$CKPT" ]] || { echo "missing $CKPT; run bash setup_upstream.sh" >&2; exit 1; }
KG="$HERE/kg-datasets/FoundationNodeKG"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# label tasks scored like the GNN baselines of the same dataset
LP_SEEDS=(1566911444 20241017 20251017)   # DBLP, ACM
NC_SEEDS=(1024 42 1337)                   # IMDb movie-year, NELL

STAGES="${STAGES:-dblp imdb_my acm nell nellr}"
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

need_data() {  # dataset...
  for d in "$@"; do
    [[ -f "$KG/$d/raw/train.txt" ]] || { echo "missing $KG/$d; run bash scripts/build_data.sh" >&2; exit 1; }
  done
}

# zero-shot on a label-entity dataset (DBLP, IMDb movie-year, ACM)
label_zs() {  # dataset seed extra-args...
  local ds=$1 s=$2; shift 2
  local out="results/zs/scr_3g/$ds/seed$s"
  [[ -f "$out/metrics.json" ]] && { echo "skip $out"; return 0; }
  python nc_zero_shot.py --dataset "$ds" --ckpt "$CKPT" --seed "$s" --out "$out" "$@"
}

# zero-shot on a KG-completion dataset (NELL)
kg_zs() {  # dataset seed
  local out="results/zs/scr_3g/$1/seed$2"
  [[ -f "$out/metrics.json" ]] && { echo "skip $out"; return 0; }
  python kg_eval.py --dataset "$1" --ckpt "$CKPT" --seed "$2" --out "$out" --batch-size 4
}

# fine-tune on a KG-completion dataset, then filtered test with the selected checkpoint
kg_ft() {  # trainer results-subdir dataset seed epochs eval-every batch-size
  local trainer=$1 sub=$2 ds=$3 s=$4
  local out="results/$sub/scr_3g/$ds/seed$s"
  [[ -f "$out/metrics.json" ]] && { echo "skip $out"; return 0; }
  if [[ ! -f "$out/train_metrics.json" ]]; then
    python "$trainer" --dataset "$ds" --ckpt "$CKPT" --seed "$s" --out "$out" \
      --epochs "$5" --eval-every "$6" --batch-size "$7"
  fi
  python kg_eval.py --dataset "$ds" --ckpt "$out/_ckpt.pt" --seed "$s" --out "$out" --batch-size 4
}

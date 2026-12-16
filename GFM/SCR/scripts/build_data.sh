#!/bin/bash
# Builds every SCR dataset (original and invariant arms) under
# kg-datasets/FoundationNodeKG/. CPU only, about 15 minutes.
#
#   export MAGNN_ROOT=/path/to/MAGNN/data/preprocessed     # DBLP_lp_pc_var*_train_pc, IMDB_rgcn_v*
#   export IMDB_CSV=/path/to/movie_metadata.csv
#   export IMDB_ML_SPLIT=/path/to/IMDB_ml_shared_splits.npz
#   export DBLP_RAW=/path/to/MAGNN/data/raw/DBLP            # author_label.txt, paper_author.txt, ...
#   export DBLP_SPLIT=/path/to/DBLP_pc_shared_splits.npz
#   export ACM_SRC=/path/to/HGB/ACM                         # link.dat, label.dat, label.dat.test
#   export NELL_SRC=/path/to/nell995                        # facts.txt, train.txt, valid.txt, test.txt
#   bash scripts/build_data.sh
#
# STAGES limits the datasets (default "dblp imdb_my acm nell"). Every builder
# aborts if the compiled (invariant) graphs of the variants are not identical.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
STAGES="${STAGES:-dblp imdb_my acm nell}"
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

if has_stage dblp; then
  : "${MAGNN_ROOT:?set MAGNN_ROOT}" "${DBLP_RAW:?set DBLP_RAW}" "${DBLP_SPLIT:?set DBLP_SPLIT}"
  python preprocess/build_dblp_lp.py --magnn-root "$MAGNN_ROOT"
  python preprocess/build_dblp_lp_inv.py --raw-dir "$DBLP_RAW" --shared-npz "$DBLP_SPLIT"
fi
if has_stage imdb_my; then
  : "${MAGNN_ROOT:?set MAGNN_ROOT}" "${IMDB_CSV:?set IMDB_CSV}" "${IMDB_ML_SPLIT:?set IMDB_ML_SPLIT}"
  python preprocess/build_imdb_my.py --magnn-root "$MAGNN_ROOT" --csv "$IMDB_CSV" --split "$IMDB_ML_SPLIT"
  python preprocess/build_imdb_my_inv.py
fi
if has_stage acm; then
  : "${ACM_SRC:?set ACM_SRC}"
  python preprocess/build_acm_reified.py --src "$ACM_SRC"
  python preprocess/build_inv.py --families ACM_R_
fi
if has_stage nell; then
  : "${NELL_SRC:?set NELL_SRC}"
  python preprocess/build_nell.py --src "$NELL_SRC"
  python preprocess/export_kg_negatives.py --datasets NELL_v1 NELL_v2 NELL_v3
  python preprocess/build_nell_reified.py --src "$NELL_SRC"
  python preprocess/build_inv.py --families NELL_ NELL_R_
fi
echo "datasets ready in $HERE/kg-datasets/FoundationNodeKG"

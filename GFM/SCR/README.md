# SCR on DBLP, IMDb movie–year, ACM, and NELL-995

SCR (Semantic-Conditioned Reasoning) is the graph foundation model from
[arXiv:2410.12609](https://arxiv.org/abs/2410.12609). The released `scr_3g`
checkpoint was pretrained on FB15k-237, WN18RR, and CoDEx-M. None of the
datasets below are in that set.

Each dataset has several physical variants that store the same facts in
different places. Two arms are evaluated, each in two settings:

- **Original arm.** SCR runs on each physical variant as it is.
- **Invariant arm.** Each variant is first compiled, on its own, to one
  canonical graph (`*_inv_v*`). The builders abort unless every variant
  compiles to byte-identical files.
- **Zero-shot.** The `scr_3g` weights stay frozen.
- **Fine-tune.** One checkpoint per variant, starting from `scr_3g`, tested on
  that same variant. On the invariant arm, fine-tuning is also deterministic
  (`det_rspmm.py`), and DBLP masks the label-derived `paper_in_area` edges of
  each batch. As a result the selected checkpoints are bit-identical across
  variants at a fixed seed, and Kendall-τ between variants is 1.

| dataset | variants | query | candidates |
| --- | --- | --- | --- |
| DBLP paper–venue | `v1`–`v3`: research area on paper / venue / author | `(paper, published_in, ?)` | 20 venues |
| IMDb movie–year | `v1`–`v4`: director and actor edges on the movie or its link node | `(movie, movie_has_year, ?)` | 91 years |
| ACM paper–subject (reified) | `v1`–`v3`: area node on AreaAssign / Authorship / TermAssign | `(paper, paper_has_subject, ?)` | 56 subjects |
| NELL-995 | `v1`–`v3`: athlete sport / league / stadium edges implied by the team are dropped | official test triples, both directions | 74,536 entities, filtered |
| NELL-995 (reified) | same as NELL-995, with every fact stored as a fact node | same | same (fact nodes are never candidates) |

The docstring of each `preprocess/build_*.py` describes its variants and the
checks it runs. Held-out target edges are never written into a message graph.

## Setup

```bash
bash setup_upstream.sh          # clones https://github.com/KyneWang/SCR at 5e46b54 into upstream/
pip install -r requirements.txt # install a CUDA torch build first
```

`upstream/` is the untouched SCR checkout (the `ultra` package, configs, and
`ckpts/scr_3g.pth`). If `upstream/resource/` is missing, download the SCR
resource bundle named in that repository's README.

## Data

Datasets are not stored in this repository. `scripts/build_data.sh` builds all
of them from these sources (CPU only, about 15 minutes):

| variable | used by | content |
| --- | --- | --- |
| `MAGNN_ROOT` | DBLP, IMDb | MAGNN `data/preprocessed/` (`DBLP_lp_pc_var*_train_pc`, `IMDB_rgcn_v*`) |
| `DBLP_RAW` | DBLP invariant | MAGNN `data/raw/DBLP/` (`author_label.txt`, `paper_author.txt`, ...) |
| `DBLP_SPLIT` | DBLP invariant | `DBLP_pc_shared_splits.npz`, the split shared with the GNN baselines |
| `IMDB_CSV` | IMDb | `movie_metadata.csv` |
| `IMDB_ML_SPLIT` | IMDb | `IMDB_ml_shared_splits.npz` |
| `ACM_SRC` | ACM | HGB ACM (`link.dat`, `label.dat`, `label.dat.test`) |
| `NELL_SRC` | NELL | NELL-995 (`facts.txt`, `train.txt`, `valid.txt`, `test.txt`) |

```bash
export MAGNN_ROOT=... DBLP_RAW=... DBLP_SPLIT=... IMDB_CSV=... IMDB_ML_SPLIT=... ACM_SRC=... NELL_SRC=...
bash scripts/build_data.sh                    # or STAGES="dblp acm" for a subset
```

Output: `kg-datasets/FoundationNodeKG/<dataset>/raw/`. The DBLP invariant
builder imports the compiler from `../../GNN/models/RGCN/`, the same code as
the RGCN and CMPNN invariant runs.

| builder | writes |
| --- | --- |
| `build_dblp_lp.py` | `DBLP_LP_v1-3` (all 14,328 MAGNN papers) |
| `build_dblp_lp_inv.py` | `DBLP_LP_matched_v1-3` (physical) and `DBLP_LP_inv_v1-3` (compiled), on the 13,462 papers the compiler keeps |
| `build_imdb_my.py`, `build_imdb_my_inv.py` | `IMDB_MY_v1-4`, `IMDB_MY_inv_v1-4` |
| `build_acm_reified.py` | `ACM_R_v1-3` |
| `build_nell.py`, `build_nell_reified.py` | `NELL_v1-3`, `NELL_R_v1-3` |
| `export_kg_negatives.py` | `NELL_*/raw/test_negatives.tsv` |
| `build_inv.py` | `ACM_R_inv_v1-3`, `NELL_inv_v1-3`, `NELL_R_inv_v1-3` |

## Run

```bash
bash scripts/run_original.sh     # original arm, zero-shot then fine-tune
bash scripts/run_invariant.sh    # invariant arm, zero-shot then fine-tune
python summarize.py > results/tables.md
```

Both runners take `STAGES` (a subset of `dblp imdb_my acm nell nellr`) and
skip a run whose `metrics.json` already exists, so a rerun resumes. Run one job
per GPU: two jobs on the same dataset both write `kg-datasets/.../processed/`
and collide. One 32 GB V100 is enough.

Approximate training time of one fine-tune run (one variant, one seed) on a
V100. Each stage runs 3 seeds for every variant. The invariant arm takes longer
because of the deterministic backward.

| stage | original | invariant |
| --- | --- | --- |
| `dblp` | 11 min | 16 min |
| `imdb_my` | 4 min | 8 min |
| `acm` | 15 min | 55 min |
| `nell` | 1.5 h | 2.4 h |
| `nellr` | 1.5 h | 2.1 h |

Outputs:

```
results/zs/scr_3g/<dataset>/seed<seed>/      zero-shot, both arms
results/ft/scr_3g/<dataset>/seed<seed>/      original-arm fine-tune
results/ft_inv/scr_3g/<dataset>/seed<seed>/  invariant-arm fine-tune
```

Each run writes `metrics.json` and `scores.npz`. NELL fine-tunes also keep the
selected checkpoint (`_ckpt.pt`) and `train_metrics.json`.

`summarize.py` prints, for every dataset, arm, and setting:

- performance;
- Kendall-τ between variants at the same seed, with τ@1 (top-1 agreement) and
  τ@3, plus the seed noise floor;
- train time and peak GPU memory;
- a check that the invariant fine-tune checkpoints are bit-identical.

## Recipes

| dataset | seeds | zero-shot | fine-tune (both arms) |
| --- | --- | --- | --- |
| DBLP | 1566911444, 20241017, 20251017 | `nc_zero_shot.py` | `nc_finetune(_inv).py`, 1 epoch, batch 8, validation every 300 steps, full model; invariant adds `--label-derived paper_in_area` |
| IMDb movie–year | 1024, 42, 1337 | `nc_zero_shot.py` | 5 epochs, batch 8, validation once per epoch, full model |
| ACM (reified) | 1566911444, 20241017, 20251017 | `nc_zero_shot.py --batch-size 8` | 1 epoch, batch 2, validation every 152 steps, frozen backbone |
| NELL-995 | 1024, 42, 1337 | `kg_eval.py` | `kg_finetune(_inv).py`, 1 epoch, batch 4, validation every 1000 steps |
| NELL-995 (reified) | 1024, 42, 1337 | `kg_eval.py` | 5 epochs, batch 2, validation every 560 steps |

All fine-tunes use AdamW with learning rate 5e-4 and select the checkpoint with
the best validation MRR. Before each step, the batch's target edges and their
inverses are removed from the graph. The NELL fine-tunes follow SCR's own
`train.py` recipe: frozen backbone, strict negatives, and 0.2 × the MoE loss.

DBLP reports two universes. The original zero-shot rows use
`DBLP_LP_matched_v*`, which has the same 13,462 papers and splits as the
invariant arm. The original fine-tune rows use `DBLP_LP_v*` (all 14,328 MAGNN
papers). `run_original.sh` runs zero-shot on both.

## Parity with other models

- **Splits.** The split of every dataset is fixed by its builder:
  - DBLP uses the MAGNN bundles and `DBLP_pc_shared_splits.npz`.
  - IMDb uses `IMDB_ml_shared_splits.npz`.
  - ACM uses a paper-disjoint split, stratified by subject (80/10/10, seed
    1566911444), saved in `raw/split.npz`.
  - NELL uses the official files.
- **DBLP candidates.** Each test paper is ranked against the true venue plus 3
  of the 19 negatives in `raw/negatives.npz`. The 3 are picked per seed with
  MAGNN's `subsample_test_neg_per_paper` (copied in `summarize.py`), the same
  protocol as the GNN baselines.
- **NELL candidates.** `raw/test_negatives.tsv` lists, for each test query and
  direction, the 50 filtered negatives that `kg_eval.py` scores. The list is
  identical in all twelve NELL datasets, so Kendall-τ can be computed on the
  same candidates for every model.
- **IMDb and ACM.** Every test node is scored against every label
  (`raw/candidates.txt`).

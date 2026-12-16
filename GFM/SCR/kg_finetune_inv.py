"""Invariant fine-tuning of SCR on a compiled KG-completion dataset (NELL_inv_*, NELL_R_inv_*): kg_finetune.py
(same arguments, recipe and outputs) with deterministic training (det_rspmm), so byte-identical inputs give
bit-identical checkpoints. The selected checkpoint's sha256 is added to train_metrics.json and must be equal across
inv_v1..v3 at a fixed seed. The compiled programs are minimal (no rule-derived copies of a held-out answer), so the
per-batch removal of every edge between a query's endpoints is the whole leak mask.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import det_rspmm  # noqa: E402,F401  (sets CUBLAS_WORKSPACE_CONFIG before torch initialises CUDA)
import nc_zero_shot as zs  # noqa: E402
import kg_finetune as strict  # noqa: E402


def main():
    zs.setup_paths()
    det_rspmm.install()
    strict.main()
    out = sys.argv[sys.argv.index("--out") + 1]
    import torch
    sha = det_rspmm.state_sha256(torch.load(os.path.join(out, "_ckpt.pt"), map_location="cpu",
                                                weights_only=True)["model"])
    path = os.path.join(out, "train_metrics.json")
    with open(path) as f:
        m = json.load(f)
    m.update(setting="finetune_invariant", deterministic=True, selected_state_sha256=sha)
    with open(path, "w") as f:
        json.dump(m, f, indent=2)
    print(f"selected weights sha256 {sha[:16]}")


if __name__ == "__main__":
    main()

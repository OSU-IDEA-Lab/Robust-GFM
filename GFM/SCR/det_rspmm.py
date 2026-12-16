"""Deterministic training for SCR: the rspmm backward without atomics (the lab's invariant CMPNN contract).

SCR's fused message passing (``ultra/rspmm``) computes each output row sequentially, so its forward is
deterministic, but its backward accumulates relation and input gradients with ``atomicAdd``: the float summation
order changes from run to run, and two fine-tunes on byte-identical inputs drift apart. ``install()`` keeps the
stock CUDA forward (outputs identical to zero-shot) and replaces the backward of the ``add`` aggregations
(sum / mean / spna, with distmult or transe messages) by sorted segment sums: edges are stably sorted by the
gradient's destination (input node, relation) and every segment is reduced in that fixed order by
``torch.segment_reduce``. It also enables ``torch.use_deterministic_algorithms`` so the remaining PyTorch ops
(index_select / gather backward) take their deterministic paths, and errors if any op has none.

Use ``state_sha256(model)`` to check that two runs ended with bit-identical parameters.
"""

import hashlib
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _segment_sum(values, keys, num_segments):
    import torch
    order = torch.argsort(keys, stable=True)
    sorted_keys = keys[order]
    bounds = torch.searchsorted(sorted_keys, torch.arange(num_segments + 1, device=keys.device))
    lengths = bounds.diff()
    return torch.segment_reduce(values[order], "sum", lengths=lengths, axis=0, unsafe=True)


def _deterministic_function(base, mul):
    import torch

    class Function(base):
        @staticmethod
        def backward(ctx, output_grad):
            edge_index, edge_type, edge_weight, relation, input, _output = ctx.saved_tensors
            node_in, node_out = edge_index
            g = output_grad.contiguous().index_select(0, node_in) * edge_weight.unsqueeze(-1)
            rel = relation.index_select(0, edge_type)
            x = input.index_select(0, node_out)
            if mul == "mul":
                grad_rel_e, grad_in_e = g * x, g * rel
                message = rel * x
            else:
                grad_rel_e = grad_in_e = g
                message = rel + x
            weight_grad = None
            if ctx.needs_input_grad[2]:
                weight_grad = (output_grad.index_select(0, node_in) * message).sum(-1)
            relation_grad = _segment_sum(grad_rel_e, edge_type, relation.shape[0]) \
                if ctx.needs_input_grad[3] else None
            input_grad = _segment_sum(grad_in_e, node_out, input.shape[0]) if ctx.needs_input_grad[4] else None
            return None, None, weight_grad, relation_grad, input_grad

    Function.__name__ = base.__name__ + "Deterministic"
    return Function


def patch_rspmm():
    """Replace rspmm add-aggregation backwards with sorted segment sums (no atomics)."""
    import ultra.rspmm.rspmm as rspmm
    for name, mul in (("RSPMMAddMulFunction", "mul"), ("RSPMMAddAddFunction", "add")):
        base = getattr(rspmm, name)
        if not name.endswith("Deterministic") and not base.__name__.endswith("Deterministic"):
            setattr(rspmm, name, _deterministic_function(base, mul))
    for name in ("RSPMMMinMulFunction", "RSPMMMaxMulFunction", "RSPMMMinAddFunction", "RSPMMMaxAddFunction"):
        if hasattr(rspmm, name):
            setattr(rspmm, name, _refuse(name))


def enable_torch_deterministic():
    """Turn on torch's deterministic algorithms. Call *after* SCR graph construction: IMDb-NC's
    ``ent_embeds[mask] = mean`` zero-row fill crashes under deterministic CUDA indexing."""
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def install(torch_deterministic=True):
    """Patch ultra.rspmm in place (call after nc_zero_shot.setup_paths()).

    ``torch_deterministic=False`` only patches the rspmm backward (enough for training identity) and
    leaves torch's global deterministic flag off, so SCR's one-time node-feature fill can run.
    """
    patch_rspmm()
    if torch_deterministic:
        enable_torch_deterministic()


def _refuse(name):
    from torch import autograd

    class Refused(autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            raise RuntimeError(f"{name}: min/max aggregation has no deterministic backward here (use sum / spna)")
    return Refused


def state_sha256(state):
    """sha256 over every tensor of a state dict (or module), in key order."""
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.view(-1).view(dtype=__import__("torch").uint8).numpy().tobytes() if v.numel() else b"")
    return h.hexdigest()


if __name__ == "__main__":
    # gradient check against the stock atomic kernel on a random graph
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import nc_zero_shot
    nc_zero_shot.setup_paths()
    import torch
    import ultra.rspmm.rspmm as rspmm
    torch.manual_seed(0)
    n, r, e, d = 500, 7, 5000, 96
    ei = torch.randint(0, n, (2, e), device="cuda")
    et = torch.randint(0, r, (e,), device="cuda")
    w = torch.rand(e, device="cuda")
    for mul in ("mul", "add"):
        rel = torch.randn(r, d, device="cuda", requires_grad=True)
        inp = torch.randn(n, d, device="cuda", requires_grad=True)
        out = rspmm.generalized_rspmm(ei, et, w, rel, inp, sum="add", mul=mul)
        g = torch.randn_like(out)
        ref = torch.autograd.grad(out, (rel, inp), g)
        install()
        out2 = rspmm.generalized_rspmm(ei, et, w, rel, inp, sum="add", mul=mul)
        got = torch.autograd.grad(out2, (rel, inp), g)
        got2 = torch.autograd.grad(rspmm.generalized_rspmm(ei, et, w, rel, inp, sum="add", mul=mul), (rel, inp), g)
        assert torch.equal(out, out2), "forward changed"
        for a, b, c in zip(ref, got, got2):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-4), (a - b).abs().max()
            assert torch.equal(b, c), "not bitwise reproducible"
        torch.use_deterministic_algorithms(False)
        import importlib
        importlib.reload(rspmm)
        print(f"mul={mul}: forward identical, grads match the atomic kernel, repeat bitwise identical")

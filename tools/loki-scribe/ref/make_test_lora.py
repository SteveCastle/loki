"""Random Qwen4 test LoRAs in loki-scribe's format (GGUF tensor layout, see src/lora.rs), written with the reference
safetensors library so the Rust reader is checked against an independent writer.

  python make_test_lora.py MODEL.gguf OUT.safetensors [--rank 16] [--alpha A] [--targets attn_q,...] [--layers 0,3]
                           [--b-std 0.02] [--zero-b] [--dtype bf16|f32] [--seed 0]

Keys `blk.{L}.{tensor}.lora_a` [r, K] and `.lora_b` [N, r] for every layer that has the base weight
`blk.{L}.{tensor}.weight` (shapes read from the GGUF); metadata lora_alpha / rank / loki. A ~ N(0, 1/K) (so A x has
unit scale), B ~ N(0, b_std^2), or B = 0 with --zero-b (the LoRA must then change nothing).
Needs torch, safetensors and llama.cpp's gguf-py (found at ../../../../llama.cpp/gguf-py or via GGUF_PY).
"""
import argparse
import json
import os
import sys

DEFAULT_TARGETS = "attn_q,attn_k,attn_v,attn_output,attn_qkv_gate,ssm_beta_alpha,ssm_out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--targets", default=DEFAULT_TARGETS)
    ap.add_argument("--layers", default=None, help="comma list (default: all trunk layers)")
    ap.add_argument("--b-std", type=float, default=0.02)
    ap.add_argument("--zero-b", action="store_true")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "f32"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    gp = os.environ.get("GGUF_PY", r"C:\Users\steph\dev\llama.cpp\gguf-py")
    sys.path.insert(0, gp)
    import torch
    from gguf import GGUFReader
    from safetensors.torch import save_file

    r = GGUFReader(a.model)
    n_block = int(r.fields["qwen4exp.block_count"].parts[-1][0])
    nextn = int(r.fields["qwen4exp.nextn_predict_layers"].parts[-1][0]) if "qwen4exp.nextn_predict_layers" in r.fields else 0
    n_layer = n_block - nextn
    shapes = {t.name: (int(t.shape[1]), int(t.shape[0])) for t in r.tensors if len(t.shape) == 2}  # name -> (N, K)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(n_layer))
    targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    g = torch.Generator().manual_seed(a.seed)
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    out = {}
    for l in layers:
        for t in targets:
            name = f"blk.{l}.{t}.weight"
            if name not in shapes:
                continue
            n, k = shapes[name]
            A = torch.randn(a.rank, k, generator=g) / k ** 0.5
            B = torch.zeros(n, a.rank) if a.zero_b else torch.randn(n, a.rank, generator=g) * a.b_std
            out[f"blk.{l}.{t}.lora_a"] = A.to(dt).contiguous()
            out[f"blk.{l}.{t}.lora_b"] = B.to(dt).contiguous()
    if not out:
        sys.exit("no tensors matched")
    alpha = a.alpha if a.alpha is not None else float(a.rank)
    meta = {"loki": json.dumps({"tool": "make_test_lora.py", "seed": a.seed, "b_std": 0.0 if a.zero_b else a.b_std}),
            "lora_alpha": str(alpha), "rank": str(a.rank)}
    save_file(out, a.out, metadata=meta)
    print(f"{a.out}: {len(out) // 2} projections, rank {a.rank}, alpha {alpha}", file=sys.stderr)


if __name__ == "__main__":
    main()

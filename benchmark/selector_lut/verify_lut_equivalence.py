from __future__ import annotations

import argparse
import os
import sys

import torch


RETRO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if RETRO_ROOT not in sys.path:
    sys.path.insert(0, RETRO_ROOT)

from selector_probe_recorder import (  # noqa: E402
    _as_lut_scores,
    _direct_ternary_lut_scores,
    _signexp_b2_ternary,
    _truncate_float_keep_topn,
)


def run_case(
    *,
    device: torch.device,
    dtype_name: str,
    group_size: int,
    num_heads: int,
    num_tokens: int,
    head_dim: int,
    topk: int,
) -> dict[str, float]:
    torch.manual_seed(1234 + group_size + (0 if dtype_name == "fp16" else 1000))
    query = torch.randn(num_heads, head_dim, device=device, dtype=torch.float32)
    keys = torch.randn(num_tokens, head_dim, device=device, dtype=torch.float32) * 4.0
    keys[: min(16, num_tokens), : min(16, head_dim)] = torch.linspace(
        -3.0,
        3.0,
        steps=min(16, num_tokens) * min(16, head_dim),
        device=device,
        dtype=torch.float32,
    ).view(min(16, num_tokens), min(16, head_dim))

    ternary = _signexp_b2_ternary(keys, dtype_name)
    dense = torch.matmul(
        query,
        _truncate_float_keep_topn(keys, 2, dtype_name).transpose(0, 1),
    ) * 0.5
    direct = _direct_ternary_lut_scores(query, ternary, group_size)
    as_scores = _as_lut_scores(query, ternary, group_size)

    direct_err = float(torch.max(torch.abs(direct - dense)).item())
    as_err = float(torch.max(torch.abs(as_scores - dense)).item())
    pair_err = float(torch.max(torch.abs(as_scores - direct)).item())

    k = min(int(topk), int(num_tokens))
    dense_topk = torch.topk(dense, k=k, dim=-1).indices
    direct_topk = torch.topk(direct, k=k, dim=-1).indices
    as_topk = torch.topk(as_scores, k=k, dim=-1).indices

    def overlap(a: torch.Tensor, b: torch.Tensor) -> float:
        values = []
        for h in range(a.shape[0]):
            aset = set(int(x) for x in a[h].detach().cpu().tolist())
            bset = set(int(x) for x in b[h].detach().cpu().tolist())
            values.append(len(aset & bset) / float(k))
        return float(sum(values) / len(values))

    return {
        "direct_err": direct_err,
        "as_err": as_err,
        "as_direct_err": pair_err,
        "direct_topk_overlap": overlap(dense_topk, direct_topk),
        "as_topk_overlap": overlap(dense_topk, as_topk),
        "as_direct_topk_overlap": overlap(direct_topk, as_topk),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtypes", type=str, default="fp16,bf16")
    parser.add_argument("--group-sizes", type=str, default="4,8")
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-tokens", type=int, default=257)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--score-tol", type=float, default=1e-4)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtypes = [x.strip().lower() for x in args.dtypes.split(",") if x.strip()]
    group_sizes = [int(x.strip()) for x in args.group_sizes.split(",") if x.strip()]
    failures = []
    for dtype_name in dtypes:
        for group_size in group_sizes:
            result = run_case(
                device=device,
                dtype_name=dtype_name,
                group_size=group_size,
                num_heads=args.num_heads,
                num_tokens=args.num_tokens,
                head_dim=args.head_dim,
                topk=args.topk,
            )
            print(
                "dtype={dtype} g={g} direct_err={direct_err:.6g} "
                "as_err={as_err:.6g} as_direct_err={as_direct_err:.6g} "
                "direct_topk_overlap={direct_topk_overlap:.6f} "
                "as_topk_overlap={as_topk_overlap:.6f} "
                "as_direct_topk_overlap={as_direct_topk_overlap:.6f}".format(
                    dtype=dtype_name,
                    g=group_size,
                    **result,
                )
            )
            if (
                result["direct_err"] > args.score_tol
                or result["as_err"] > args.score_tol
                or result["as_direct_err"] > args.score_tol
            ):
                failures.append((dtype_name, group_size, result))

    if failures:
        raise SystemExit(f"LUT equivalence failed: {failures}")
    print("selector LUT equivalence passed")


if __name__ == "__main__":
    main()

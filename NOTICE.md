# Attribution Notice

## Upstream foundation

This repository is derived from Microsoft Research's
[RetrievalAttention / RetroInfer](https://github.com/microsoft/RetrievalAttention)
project. The inherited source code, architecture image, documentation fragments,
and build system remain attributable to their original authors and are covered by
the repository's MIT license.

The fork is independent and is not sponsored, endorsed, or maintained by
Microsoft.

## SignExp derivative work

The following additions and modifications are maintained by
[LLYniku](https://github.com/LLYniku):

- the SignExp low-bit key proxy and shared/per-head selector variants;
- sink/generated-token retention and RetroInfer budget-matching logic;
- GPU-only SignExp execution paths and Triton/CUDA selector, union, gather, LUT,
  and local Top-M experiments;
- ExactTopK, Quest, SelfIndex, SignOnly, answer-oracle, and static-mask controls;
- LongBench, RULER, reasoning, parity, budget, visibility, and answer-mass
  evaluation tooling;
- the reconstructed and documented experiment history after the pinned upstream
  baseline.

The precise source boundary can be inspected with:

```bash
git diff official-baseline..stable/sys7-20260622
```

## Third-party components

Some files are adapted from or integrate with other open-source projects,
including FlashAttention, FlashInfer, CUTLASS, MInference, XAttention,
Self-Indexing, Quest, MagicPIG, LongBench, RULER, and Qwen2.5-Math. File-level
comments and the respective dependency repositories provide additional
attribution and license information.

Do not remove upstream copyright notices or imply that the complete RetroInfer
system was authored by this fork's maintainer.

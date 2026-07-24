# SignExp Sparse Attention: Responsible Use FAQ

## What is this project?

SignExp Sparse Attention is an experimental long-context LLM inference fork built
on Microsoft RetroInfer/RetrievalAttention. It studies low-bit key proxies,
query-aware sparse token selection, compact KV gathering, and GPU kernel
optimization.

## Who maintains it?

The SignExp modifications are maintained by
[LLYniku](https://github.com/LLYniku). The RetroInfer/RetrievalAttention
foundation belongs to its original authors. This is not an official Microsoft
project.

## What is it intended for?

- sparse-attention and long-context inference research;
- controlled comparison of selector mechanisms;
- CUDA/Triton kernel prototyping;
- reproducibility, auditing, and education.

It has not been validated as a production inference service.

## How is it evaluated?

The repository includes LongBench, RULER, and reasoning runners plus
selected-token parity, budget, visible-token, answer-mass, EOS, and kernel timing
audits. Hardware, model, dtype, context length, token budget, generation length,
and EOS policy materially affect results and should always be reported.

## What are the important limitations?

- Sparse selection can omit relevant context and change model outputs.
- Some experimental backends are approximate or fail strict selected-token
  parity.
- A kernel-level speedup does not imply an end-to-end generation speedup.
- Answer-token mass is a diagnostic, not a sufficient quality metric.
- Oracle methods may use gold answers or dense attention and are not deployable.
- The underlying model can still produce harmful, false, or biased content.

## How should results be communicated?

Distinguish the upstream RetroInfer contribution from the SignExp derivative
work. Report exact evaluation conditions and avoid general speed or quality
claims unless the checked-in results reproduce them. The label
`stable/sys7-20260622` means a stable retained source snapshot, not production
readiness or universal superiority.

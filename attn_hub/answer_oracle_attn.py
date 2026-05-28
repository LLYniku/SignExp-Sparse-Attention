import math

import torch
import torch.nn.functional as F

from .full_attn import full_decode_attn
from .signexpglobal_attn import (
    _all_rows_retro_default_full_fallback,
    _repeat_kv,
    _retro_retrieval_budget_tokens,
    _signexpglobal_forced_indices_and_budget,
    _signexpglobal_retro_default_forced_indices_and_budget,
)


def _oracle_token_type(idx: int, prompt_len: int, forced: set[int], answer: set[int], filler_role: str) -> str:
    idx = int(idx)
    if idx >= int(prompt_len):
        return "generated"
    if idx in answer:
        return "answer"
    if idx in forced:
        if idx < 4:
            return "sink"
        return "fixed"
    return filler_role


def _build_oracle_mask_for_head(
    *,
    probs: torch.Tensor,
    prompt_len: int,
    cur_len: int,
    effective_budget: int,
    forced_indices: list[int],
    answer_positions: list[int],
    mode: str,
    random_seed: int,
    layer_idx: int,
    head_idx: int,
    generated_count: int,
) -> tuple[torch.Tensor, dict[int, str], dict[int, int]]:
    forced = {int(x) for x in forced_indices if 0 <= int(x) < int(cur_len)}
    answer = {int(x) for x in answer_positions if 0 <= int(x) < int(prompt_len)}
    fixed_answer = set(forced) | set(answer)
    if int(effective_budget) < len(fixed_answer):
        raise RuntimeError(
            f"answer oracle budget too small: effective_budget={effective_budget}, "
            f"forced+answer={len(fixed_answer)}"
        )

    selected = torch.zeros((cur_len,), dtype=torch.bool, device=probs.device)
    if fixed_answer:
        selected[list(sorted(fixed_answer))] = True

    filler_k = int(effective_budget) - len(fixed_answer)
    candidate = [
        pos
        for pos in range(int(prompt_len))
        if pos not in forced and pos not in answer
    ]
    roles: dict[int, str] = {}
    ranks: dict[int, int] = {}
    for pos in forced:
        roles[pos] = "fixed"
        ranks[pos] = 0
    for pos in answer:
        roles[pos] = "answer"
        ranks[pos] = 0

    if filler_k > 0 and candidate:
        candidate_tensor = torch.tensor(candidate, dtype=torch.long, device=probs.device)
        values = probs.index_select(0, candidate_tensor)
        if mode == "lowmass":
            k = min(filler_k, candidate_tensor.numel())
            order = torch.topk(values, k=k, largest=False, sorted=True).indices
            role = "lowmass_filler"
        elif mode == "highmass":
            k = min(filler_k, candidate_tensor.numel())
            order = torch.topk(values, k=k, largest=True, sorted=True).indices
            role = "highmass_filler"
        elif mode == "random":
            gen = torch.Generator(device=probs.device)
            gen.manual_seed(
                int(random_seed)
                + int(layer_idx) * 100000
                + int(head_idx) * 1000
                + int(generated_count)
            )
            order = torch.randperm(candidate_tensor.numel(), generator=gen, device=probs.device)
            role = "random_filler"
        else:
            raise ValueError(f"Unsupported answer oracle mode: {mode}")
        chosen = candidate_tensor.index_select(0, order[: min(filler_k, candidate_tensor.numel())])
        selected.index_fill_(0, chosen, True)
        for rank, pos in enumerate(chosen.detach().cpu().tolist(), start=1):
            roles[int(pos)] = role
            ranks[int(pos)] = rank
    return selected, roles, ranks


def _build_vectorized_low_or_high_oracle_masks(
    *,
    probs: torch.Tensor,
    prompt_len: int,
    cur_len: int,
    effective_budget: int,
    forced_indices: list[int],
    answer_positions: list[int],
    mode: str,
) -> tuple[torch.Tensor, list[dict[int, str]], list[dict[int, int]]]:
    if mode not in {"lowmass", "highmass"}:
        raise ValueError(f"Unsupported vectorized oracle mode: {mode}")
    forced = {int(x) for x in forced_indices if 0 <= int(x) < int(cur_len)}
    answer = {int(x) for x in answer_positions if 0 <= int(x) < int(prompt_len)}
    fixed_answer = set(forced) | set(answer)
    if int(effective_budget) < len(fixed_answer):
        raise RuntimeError(
            f"answer oracle budget too small: effective_budget={effective_budget}, "
            f"forced+answer={len(fixed_answer)}"
        )

    num_heads = int(probs.shape[0])
    selected = torch.zeros((num_heads, int(cur_len)), dtype=torch.bool, device=probs.device)
    if fixed_answer:
        fixed_tensor = torch.tensor(sorted(fixed_answer), dtype=torch.long, device=probs.device)
        selected[:, fixed_tensor] = True

    filler_k = int(effective_budget) - len(fixed_answer)
    candidate_mask = torch.zeros((int(cur_len),), dtype=torch.bool, device=probs.device)
    if prompt_len > 0:
        candidate_mask[: int(prompt_len)] = True
    if fixed_answer:
        candidate_mask[fixed_tensor] = False
    candidate_count = int(candidate_mask.sum().item())

    chosen_by_head: list[list[int]] = [[] for _ in range(num_heads)]
    if filler_k > 0 and candidate_count > 0:
        k = min(int(filler_k), int(candidate_count))
        scores = probs[:, : int(cur_len)].clone()
        if mode == "lowmass":
            scores[:, ~candidate_mask] = float("inf")
            chosen = torch.topk(scores, k=k, dim=-1, largest=False, sorted=True).indices
            role = "lowmass_filler"
        else:
            scores[:, ~candidate_mask] = -float("inf")
            chosen = torch.topk(scores, k=k, dim=-1, largest=True, sorted=True).indices
            role = "highmass_filler"
        selected.scatter_(1, chosen, True)
        chosen_by_head = [
            [int(x) for x in row]
            for row in chosen.detach().cpu().tolist()
        ]
    else:
        role = "lowmass_filler" if mode == "lowmass" else "highmass_filler"

    role_by_head: list[dict[int, str]] = []
    rank_by_head: list[dict[int, int]] = []
    for head_idx in range(num_heads):
        roles: dict[int, str] = {}
        ranks: dict[int, int] = {}
        for pos in forced:
            roles[pos] = "fixed"
            ranks[pos] = 0
        for pos in answer:
            roles[pos] = "answer"
            ranks[pos] = 0
        for rank, pos in enumerate(chosen_by_head[head_idx], start=1):
            roles[int(pos)] = role
            ranks[int(pos)] = rank
        role_by_head.append(roles)
        rank_by_head.append(ranks)
    return selected, role_by_head, rank_by_head


def _build_random_shared_oracle_masks(
    *,
    prompt_len: int,
    cur_len: int,
    effective_budget: int,
    forced_indices: list[int],
    answer_positions: list[int],
    random_seed: int,
    layer_idx: int,
    num_heads: int,
    share_scope: str,
    device,
) -> tuple[torch.Tensor, list[dict[int, str]], list[dict[int, int]], dict[str, int | str]]:
    if share_scope not in {"perhead", "global", "layer"}:
        raise ValueError(f"Unsupported random shared scope: {share_scope}")
    forced = {int(x) for x in forced_indices if 0 <= int(x) < int(cur_len)}
    answer = {int(x) for x in answer_positions if 0 <= int(x) < int(prompt_len)}
    fixed_answer = set(forced) | set(answer)
    if int(effective_budget) < len(fixed_answer):
        raise RuntimeError(
            f"answer oracle random shared budget too small: effective_budget={effective_budget}, "
            f"forced+answer={len(fixed_answer)}"
        )

    forced_prompt = {idx for idx in forced if idx < int(prompt_len)}
    fixed_prompt = set(forced_prompt) | set(answer)
    candidate = [
        pos
        for pos in range(int(prompt_len))
        if pos not in fixed_prompt
    ]
    candidate_tensor = torch.tensor(candidate, dtype=torch.long, device=device)
    selected = torch.zeros((int(num_heads), int(cur_len)), dtype=torch.bool, device=device)
    if fixed_answer:
        selected[:, torch.tensor(sorted(fixed_answer), dtype=torch.long, device=device)] = True
    filler_k = max(0, int(effective_budget) - len(fixed_answer))
    filler_k = min(filler_k, int(candidate_tensor.numel()))

    chosen_by_head: list[list[int]] = [[] for _ in range(int(num_heads))]
    if filler_k > 0 and candidate_tensor.numel() > 0:
        if share_scope == "global":
            seed_base = int(random_seed)
            gen = torch.Generator(device=device)
            gen.manual_seed(seed_base)
            order = torch.randperm(candidate_tensor.numel(), generator=gen, device=device)
            chosen = candidate_tensor.index_select(0, order[:filler_k])
            selected[:, chosen] = True
            chosen_list = [int(x) for x in chosen.detach().cpu().tolist()]
            chosen_by_head = [chosen_list for _ in range(int(num_heads))]
        elif share_scope == "layer":
            seed_base = int(random_seed) + int(layer_idx) * 100000
            gen = torch.Generator(device=device)
            gen.manual_seed(seed_base)
            order = torch.randperm(candidate_tensor.numel(), generator=gen, device=device)
            chosen = candidate_tensor.index_select(0, order[:filler_k])
            selected[:, chosen] = True
            chosen_list = [int(x) for x in chosen.detach().cpu().tolist()]
            chosen_by_head = [chosen_list for _ in range(int(num_heads))]
        else:
            for head_idx in range(int(num_heads)):
                seed_base = int(random_seed) + int(layer_idx) * 100000 + int(head_idx) * 1000
                gen = torch.Generator(device=device)
                gen.manual_seed(seed_base)
                order = torch.randperm(candidate_tensor.numel(), generator=gen, device=device)
                chosen = candidate_tensor.index_select(0, order[:filler_k])
                selected[head_idx].index_fill_(0, chosen, True)
                chosen_by_head[head_idx] = [int(x) for x in chosen.detach().cpu().tolist()]

    role_by_head: list[dict[int, str]] = []
    rank_by_head: list[dict[int, int]] = []
    for head_idx in range(int(num_heads)):
        roles: dict[int, str] = {}
        ranks: dict[int, int] = {}
        for pos in forced:
            roles[pos] = "fixed"
            ranks[pos] = 0
        for pos in answer:
            roles[pos] = "answer"
            ranks[pos] = 0
        for rank, pos in enumerate(chosen_by_head[head_idx], start=1):
            roles[int(pos)] = "random_filler"
            ranks[int(pos)] = rank
        role_by_head.append(roles)
        rank_by_head.append(ranks)

    all_random = set()
    for row in chosen_by_head:
        all_random.update(int(x) for x in row)
    candidate_audit = {
        "share_scope": share_scope,
        "random_seed": int(random_seed),
        "prompt_len": int(prompt_len),
        "fixed_prompt_count": int(len(fixed_prompt)),
        "answer_token_count": int(len(answer)),
        "sink_count": int(sum(1 for x in fixed_prompt if x < 4)),
        "local_recent_static_count": int(sum(1 for x in fixed_prompt if x >= 4 and x not in answer)),
        "candidate_pool_count": int(len(candidate)),
        "random_filler_unique_count": int(len(all_random)),
        "random_intersects_fixed_prompt_count": int(len(all_random & fixed_prompt)),
        "random_intersects_answer_count": int(len(all_random & answer)),
        "random_intersects_sink_count": int(sum(1 for x in all_random if x < 4)),
        "random_intersects_generated_count": int(sum(1 for x in all_random if x >= int(prompt_len))),
        "candidate_pool_status": "ok",
    }
    return selected, role_by_head, rank_by_head, candidate_audit


def _build_answer_share_max_shared_masks(
    *,
    probs: torch.Tensor,
    prompt_len: int,
    cur_len: int,
    effective_budget: int,
    forced_indices: list[int],
    answer_positions: list[int],
    mode: str,
    meanmax_lambda: float,
) -> tuple[torch.Tensor, list[dict[int, str]], list[dict[int, int]], dict[str, dict[int, float]]]:
    if mode not in {"sum_min", "meanmax_min"}:
        raise ValueError(f"Unsupported answer-share oracle mode: {mode}")

    forced = {int(x) for x in forced_indices if 0 <= int(x) < int(cur_len)}
    answer = {int(x) for x in answer_positions if 0 <= int(x) < int(prompt_len)}
    base = set(forced) | set(answer)
    if int(effective_budget) < len(base):
        raise RuntimeError(
            f"answer-share oracle budget too small: effective_budget={effective_budget}, "
            f"fixed+answer={len(base)}"
        )

    num_heads = int(probs.shape[0])
    selected_one = torch.zeros((int(cur_len),), dtype=torch.bool, device=probs.device)
    if base:
        base_tensor = torch.tensor(sorted(base), dtype=torch.long, device=probs.device)
        selected_one.index_fill_(0, base_tensor, True)

    candidate_mask = torch.zeros((int(cur_len),), dtype=torch.bool, device=probs.device)
    if prompt_len > 0:
        candidate_mask[: int(prompt_len)] = True
    if base:
        candidate_mask[base_tensor] = False

    head_sum = probs[:, : int(cur_len)].sum(dim=0)
    head_mean = probs[:, : int(cur_len)].mean(dim=0)
    head_max = probs[:, : int(cur_len)].max(dim=0).values
    if mode == "sum_min":
        selector_cost = head_sum.clone()
        filler_role = "lowest_sum_mass"
    else:
        selector_cost = head_mean + float(meanmax_lambda) * head_max
        filler_role = "lowest_meanmax_mass"

    filler_k = int(effective_budget) - len(base)
    chosen_list: list[int] = []
    if filler_k > 0:
        candidate_count = int(candidate_mask.sum().item())
        if candidate_count <= 0:
            raise RuntimeError("answer-share oracle has no candidate tokens for filler selection")
        k = min(int(filler_k), int(candidate_count))
        masked_cost = selector_cost.clone()
        masked_cost[~candidate_mask] = float("inf")
        chosen = torch.topk(masked_cost, k=k, largest=False, sorted=True).indices
        selected_one.index_fill_(0, chosen, True)
        chosen_list = [int(x) for x in chosen.detach().cpu().tolist()]

    selected = selected_one.unsqueeze(0).expand(num_heads, -1).clone()
    shared_roles: dict[int, str] = {}
    shared_ranks: dict[int, int] = {}
    for pos in forced:
        shared_roles[pos] = "fixed"
        shared_ranks[pos] = 0
    for pos in answer:
        shared_roles[pos] = "answer"
        shared_ranks[pos] = 0
    for rank, pos in enumerate(chosen_list, start=1):
        shared_roles[int(pos)] = filler_role
        shared_ranks[int(pos)] = rank

    selected_positions = torch.nonzero(selected_one, as_tuple=False).squeeze(-1)
    cost_maps: dict[str, dict[int, float]] = {
        "sum": {},
        "mean": {},
        "max": {},
        "selector": {},
    }
    for pos in selected_positions.detach().cpu().tolist():
        pos = int(pos)
        cost_maps["sum"][pos] = float(head_sum[pos].item())
        cost_maps["mean"][pos] = float(head_mean[pos].item())
        cost_maps["max"][pos] = float(head_max[pos].item())
        cost_maps["selector"][pos] = float(selector_cost[pos].item())

    role_by_head = [dict(shared_roles) for _ in range(num_heads)]
    rank_by_head = [dict(shared_ranks) for _ in range(num_heads)]
    return selected, role_by_head, rank_by_head, cost_maps


def _record_answer_oracle_visible_audit(
    *,
    full_attn_cache,
    probs: torch.Tensor,
    selected_mask: torch.Tensor,
    role_by_head: list[dict[int, str]],
    rank_by_head: list[dict[int, int]],
    layer_idx: int,
    prompt_len: int,
    generated_count: int,
    effective_budget: int,
    forced_indices: list[int],
    answer_positions: list[int],
    mode: str,
    score_note: str,
    cost_maps: dict[str, dict[int, float]] | None = None,
    candidate_audit: dict[str, int | str] | None = None,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    step_idx = max(0, int(generated_count) - 1)
    if recorder is None or not recorder.wants_step(step_idx):
        return

    with torch.no_grad():
        prompt_len = max(0, min(int(prompt_len), int(probs.shape[-1])))
        forced = {int(x) for x in forced_indices}
        answer = {int(x) for x in answer_positions}
        filler_role = {
            "lowmass": "lowmass_filler",
            "highmass": "highmass_filler",
            "random": "random_filler",
            "random_perhead_static": "random_filler",
            "random_global_shared": "random_filler",
            "random_layer_shared": "random_filler",
            "sum_min": "lowest_sum_mass",
            "meanmax_min": "lowest_meanmax_mass",
        }[mode]
        for head_idx in range(probs.shape[0]):
            mask = selected_mask[head_idx].to(torch.bool)
            token_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            token_ids, _ = torch.sort(token_ids)
            weights = probs[head_idx].index_select(0, token_ids)
            token_list = [int(x) for x in token_ids.detach().cpu().tolist()]
            token_types = [
                _oracle_token_type(pos, prompt_len, forced, answer, filler_role)
                for pos in token_list
            ]
            roles = [
                role_by_head[head_idx].get(pos, token_types[i])
                for i, pos in enumerate(token_list)
            ]
            ranks = [int(rank_by_head[head_idx].get(pos, 0)) for pos in token_list]
            selected_softmax_mass = float(weights.sum().item())
            answer_mass = float(
                sum(
                    float(weights[i].item())
                    for i, pos in enumerate(token_list)
                    if pos in answer
                )
            )
            filler_weights = [
                float(weights[i].item())
                for i, role in enumerate(roles)
                if role == filler_role
            ]
            fixed_mass = float(
                sum(
                    float(weights[i].item())
                    for i, role in enumerate(roles)
                    if role == "fixed"
                )
            )
            filler_mass = float(sum(filler_weights))
            cost_maps = cost_maps or {}
            selected_cost_sum = [
                float(cost_maps.get("sum", {}).get(pos, 0.0))
                for pos in token_list
            ]
            selected_cost_mean = [
                float(cost_maps.get("mean", {}).get(pos, 0.0))
                for pos in token_list
            ]
            selected_cost_max = [
                float(cost_maps.get("max", {}).get(pos, 0.0))
                for pos in token_list
            ]
            selected_selector_cost = [
                float(cost_maps.get("selector", {}).get(pos, 0.0))
                for pos in token_list
            ]
            recorder.record(
                method_family=f"answer_oracle_{mode}_shared",
                decode_step=step_idx,
                layer_idx=layer_idx,
                group_idx=head_idx,
                kv_head_idx=head_idx,
                head_start=head_idx,
                visible_tokens=int(token_ids.numel()),
                selected_token_ids=token_list,
                selected_token_types=token_types,
                selected_token_weights_mean=weights.detach().cpu().tolist(),
                generated_count=generated_count,
                retrieval_clusters=[],
                score_note=score_note,
                extra_metrics={
                    "selected_softmax_mass": selected_softmax_mass,
                    "target_visible_count": int(effective_budget),
                    "actual_visible_count": int(token_ids.numel()),
                    "answer_positions": [int(x) for x in sorted(answer)],
                    "answer_count": int(sum(1 for pos in token_list if pos in answer)),
                    "fixed_count": int(sum(1 for role in roles if role == "fixed")),
                    "filler_count": int(sum(1 for role in roles if role == filler_role)),
                    "duplicate_count": 0,
                    "answer_mass": answer_mass,
                    "fixed_mass": fixed_mass,
                    "filler_mass": filler_mass,
                    "ans_mass_share": answer_mass / selected_softmax_mass if selected_softmax_mass > 0 else 0.0,
                    "filler_mean_attn": sum(filler_weights) / len(filler_weights) if filler_weights else 0.0,
                    "filler_max_attn": max(filler_weights) if filler_weights else 0.0,
                    "selected_token_oracle_roles": roles,
                    "selected_token_oracle_ranks": ranks,
                    "selected_token_cost_sum_heads": selected_cost_sum,
                    "selected_token_cost_mean_heads": selected_cost_mean,
                    "selected_token_cost_max_heads": selected_cost_max,
                    "selected_token_selector_cost": selected_selector_cost,
                    "oracle_mode": str(mode),
                    **(candidate_audit or {}),
                },
            )


def _answer_oracle_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
    mode: str,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    retrieval_ratio = float(oracle_config.get("retrieval_budget", 0.018))
    retro_default_budget_match = bool(oracle_config.get("retro_default_budget_match", False))
    prompt_lengths_for_fallback = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_fallback is not None and retro_default_budget_match:
        prompt_lengths_for_fallback = prompt_lengths_for_fallback.to(
            valid_len.device if torch.is_tensor(valid_len) else query_states.device
        )
        valid_len_for_fallback = valid_len if torch.is_tensor(valid_len) else torch.full(
            (prompt_lengths_for_fallback.numel(),),
            int(valid_len),
            dtype=torch.int32,
            device=prompt_lengths_for_fallback.device,
        )
        if _all_rows_retro_default_full_fallback(
            prompt_lengths=prompt_lengths_for_fallback,
            valid_len=valid_len_for_fallback,
            retrieval_budget=retrieval_ratio,
        ):
            return full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache)

    query_states = query_states.transpose(1, 2).contiguous()
    key_states = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_states = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()

    num_heads = query_states.shape[1]
    num_kv_heads = key_states.shape[1]
    key_states = _repeat_kv(key_states, num_heads // num_kv_heads)
    value_states = _repeat_kv(value_states, num_heads // num_kv_heads)

    head_dim = query_states.shape[-1]
    attn_scores = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(head_dim)
    min_value = torch.tensor(
        torch.finfo(attn_scores.dtype).min,
        dtype=attn_scores.dtype,
        device=attn_scores.device,
    )

    bsz = query_states.shape[0]
    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full(
            (bsz,), max_valid_len, dtype=torch.int32, device=query_states.device
        )
    prompt_lengths = prompt_lengths.to(query_states.device)
    valid_len = valid_len.to(query_states.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=query_states.device
    )

    output_rows = []
    gen_keep = int(oracle_config.get("gen_keep", 1024))
    preserve_mode = str(oracle_config.get("preserve_mode", "retro_sink4_comp_gen"))
    random_seed = int(oracle_config.get("random_seed", 20260527))
    meanmax_lambda = float(oracle_config.get("meanmax_lambda", 1.0))

    answer_positions_by_sample = oracle_config.get("answer_positions_by_sample")
    if answer_positions_by_sample is None:
        answer_positions_by_sample = [oracle_config.get("answer_positions", []) for _ in range(bsz)]

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = int(prompt_lengths[bdx].item())
        prompt_len = max(0, min(prompt_len, cur_len))
        generated_count = max(0, cur_len - prompt_len)
        if retro_default_budget_match:
            (
                forced_indices,
                effective_budget,
                _static_compensation,
                _gen_visible_tokens,
                _,
                _budget_components,
            ) = _signexpglobal_retro_default_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_budget=retrieval_ratio,
                preserve_mode=preserve_mode,
            )
        else:
            retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
            forced_indices, effective_budget, _static_compensation, _gen_visible_tokens, _ = (
                _signexpglobal_forced_indices_and_budget(
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    retrieval_tokens=retrieval_tokens,
                    gen_keep=gen_keep,
                    preserve_mode=preserve_mode,
                )
            )

        answer_positions = [
            int(x)
            for x in answer_positions_by_sample[bdx]
            if 0 <= int(x) < prompt_len
        ]
        if not answer_positions:
            raise RuntimeError("answer oracle requires non-empty answer_positions")

        cur_scores = attn_scores[bdx : bdx + 1, :, :, :cur_len]
        full_probs = F.softmax(cur_scores[0, :, 0].to(torch.float32), dim=-1)
        cost_maps = None
        candidate_audit = None
        if mode in {"sum_min", "meanmax_min"}:
            selected_mask, role_by_head, rank_by_head, cost_maps = _build_answer_share_max_shared_masks(
                probs=full_probs,
                prompt_len=prompt_len,
                cur_len=cur_len,
                effective_budget=int(effective_budget),
                forced_indices=forced_indices,
                answer_positions=answer_positions,
                mode=mode,
                meanmax_lambda=meanmax_lambda,
            )
        elif mode in {"lowmass", "highmass"}:
            selected_mask, role_by_head, rank_by_head = _build_vectorized_low_or_high_oracle_masks(
                probs=full_probs,
                prompt_len=prompt_len,
                cur_len=cur_len,
                effective_budget=int(effective_budget),
                forced_indices=forced_indices,
                answer_positions=answer_positions,
                mode=mode,
            )
        elif mode in {"random_global_shared", "random_layer_shared", "random_perhead_static"}:
            share_scope = {
                "random_global_shared": "global",
                "random_layer_shared": "layer",
                "random_perhead_static": "perhead",
            }[mode]
            selected_mask, role_by_head, rank_by_head, candidate_audit = _build_random_shared_oracle_masks(
                prompt_len=prompt_len,
                cur_len=cur_len,
                effective_budget=int(effective_budget),
                forced_indices=forced_indices,
                answer_positions=answer_positions,
                random_seed=random_seed,
                layer_idx=int(layer_idx),
                num_heads=int(num_heads),
                share_scope=share_scope,
                device=query_states.device,
            )
        else:
            selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
            role_by_head: list[dict[int, str]] = []
            rank_by_head: list[dict[int, int]] = []
            for head_idx in range(num_heads):
                mask, roles, ranks = _build_oracle_mask_for_head(
                    probs=full_probs[head_idx],
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    effective_budget=int(effective_budget),
                    forced_indices=forced_indices,
                    answer_positions=answer_positions,
                    mode=mode,
                    random_seed=random_seed,
                    layer_idx=int(layer_idx),
                    head_idx=int(head_idx),
                    generated_count=int(generated_count),
                )
                selected_mask[head_idx] = mask
                role_by_head.append(roles)
                rank_by_head.append(ranks)

        _record_answer_oracle_visible_audit(
            full_attn_cache=full_attn_cache,
            probs=full_probs,
            selected_mask=selected_mask,
            role_by_head=role_by_head,
            rank_by_head=rank_by_head,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=generated_count,
            effective_budget=int(effective_budget),
            forced_indices=forced_indices,
            answer_positions=answer_positions,
            mode=mode,
            score_note=(
                f"answer oracle {mode}: force gold answer tokens, match SignExpGlobalSink4CompOptimized visible count, "
                "and fill remaining prompt budget by full-attention probability."
            ),
            cost_maps=cost_maps,
            candidate_audit=candidate_audit,
        )

        masked_scores = cur_scores.clone()
        masked_scores[~selected_mask.unsqueeze(0).unsqueeze(2)] = min_value
        masked_probs = F.softmax(masked_scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :]
        output_rows.append(torch.matmul(masked_probs, cur_value))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()


def answer_oracle_lowmass_shared_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
):
    return _answer_oracle_decode_attn(
        query_states, key_states, value_states, layer_idx, full_attn_cache, oracle_config, "lowmass"
    )


def answer_oracle_highmass_nonanswer_shared_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
):
    return _answer_oracle_decode_attn(
        query_states, key_states, value_states, layer_idx, full_attn_cache, oracle_config, "highmass"
    )


def answer_oracle_random_matched_shared_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
):
    return _answer_oracle_decode_attn(
        query_states, key_states, value_states, layer_idx, full_attn_cache, oracle_config, "random"
    )


def answer_oracle_random_perhead_static_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
):
    return _answer_oracle_decode_attn(
        query_states, key_states, value_states, layer_idx, full_attn_cache, oracle_config, "random_perhead_static"
    )


def answer_oracle_random_global_shared_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
):
    return _answer_oracle_decode_attn(
        query_states, key_states, value_states, layer_idx, full_attn_cache, oracle_config, "random_global_shared"
    )


def answer_oracle_random_layer_shared_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
):
    return _answer_oracle_decode_attn(
        query_states, key_states, value_states, layer_idx, full_attn_cache, oracle_config, "random_layer_shared"
    )


def answer_share_sum_min_shared_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
):
    return _answer_oracle_decode_attn(
        query_states, key_states, value_states, layer_idx, full_attn_cache, oracle_config, "sum_min"
    )


def answer_share_mean_max_min_shared_lam1p00_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    oracle_config,
):
    config = dict(oracle_config or {})
    config["meanmax_lambda"] = float(config.get("meanmax_lambda", 1.0))
    return _answer_oracle_decode_attn(
        query_states, key_states, value_states, layer_idx, full_attn_cache, config, "meanmax_min"
    )

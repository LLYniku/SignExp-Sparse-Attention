import math
import os

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_with_kvcache

from .full_selector_audit import record_full_selector_audit, record_full_selector_probe


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        bsz, kv_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(bsz, kv_heads * n_rep, seq_len, head_dim)



def full_prefill_attn(query_states, key_states, value_states, causal):

    attn_out = flash_attn_with_kvcache(
        q=query_states, 
        k_cache=key_states, 
        v_cache=value_states, 
        causal=causal
    )
    
    return attn_out



def full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache):

    valid_len = full_attn_cache.valid_length if layer_idx == full_attn_cache.layer_num-1 else full_attn_cache.valid_length+1

    if getattr(full_attn_cache, "c25_mass_dump_context", None):
        record_c25_step0_mass_dump(
            query_states=query_states,
            key_states=key_states,
            layer_idx=layer_idx,
            full_attn_cache=full_attn_cache,
            valid_len=valid_len,
        )
    if getattr(full_attn_cache, "full_selector_audit_recorders", None):
        record_full_selector_audit(
            query_states=query_states,
            key_states=key_states,
            layer_idx=layer_idx,
            full_attn_cache=full_attn_cache,
            valid_len=valid_len,
        )
    if getattr(full_attn_cache, "full_selector_probe_recorder", None):
        record_full_selector_probe(
            query_states=query_states,
            key_states=key_states,
            layer_idx=layer_idx,
            full_attn_cache=full_attn_cache,
            valid_len=valid_len,
        )

    attn_out = flash_attn_with_kvcache(
        q=query_states, 
        k_cache=key_states, 
        v_cache=value_states, 
        cache_seqlens=valid_len
    )
    
    return attn_out


def record_c25_step0_mass_dump(
    *,
    query_states,
    key_states,
    layer_idx,
    full_attn_cache,
    valid_len,
):
    ctx = getattr(full_attn_cache, "c25_mass_dump_context", None)
    if not ctx:
        return
    target_step = int(ctx.get("target_step", 0))
    with torch.no_grad():
        max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
        query = query_states.transpose(1, 2).contiguous()
        key = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
        num_heads = int(query.shape[1])
        num_kv_heads = int(key.shape[1])
        key = _repeat_kv(key, num_heads // num_kv_heads)
        head_dim = int(query.shape[-1])
        valid_len = valid_len.to(query.device) if torch.is_tensor(valid_len) else torch.full(
            (query.shape[0],),
            int(valid_len),
            dtype=torch.int32,
            device=query.device,
        )
        prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
        if prompt_lengths is None:
            prompt_lengths = torch.full(
                (query.shape[0],),
                max_valid_len,
                dtype=torch.int32,
                device=query.device,
            )
        prompt_lengths = prompt_lengths.to(query.device)
        for bdx in range(query.shape[0]):
            cur_len = int(valid_len[bdx].item())
            prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
            generated_count = max(0, cur_len - prompt_len)
            step_idx = max(0, generated_count - 1)
            if step_idx != target_step:
                continue
            out_dir = str(ctx["output_dir"])
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"layer_{int(layer_idx):02d}.pt")
            if os.path.exists(out_path) and not bool(ctx.get("overwrite", False)):
                continue
            cur_query = query[bdx, :, :, :]
            cur_key = key[bdx, :, :cur_len, :]
            full_scores = torch.matmul(
                cur_query,
                cur_key.transpose(1, 2),
            ).squeeze(1) / math.sqrt(float(head_dim))
            probs = F.softmax(full_scores.to(torch.float32), dim=-1)
            torch.save(
                {
                    "layer_idx": int(layer_idx),
                    "decode_step": int(step_idx),
                    "prompt_len": int(prompt_len),
                    "cur_len": int(cur_len),
                    "num_heads": int(num_heads),
                    "probs_prompt": probs[:, :prompt_len].detach().cpu(),
                },
                out_path,
            )

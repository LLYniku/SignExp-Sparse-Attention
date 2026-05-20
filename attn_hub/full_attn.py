from flash_attn import flash_attn_with_kvcache

from .full_selector_audit import record_full_selector_audit, record_full_selector_probe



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

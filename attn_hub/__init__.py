
from .full_attn import full_decode_attn, full_prefill_attn
from .retroinfer_attn import retroinfer_decode_attn
from .signexpglobal_attn import (
    signexpglobal_no_static_decode_attn,
    signexpglobal_no_static_optimized_decode_attn,
    signexpglobal_sink4_comp_extra_to_retrieval_optimized_decode_attn,
    signexpglobal_sink4_comp_perhead_extra_to_retrieval_optimized_decode_attn,
    signexpglobal_sink4_comp_perhead_optimized_decode_attn,
    signexpglobal_sink4_comp_optimized_decode_attn,
    signexpglobal_sink4_comp_layermax_shared_optimized_decode_attn,
    signexpglobal_sink4_comp_ansmass_sweep_optimized_decode_attn,
    signexpglobal_steady64_extra_to_retrieval_optimized_decode_attn,
    signexpglobal_steady_optimized_decode_attn,
)
from .signexp_gpu_attn import signexp_gpu_only_fastpath_decode_attn
from .quest_native_attn import quest_native_like_lastpage_decode_attn
from .exact_topk_attn import (
    exact_topk_optimized_decode_attn,
    exact_topk_sink4_comp_optimized_decode_attn,
    shared_exact_topk_sink4_comp_optimized_decode_attn,
)
from .answer_oracle_attn import (
    answer_oracle_lowmass_shared_decode_attn,
    answer_oracle_highmass_nonanswer_shared_decode_attn,
    answer_oracle_random_matched_shared_decode_attn,
    answer_oracle_random_perhead_static_decode_attn,
    answer_oracle_random_global_shared_decode_attn,
    answer_oracle_random_layer_shared_decode_attn,
    answer_share_sum_min_shared_decode_attn,
    answer_share_mean_max_min_shared_lam1p00_decode_attn,
)
from .selfindex_attn import (
    selfindex_longbench_true_fixed_fullkv_decode_attn,
    selfindex_signexp_fixed_fullkv_decode_attn,
)
from .centered_signonly_attn import (
    signonly_fullkv_decode_attn,
    signonly_selfindex_paper_mean_centered_fullkv_decode_attn,
    signonly_selfindex_source_median_centered_fullkv_decode_attn,
)
from .c25_static_mask_attn import c25_static_mask_fullkv_decode_attn

try:
    from .minfer import prefill_minfer
except ImportError:
    def prefill_minfer(query_states, key_states, value_states, best_patterns):
        raise ImportError("MInference is not installed, so minfer is not supported.")

try:
    from .xattn import prefill_xattn
except ImportError:
    def prefill_xattn(query_states, key_states, value_states, threshold, causal):
        raise ImportError("Block-Sparse-Attention is not installed, so xattn is not supported.")

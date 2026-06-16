import os, json, math
from pathlib import Path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

C19_SIGNEXP_EXTRA_CONFIGS = {
    "SignExpHybridSharedAlpha0p50Sink4CompOptimized": {
        "preserve_mode": "retro_sink4_comp_gen",
        "shared_selection_rule": "hybrid",
        "selector_alpha": 0.50,
    },
}


MAGICPIG_MP5_CONFIGS = {
    "magicpig_samefixed_budgetmatched_no_corr": {
        "role": "main_budget_matched",
        "variant": "samefixed_budgetmatched",
        "fixed_keep": "same_as_native_signexp_sink4_comp_reference",
        "local_keep": 0,
        "hash_local_keep": 0,
        "gen_keep": 1024,
        "full_attention_layers": [],
        "budget_match": True,
    },
    "magicpig_paperfixed_budgetmatched_no_corr": {
        "role": "main_budget_matched",
        "variant": "paperfixed_budgetmatched",
        "fixed_keep": "magicpig_source_sink4_local64_generated256",
        "local_keep": 64,
        "hash_local_keep": 64,
        "gen_keep": 256,
        "full_attention_layers": [],
        "budget_match": True,
    },
    "magicpig_sourcefaithful_no_corr": {
        "role": "sourcefaithful_appendix",
        "variant": "source_faithful",
        "fixed_keep": "magicpig_source_sink4_local64_generated256",
        "local_keep": 64,
        "hash_local_keep": 64,
        "gen_keep": 256,
        "full_attention_layers": [],
        "budget_match": False,
    },
    "magicpig_sourcefaithful_full016_no_corr": {
        "role": "sourcefaithful_appendix",
        "variant": "source_faithful",
        "fixed_keep": "magicpig_source_sink4_local64_generated256",
        "local_keep": 64,
        "hash_local_keep": 64,
        "gen_keep": 256,
        "full_attention_layers": [0, 16],
        "budget_match": False,
    },
}


def add_config_args(parser):
    parser.add_argument("--attn_type", type=str, default="RetroInfer",
                        choices=[
                            "Full_Flash_Attn",
                            "RetroInfer",
                            "SignExpGlobalNoStatic",
                            "SignExpGlobalNoStaticOptimized",
                            "SignExpGlobalSteadyOptimized",
                            "SignExpGlobalSink4CompOptimized",
                            "SignExpGlobalSink4CompPerHeadOptimized",
                            "SignExpHybridSharedAlpha0p50Sink4CompOptimized",
                            "SignExpGlobalSink4CompLayerMaxSharedOptimized",
                            "SignExpC21SweepSink4CompOptimized",
                            "SignExpGlobalSteady64ExtraToRetrievalOptimized",
                            "SignExpGlobalSink4CompExtraToRetrievalOptimized",
                            "SignExpGlobalSink4CompPerHeadExtraToRetrievalOptimized",
                            "QuestNativeLikeLastPage",
                            "ExactTopKOptimized",
                            "ExactTopKSink4CompOptimized",
                            "SharedExactTopKSink4CompOptimized",
                            "SelfIndexLongBenchTrueFixedFullKV",
                            "SelfIndexSignExpFixedFullKV",
                            "SignOnlyFullKV",
                            "SignOnlySelfIndexPaperMeanCenteredFullKV",
                            "SignOnlySelfIndexSourceMedianCenteredFullKV",
                            "AnswerOracleLowMassShared",
                            "AnswerOracleHighMassNonanswerShared",
                            "AnswerOracleRandomMatchedShared",
                            "AnswerOracleRandomPerHeadStatic",
                            "AnswerOracleRandomGlobalShared",
                            "AnswerOracleRandomLayerShared",
                            "AnswerShareSumMinShared",
                            "AnswerShareMeanMaxMinSharedLam1p00",
                            "C25StaticMaskFullKV",
                            *MAGICPIG_MP5_CONFIGS.keys(),
                        ], help="Attention method")
    parser.add_argument("--retrieval_budget", type=float, default=0.018, help="Retrieval budget")
    parser.add_argument("--estimation_budget", type=float, default=0.232, help="Estimation budget for RetroInfer")
    parser.add_argument("--cache_ratio", type=float, default=0.0, help="Cache ratio for RetroInfer")
    parser.add_argument("--use_cuda_graph", action='store_true', help="Use CUDA graph for inference")
    parser.add_argument("--gpu_only", action='store_true', help="Whether to use GPU-only mode for RetroInfer")
    parser.add_argument("--force_sparse_short_input", action='store_true',
                        help="Force RetroInfer to build index for short prompts instead of falling back to full attention.")
    parser.add_argument("--signexp_keep_bits", type=int, default=2,
                        help="Number of high FP16 bits kept for SignExpGlobal key approximation.")
    parser.add_argument("--signexp_gen_keep", type=int, default=1024,
                        help="Generated tokens forced visible in native SignExpGlobalNoStatic decode.")
    parser.add_argument("--signexp_layer_step_log", action="store_true",
                        help="Write native SignExpGlobalNoStatic per-layer per-step visible-token logs.")
    parser.add_argument("--signexp_layer_step_log_dir", type=str, default="results/signexp_layer_step_logs",
                        help="Output directory for native SignExpGlobalNoStatic visible-token logs.")
    parser.add_argument("--quest_chunk_size", type=int, default=16,
                        help="Page/chunk size for native QuestNativeLikeLastPage.")
    parser.add_argument("--quest_gen_keep", type=int, default=1024,
                        help="Generated tokens forced visible for native QuestNativeLikeLastPage.")
    parser.add_argument("--retro_default_budget_match", action="store_true",
                        help="Use RetroInfer default/offload full-fallback and dynamic visible-token budget for native sparse methods.")
    parser.add_argument("--c21_selector_rule", type=str, default="rank_major_union",
                        help="C21 selector rule for SignExpC21SweepSink4CompOptimized.")
    parser.add_argument("--c21_selector_alpha", type=float, default=0.50,
                        help="C21 hybrid alpha or anchor split parameter.")
    parser.add_argument("--c21_selector_beta", type=float, default=0.50,
                        help="C21 head-support weight.")
    parser.add_argument("--c21_selector_gamma", type=float, default=0.00,
                        help="C21 noise/generic prior penalty weight.")
    parser.add_argument("--c21_selector_anchor_frac", type=float, default=0.50,
                        help="C21 fraction of dynamic budget used as halo anchors.")
    parser.add_argument("--c21_selector_halo_width", type=int, default=0,
                        help="C21 halo width around selected anchors.")
    parser.add_argument("--c21_selector_use_idf", action="store_true",
                        help="Use IDF-weighted SignExp key scores for C21 selector.")
    parser.add_argument("--c21_signexp_score_mode", type=str, default="signexp",
                        choices=["signexp", "sign_only", "exponent_only", "mantissa_only_unsigned", "sign_mantissa"],
                        help="C21 key projection used before selector scoring.")
    parser.add_argument("--answer_oracle_random_seed", type=int, default=20260527,
                        help="Random seed for answer oracle random selectors.")
    parser.add_argument("--selfindex_normalize", type=str, default="median",
                        choices=["median", "mean", "none"],
                        help="Channel centering used before Self-Indexing sign-code VQ.")
    parser.add_argument("--selfindex_full_precision_tokens", type=int, default=64,
                        help="Self-Indexing source-style full-precision fixed tokens for the true fixed path.")
    parser.add_argument("--c25_selection_file", type=str, default="",
                        help="C25 static prompt-token selection JSON for C25StaticMaskFullKV.")
    parser.add_argument("--magicpig_lsh_k", type=int, default=10,
                        help="MagicPIG SimHash bits per table.")
    parser.add_argument("--magicpig_lsh_l", type=int, default=150,
                        help="MagicPIG number of LSH tables.")
    parser.add_argument("--magicpig_seed", type=int, default=42,
                        help="MagicPIG source-port deterministic hyperplane seed.")
    parser.add_argument("--magicpig_collision_threshold", type=int, default=2,
                        help="MagicPIG source collision threshold; official source uses collision count >= 2.")
    return parser


def get_numa_node_core_count(node_id=0):
    path = Path(f"/sys/devices/system/node/node{node_id}/cpulist")
    if not path.exists():
        count = os.cpu_count()
        print(f"NUMA node{node_id} not found, set core to #total_cpu_core: {count}")
        return max(count - 2, 1)    # reserve 2 cores for system
    # get NUMA node core count
    cpulist = path.read_text().strip()
    count = 0
    for part in cpulist.split(','):
        if '-' in part:
            start, end = map(int, part.split('-'))
            count += end - start + 1
        else:
            count += 1
    return max(count - 2, 1)  # reserve 2 cores for system


def generate_config(
    model_name, context_len, attn_type, 
    retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.0,
    use_cuda_graph=False, gpu_only=False, force_sparse_short_input=False,
    signexp_keep_bits=2, signexp_gen_keep=1024,
    quest_chunk_size=16, quest_gen_keep=1024,
    retro_default_budget_match=False,
    c21_selector_rule="rank_major_union",
    c21_selector_alpha=0.50,
    c21_selector_beta=0.50,
    c21_selector_gamma=0.00,
    c21_selector_anchor_frac=0.50,
    c21_selector_halo_width=0,
    c21_selector_use_idf=False,
    c21_signexp_score_mode="signexp",
    answer_oracle_random_seed=20260527,
    selfindex_normalize="median",
    selfindex_full_precision_tokens=64,
    c25_selection_file="",
    magicpig_lsh_k=10,
    magicpig_lsh_l=150,
    magicpig_seed=42,
    magicpig_collision_threshold=2,
):
    CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")
    MODEL_NAME = model_name.split("/")[-1]+'.json'
    CONFIG_FILE = os.path.join(CONFIG_DIR, MODEL_NAME)
    with open(CONFIG_FILE, "r") as f:
        _config = json.load(f)
    
    avg_cluster_size = 16
    n_segments = max(round(context_len/8192), 1)
    
    # compute the nearest multiple of lcm(8, n_segments) due to the kernel limitation
    n_factor = math.lcm(8, n_segments)
    n_clusters = max(round(context_len/avg_cluster_size), n_factor)
    lower = (n_clusters // n_factor) * n_factor
    upper = lower + n_factor
    n_clusters = lower if abs(n_clusters - lower) <= abs(n_clusters - upper) else upper

    if attn_type == 'RetroInfer':
        _config[attn_type]['core'] = get_numa_node_core_count(0)
        _config[attn_type]['n_centroids'] = n_clusters
        _config[attn_type]['n_segment'] = n_segments
        _config[attn_type]['pages_per_cluster'] = round(avg_cluster_size / 8) # default page size is 8 vectors
        _config[attn_type]['retrieval_budget'] = retrieval_budget
        _config[attn_type]['estimation_budget'] = estimation_budget
        _config[attn_type]['cache_ratio'] = cache_ratio
        if context_len <= 4096: # increase buffer size for small context
            _config[attn_type]['buffer_cluster_num'] = 150
        _config[attn_type]['use_cuda_graph'] = use_cuda_graph
        _config[attn_type]['gpu_only'] = gpu_only
        _config[attn_type]['force_sparse_short_input'] = force_sparse_short_input
    elif attn_type in (
        "SignExpGlobalNoStatic",
        "SignExpGlobalNoStaticOptimized",
        "SignExpGlobalSteadyOptimized",
        "SignExpGlobalSink4CompOptimized",
        "SignExpGlobalSink4CompPerHeadOptimized",
        "SignExpHybridSharedAlpha0p50Sink4CompOptimized",
        "SignExpGlobalSink4CompLayerMaxSharedOptimized",
        "SignExpC21SweepSink4CompOptimized",
        "SignExpGlobalSteady64ExtraToRetrievalOptimized",
        "SignExpGlobalSink4CompExtraToRetrievalOptimized",
        "SignExpGlobalSink4CompPerHeadExtraToRetrievalOptimized",
    ):
        preserve_mode = {
            "SignExpGlobalNoStatic": "retro_no_static_gen",
            "SignExpGlobalNoStaticOptimized": "retro_no_static_gen",
            "SignExpGlobalSteadyOptimized": "retro_steady_gen",
            "SignExpGlobalSink4CompOptimized": "retro_sink4_comp_gen",
            "SignExpGlobalSink4CompPerHeadOptimized": "retro_sink4_comp_gen",
            "SignExpHybridSharedAlpha0p50Sink4CompOptimized": "retro_sink4_comp_gen",
            "SignExpGlobalSink4CompLayerMaxSharedOptimized": "retro_sink4_comp_gen",
            "SignExpC21SweepSink4CompOptimized": "retro_sink4_comp_gen",
            "SignExpGlobalSteady64ExtraToRetrievalOptimized": "retro_steady64_extra_retrieval",
            "SignExpGlobalSink4CompExtraToRetrievalOptimized": "retro_sink4_comp_extra_retrieval",
            "SignExpGlobalSink4CompPerHeadExtraToRetrievalOptimized": "retro_sink4_comp_perhead_extra_retrieval",
        }[attn_type]
        optimized = attn_type != "SignExpGlobalNoStatic"
        extra_to_retrieval_types = {
            "SignExpGlobalSteady64ExtraToRetrievalOptimized",
            "SignExpGlobalSink4CompExtraToRetrievalOptimized",
            "SignExpGlobalSink4CompPerHeadExtraToRetrievalOptimized",
        }
        _config[attn_type] = {
            "retrieval_budget": retrieval_budget,
            "signexp_keep_bits": signexp_keep_bits,
            "gen_keep": signexp_gen_keep,
            "preserve_mode": preserve_mode,
            "static_compensation": "retro_steady_prompt_static_count",
            "optimized": optimized,
            "precompute_signexp_key_cache": optimized,
            "exact_impl": "compact" if optimized else "masked_full",
            "signexp_score_mode": str(c21_signexp_score_mode),
            "retro_default_budget_match": bool(
                retro_default_budget_match or attn_type in extra_to_retrieval_types
            ),
        }
        if attn_type in C19_SIGNEXP_EXTRA_CONFIGS:
            _config[attn_type].update(C19_SIGNEXP_EXTRA_CONFIGS[attn_type])
        if attn_type == "SignExpGlobalSink4CompLayerMaxSharedOptimized":
            _config[attn_type].update(
                {
                    "shared_selection_rule": "layermax",
                    "selector_alpha": 0.50,
                }
            )
        if attn_type == "SignExpC21SweepSink4CompOptimized":
            _config[attn_type].update(
                {
                    "shared_selection_rule": str(c21_selector_rule),
                    "selector_alpha": float(c21_selector_alpha),
                    "selector_beta": float(c21_selector_beta),
                    "selector_gamma": float(c21_selector_gamma),
                    "selector_anchor_frac": float(c21_selector_anchor_frac),
                    "selector_halo_width": int(c21_selector_halo_width),
                    "selector_use_idf": bool(c21_selector_use_idf),
                    "signexp_score_mode": str(c21_signexp_score_mode),
                }
            )
    elif attn_type == "QuestNativeLikeLastPage":
        _config[attn_type] = {
            "retrieval_budget": retrieval_budget,
            "chunk_size": int(quest_chunk_size),
            "gen_keep": int(quest_gen_keep),
            "full_layers": 2,
            "last_page": True,
            "budget_rule": "64_equivalent_plus_retro_ratio_pages",
            "retro_default_budget_match": bool(retro_default_budget_match),
        }
    elif attn_type in (
        "ExactTopKOptimized",
        "ExactTopKSink4CompOptimized",
        "SharedExactTopKSink4CompOptimized",
    ):
        budget_reference = {
            "ExactTopKOptimized": "Native SignExpGlobalNoStaticOptimized",
            "ExactTopKSink4CompOptimized": "Native SignExpGlobalSink4CompOptimized",
            "SharedExactTopKSink4CompOptimized": "Native SignExpGlobalSink4CompOptimized",
        }[attn_type]
        _config[attn_type] = {
            "retrieval_budget": retrieval_budget,
            "gen_keep": signexp_gen_keep,
            "preserve_mode": "retro_sink4_comp_gen" if attn_type != "ExactTopKOptimized" else "retro_no_static_gen",
            "budget_reference": budget_reference,
            "prompt_budget_rule": (
                "sink4_forced_plus_retro_retrieval_tokens_plus_retro_steady_static_count"
                if attn_type != "ExactTopKOptimized"
                else "retro_retrieval_tokens_plus_retro_steady_static_count"
            ),
            "shared_selection": attn_type == "SharedExactTopKSink4CompOptimized",
            "retro_default_budget_match": bool(retro_default_budget_match),
        }
    elif attn_type in (
        "SelfIndexLongBenchTrueFixedFullKV",
        "SelfIndexSignExpFixedFullKV",
    ):
        selfindex_policy = {
            "SelfIndexLongBenchTrueFixedFullKV": "true_fixed",
            "SelfIndexSignExpFixedFullKV": "signexp_fixed",
        }[attn_type]
        fixed_rule = {
            "SelfIndexLongBenchTrueFixedFullKV": "selfindex_source_top64_by_centered_exact_score",
            "SelfIndexSignExpFixedFullKV": "signexp_sink4_fixed",
        }[attn_type]
        _config[attn_type] = {
            "retrieval_budget": retrieval_budget,
            "gen_keep": signexp_gen_keep,
            "budget_reference": "Native SignExpGlobalSink4CompOptimized",
            "budget_preserve_mode": "retro_sink4_comp_gen",
            "prompt_budget_rule": "total_visible_matched_to_signexp_sink4_comp_reference",
            "selfindex_policy": selfindex_policy,
            "fixed_keep_rule": fixed_rule,
            "selfindex_normalize": str(selfindex_normalize),
            "selfindex_group_size": 4,
            "selfindex_codebook_size": 16,
            "selfindex_full_precision_tokens": int(selfindex_full_precision_tokens),
            "selection_granularity": "kv_head_after_query_head_mean",
            "attention_uses_full_kv": True,
            "excluded_from_formal_path": [
                "kv_quantization",
                "kv_dequantization",
                "compressed_kv_storage",
                "custom_compressed_attention_kernel",
            ],
            "retro_default_budget_match": bool(retro_default_budget_match),
        }
    elif attn_type in (
        "SignOnlyFullKV",
        "SignOnlySelfIndexPaperMeanCenteredFullKV",
        "SignOnlySelfIndexSourceMedianCenteredFullKV",
    ):
        centering = {
            "SignOnlyFullKV": "none",
            "SignOnlySelfIndexPaperMeanCenteredFullKV": "mean",
            "SignOnlySelfIndexSourceMedianCenteredFullKV": "median",
        }[attn_type]
        _config[attn_type] = {
            "retrieval_budget": retrieval_budget,
            "gen_keep": signexp_gen_keep,
            "preserve_mode": "retro_sink4_comp_gen",
            "static_compensation": "retro_steady_prompt_static_count",
            "budget_reference": "Native SignExpGlobalSink4CompOptimized",
            "prompt_budget_rule": "sink4_forced_plus_retro_retrieval_tokens_plus_retro_steady_static_count",
            "fixed_keep_rule": "signexp_sink4_plus_generated",
            "selector_score": "sign_query_dot_sign_centered_key",
            "key_centering": "none" if centering == "none" else "selfindex",
            "centering_statistic": centering,
            "centering_scope": "per_layer_per_head_prompt_tokens_channelwise",
            "query_transformed": "pm1_sign(query)",
            "key_transformed": "pm1_sign(key)" if centering == "none" else f"pm1_sign(key - {centering}_center)",
            "attention_uses_full_kv": True,
            "retro_default_budget_match": bool(retro_default_budget_match),
        }
    elif attn_type in (
        "AnswerOracleLowMassShared",
        "AnswerOracleHighMassNonanswerShared",
        "AnswerOracleRandomMatchedShared",
        "AnswerOracleRandomPerHeadStatic",
        "AnswerOracleRandomGlobalShared",
        "AnswerOracleRandomLayerShared",
        "AnswerShareSumMinShared",
        "AnswerShareMeanMaxMinSharedLam1p00",
    ):
        oracle_mode = {
            "AnswerOracleLowMassShared": "lowmass",
            "AnswerOracleHighMassNonanswerShared": "highmass",
            "AnswerOracleRandomMatchedShared": "random",
            "AnswerOracleRandomPerHeadStatic": "random_perhead_static",
            "AnswerOracleRandomGlobalShared": "random_global_shared",
            "AnswerOracleRandomLayerShared": "random_layer_shared",
            "AnswerShareSumMinShared": "sum_min",
            "AnswerShareMeanMaxMinSharedLam1p00": "meanmax_min",
        }[attn_type]
        _config[attn_type] = {
            "retrieval_budget": retrieval_budget,
            "gen_keep": signexp_gen_keep,
            "preserve_mode": "retro_sink4_comp_gen",
            "static_compensation": "retro_steady_prompt_static_count",
            "budget_reference": "Native SignExpGlobalSink4CompOptimized",
            "oracle_mode": oracle_mode,
            "meanmax_lambda": 1.0,
            "random_seed": int(answer_oracle_random_seed),
            "answer_positions": [],
            "answer_alignment": {},
            "retro_default_budget_match": bool(retro_default_budget_match),
        }
    elif attn_type == "C25StaticMaskFullKV":
        _config[attn_type] = {
            "retrieval_budget": retrieval_budget,
            "gen_keep": signexp_gen_keep,
            "preserve_mode": "retro_sink4_comp_gen",
            "budget_reference": "SignExpGlobalSink4CompOptimized",
            "selection_file": str(c25_selection_file),
            "attention_uses_full_kv": True,
            "retro_default_budget_match": bool(retro_default_budget_match),
        }
    elif attn_type in MAGICPIG_MP5_CONFIGS:
        method_config = dict(MAGICPIG_MP5_CONFIGS[attn_type])
        _config[attn_type] = {
            "method_name": attn_type,
            "retrieval_budget": retrieval_budget,
            "variant": method_config["variant"],
            "role": method_config["role"],
            "lsh_k": int(magicpig_lsh_k),
            "lsh_l": int(magicpig_lsh_l),
            "seed": int(magicpig_seed),
            "sink_keep": 4,
            "local_keep": int(method_config["local_keep"]),
            "hash_local_keep": int(method_config["hash_local_keep"]),
            "gen_keep": int(method_config["gen_keep"]),
            "reference_gen_keep": int(signexp_gen_keep),
            "generation_buffer_source_default": 256,
            "collision_threshold": int(magicpig_collision_threshold),
            "importance_correction": False,
            "importance_correction_eps": 1e-4,
            "importance_correction_scope": "disabled_for_selector_only_mp5",
            "random_projector_scope": "system_global_shared",
            "full_attention_layers": [int(x) for x in method_config["full_attention_layers"]],
            "hash_table_scope": "per_layer_request_kv_head_lsh_table",
            "per_kv_head_hash_table": True,
            "query_head_to_kv_head_mapping": (
                "floor(query_head / (num_attention_heads / num_key_value_heads))"
            ),
            "fill_policy": (
                "relaxed_collision_then_position_fill"
                if bool(method_config["budget_match"])
                else "no_fill"
            ),
            "truncate_policy": (
                "collision_count_desc_token_asc"
                if bool(method_config["budget_match"])
                else "unused_source_faithful_variable_nnz"
            ),
            "budget_match": bool(method_config["budget_match"]),
            "budget_reference": (
                "Native SignExpGlobalSink4CompOptimized prompt-visible target"
                if bool(method_config["budget_match"])
                else "source_faithful_variable_nnz_no_budget_match"
            ),
            "target_reference_method": "Native SignExpGlobalSink4CompOptimized",
            "target_reference_preserve_mode": "retro_sink4_comp_gen",
            "target_reference_retro_default_budget_match": False,
            "fixed_keep": method_config["fixed_keep"],
            "source_path": "official_system_path_primary",
            "implementation_generation": "mp5_from_mp4_strict_no_corr",
            "strict_alignment_status": "strict_source_aligned_centered_sparse_key_space",
            "key_space_for_hash": "centered_prompt_middle_key",
            "key_space_for_attention_logits": "official_centered_key",
            "key_space_for_correction_dot": "official_centered_key",
            "key_space_for_correction_norm": "official_centered_key",
            "query_space_for_hash": "raw_query_l2_normalized",
            "query_space_for_attention_logits": "raw_query",
            "value_centering": "raw_value",
            "fixed_tokens_corrected_or_not": "not_corrected",
            "retro_default_budget_match_for_short": False,
            "source_port_note": (
                "Phase2-MP5 MagicPIG source-port in isolated Retro native runner; "
                "K=10, L=150, collision>=2, system global random projector, no correction."
            ),
        }
    
    if attn_type != "Full_Flash_Attn":
        print(_config[attn_type])
    
    return _config

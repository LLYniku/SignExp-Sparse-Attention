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


def add_config_args(parser):
    parser.add_argument("--attn_type", type=str, default="RetroInfer",
                        choices=[
                            "Full_Flash_Attn",
                            "RetroInfer",
                            "SignExpGlobalNoStatic",
                            "SignExpGlobalNoStaticOptimized",
                            "SignExpGlobalSteadyOptimized",
                            "SignExpGlobalSink4CompOptimized",
                            "SignExpGpuOnlyFastPath",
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
    parser.add_argument("--signexp_fast_backend", type=str, default="torch", choices=[
                            "torch",
                            "flash",
                            "triton",
                            "deep_triton",
                            "custom_union_refscore",
                            "custom_union_gather",
                            "custom_union_gather_flash",
                            "candidate_union_m025",
                            "candidate_union_m050",
                            "candidate_union_m075",
                            "candidate_union_m100",
                            "lut_g8_refmerge",
                            "lut_g16_refmerge",
                            "lut_g32_refmerge",
                            "block_topm_adaptive_union_gather",
                            "fused_score_topm_union_gather",
                            "lut_fused_topm_union_gather",
                            "score_epilogue_topm_b512_m64",
                            "score_epilogue_topm_b1024_m128",
                            "best_sys6",
                            "best_sys7",
                        ],
                        help="Backend for SignExpGpuOnlyFastPath compact attention.")
    parser.add_argument("--phase2sys1_profile", action="store_true",
                        help="Collect CUDA-event SignExp fast-path stage timing records.")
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
    signexp_fast_backend="torch",
    phase2sys1_profile=False,
    answer_oracle_random_seed=20260527,
    selfindex_normalize="median",
    selfindex_full_precision_tokens=64,
    c25_selection_file="",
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
        "SignExpGpuOnlyFastPath",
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
            "SignExpGpuOnlyFastPath": "retro_sink4_comp_gen",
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
        if attn_type == "SignExpGpuOnlyFastPath":
            _config[attn_type].update(
                {
                    "method_name": "SignExpGpuOnlyFastPath",
                    "signexp_fast_backend": str(signexp_fast_backend),
                    "signexp_triton_score": False,
                    "phase2sys1_profile": bool(phase2sys1_profile),
                    "gpu_only": True,
                    "implementation": {
                        "deep_triton": "deep_triton_score_union_gather_flash",
                        "triton": "triton_gather_partial_fastpath",
                        "custom_union_refscore": "torch_score_topk_cuda_custom_union",
                        "custom_union_gather": "torch_score_topk_cuda_custom_union_triton_gather",
                        "custom_union_gather_flash": "torch_score_topk_cuda_custom_union_triton_gather_flash",
                        "candidate_union_m025": "candidate_limited_union_m025_prototype",
                        "candidate_union_m050": "candidate_limited_union_m050_prototype",
                        "candidate_union_m075": "candidate_limited_union_m075_prototype",
                        "candidate_union_m100": "candidate_limited_union_m100",
                        "lut_g8_refmerge": "sys6_lut_g8_score_custom_union_triton_gather",
                        "lut_g16_refmerge": "sys6_lut_g16_score_custom_union_triton_gather",
                        "lut_g32_refmerge": "sys6_lut_g32_score_custom_union_triton_gather",
                        "block_topm_adaptive_union_gather": "sys6_block_topm_adaptive_exact_custom_union_triton_gather",
                        "fused_score_topm_union_gather": "sys6_fused_refscore_topm_union_gather",
                        "lut_fused_topm_union_gather": "sys6_lut_g16_fused_topm_union_gather",
                        "score_epilogue_topm_b512_m64": "sys7_score_epilogue_local_topm_b512_m64_custom_union_triton_gather",
                        "score_epilogue_topm_b1024_m128": "sys7_score_epilogue_local_topm_b1024_m128_custom_union_triton_gather",
                        "best_sys6": "sys6_best_parity_preserving_runtime_choice",
                        "best_sys7": "sys7_best_parity_preserving_runtime_choice",
                    }.get(str(signexp_fast_backend), "pytorch_vectorized_fastpath"),
                    "reference_method": "SignExpGlobalSink4CompOptimized",
                }
            )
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
    
    if attn_type != "Full_Flash_Attn":
        print(_config[attn_type])
    
    return _config

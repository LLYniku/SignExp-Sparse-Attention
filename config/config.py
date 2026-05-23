import os, json, math
from pathlib import Path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

C10_SIGNEXP_SWEEP_CONFIGS = {
    "SignExpHybridSharedAlpha0p25Sink4CompOptimized": {"rule": "hybrid", "alpha": 0.25},
    "SignExpHybridSharedAlpha0p50Sink4CompOptimized": {"rule": "hybrid", "alpha": 0.50},
    "SignExpHybridSharedAlpha0p75Sink4CompOptimized": {"rule": "hybrid", "alpha": 0.75},
    "SignExpHybridSharedAlpha0p875Sink4CompOptimized": {"rule": "hybrid", "alpha": 0.875},
    "SignExpSupportB0p25Sink4CompOptimized": {"rule": "support", "beta": 0.25},
    "SignExpSupportB0p50Sink4CompOptimized": {"rule": "support", "beta": 0.50},
    "SignExpSupportB1p00Sink4CompOptimized": {"rule": "support", "beta": 1.00},
    "SignExpIDFSharedSink4CompOptimized": {"rule": "idf_shared", "use_idf": True},
    "SignExpIDFSupportB0p25Sink4CompOptimized": {"rule": "idf_support", "beta": 0.25, "use_idf": True},
    "SignExpIDFSupportB0p50Sink4CompOptimized": {"rule": "idf_support", "beta": 0.50, "use_idf": True},
    "SignExpIDFSupportB1p00Sink4CompOptimized": {"rule": "idf_support", "beta": 1.00, "use_idf": True},
    "SignExpIDFSupportHalo4Sink4CompOptimized": {"rule": "idf_support_halo", "beta": 0.50, "halo": 4, "use_idf": True},
    "SignExpIDFSupportHalo8Sink4CompOptimized": {"rule": "idf_support_halo", "beta": 0.50, "halo": 8, "use_idf": True},
    "SignExpIDFSupportHalo16Sink4CompOptimized": {"rule": "idf_support_halo", "beta": 0.50, "halo": 16, "use_idf": True},
}


MAGICPIG_PHASE2MP3_CONFIGS = {
    "magicpig_system_k10l150_no_full_no_corr": {
        "random_projector_scope": "system_global_shared",
        "full_attention_layers": [],
        "importance_correction": False,
        "source_path": "official_system_path_primary",
    },
    "magicpig_system_k10l150_full016_no_corr": {
        "random_projector_scope": "system_global_shared",
        "full_attention_layers": [0, 16],
        "importance_correction": False,
        "source_path": "official_system_path_primary",
    },
    "magicpig_system_k10l150_no_full_corr": {
        "random_projector_scope": "system_global_shared",
        "full_attention_layers": [],
        "importance_correction": True,
        "source_path": "official_system_path_primary",
    },
    "magicpig_system_k10l150_full016_corr": {
        "random_projector_scope": "system_global_shared",
        "full_attention_layers": [0, 16],
        "importance_correction": True,
        "source_path": "official_system_path_primary",
    },
    "magicpig_hfref_k10l150_no_full_no_corr": {
        "random_projector_scope": "hfref_16layer_kvhead",
        "full_attention_layers": [],
        "importance_correction": False,
        "source_path": "official_hf_reference_secondary",
    },
    "magicpig_hfref_k10l150_full016_no_corr": {
        "random_projector_scope": "hfref_16layer_kvhead",
        "full_attention_layers": [0, 16],
        "importance_correction": False,
        "source_path": "official_hf_reference_secondary",
    },
    "magicpig_hfref_k10l150_no_full_corr": {
        "random_projector_scope": "hfref_16layer_kvhead",
        "full_attention_layers": [],
        "importance_correction": True,
        "source_path": "official_hf_reference_secondary",
    },
    "magicpig_hfref_k10l150_full016_corr": {
        "random_projector_scope": "hfref_16layer_kvhead",
        "full_attention_layers": [0, 16],
        "importance_correction": True,
        "source_path": "official_hf_reference_secondary",
    },
}


MAGICPIG_PHASE2MP4_STRICT_CONFIGS = {
    "magicpig_system_strict_k10l150_no_full_no_corr": {
        "random_projector_scope": "system_global_shared",
        "full_attention_layers": [],
        "importance_correction": False,
        "source_path": "official_system_path_primary",
    },
    "magicpig_system_strict_k10l150_full016_no_corr": {
        "random_projector_scope": "system_global_shared",
        "full_attention_layers": [0, 16],
        "importance_correction": False,
        "source_path": "official_system_path_primary",
    },
    "magicpig_system_strict_k10l150_no_full_corr": {
        "random_projector_scope": "system_global_shared",
        "full_attention_layers": [],
        "importance_correction": True,
        "source_path": "official_system_path_primary",
    },
    "magicpig_system_strict_k10l150_full016_corr": {
        "random_projector_scope": "system_global_shared",
        "full_attention_layers": [0, 16],
        "importance_correction": True,
        "source_path": "official_system_path_primary",
    },
    "magicpig_hfref_strict_k10l150_no_full_no_corr": {
        "random_projector_scope": "hfref_16layer_kvhead",
        "full_attention_layers": [],
        "importance_correction": False,
        "source_path": "official_hf_reference_secondary",
    },
    "magicpig_hfref_strict_k10l150_full016_no_corr": {
        "random_projector_scope": "hfref_16layer_kvhead",
        "full_attention_layers": [0, 16],
        "importance_correction": False,
        "source_path": "official_hf_reference_secondary",
    },
    "magicpig_hfref_strict_k10l150_no_full_corr": {
        "random_projector_scope": "hfref_16layer_kvhead",
        "full_attention_layers": [],
        "importance_correction": True,
        "source_path": "official_hf_reference_secondary",
    },
    "magicpig_hfref_strict_k10l150_full016_corr": {
        "random_projector_scope": "hfref_16layer_kvhead",
        "full_attention_layers": [0, 16],
        "importance_correction": True,
        "source_path": "official_hf_reference_secondary",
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
                            "SignExpGlobalSink4CompLayerMaxSharedOptimized",
                            *C10_SIGNEXP_SWEEP_CONFIGS.keys(),
                            "SignExpGlobalSink4CompPerHeadOptimized",
                            "SignExpGlobalSteady64ExtraToRetrievalOptimized",
                            "SignExpGlobalSink4CompExtraToRetrievalOptimized",
                            "SignExpGlobalSink4CompPerHeadExtraToRetrievalOptimized",
                            "QuestNativeLikeLastPage",
                            "ExactTopKOptimized",
                            "ExactTopKSink4CompOptimized",
                            "SharedExactTopKSink4CompOptimized",
                            "ExactTopKLayerMaxSharedSink4CompOptimized",
                            "magicpig_official_lsh_source_faithful",
                            "magicpig_official_lsh_budget_matched",
                            "magicpig_official_lsh_budget_matched_relaxed_collision_fill",
	                            "magicpig_source_faithful_k10l150_no_correction",
	                            "magicpig_source_faithful_k10l150_with_correction",
	                            *MAGICPIG_PHASE2MP3_CONFIGS.keys(),
	                            *MAGICPIG_PHASE2MP4_STRICT_CONFIGS.keys(),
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
    parser.add_argument("--magicpig_lsh_k", type=int, default=10,
                        help="MagicPIG SimHash bits per table.")
    parser.add_argument("--magicpig_lsh_l", type=int, default=150,
                        help="MagicPIG number of LSH tables.")
    parser.add_argument("--magicpig_seed", type=int, default=42,
                        help="MagicPIG source-port deterministic hyperplane seed.")
    parser.add_argument("--magicpig_sink_keep", type=int, default=4,
                        help="MagicPIG fixed sink tokens.")
    parser.add_argument("--magicpig_local_keep", type=int, default=64,
                        help="MagicPIG fixed local prompt tail tokens.")
    parser.add_argument("--magicpig_gen_keep", type=int, default=1024,
                        help="MagicPIG fixed latest generated tokens.")
    parser.add_argument("--magicpig_collision_threshold", type=int, default=2,
                        help="MagicPIG source collision threshold; official source uses at least two table collisions.")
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
    magicpig_lsh_k=10, magicpig_lsh_l=150, magicpig_seed=42,
    magicpig_sink_keep=4, magicpig_local_keep=64, magicpig_gen_keep=1024,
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
        "SignExpGlobalSink4CompLayerMaxSharedOptimized",
        *C10_SIGNEXP_SWEEP_CONFIGS.keys(),
        "SignExpGlobalSink4CompPerHeadOptimized",
        "SignExpGlobalSteady64ExtraToRetrievalOptimized",
        "SignExpGlobalSink4CompExtraToRetrievalOptimized",
        "SignExpGlobalSink4CompPerHeadExtraToRetrievalOptimized",
    ):
        preserve_mode = {
            "SignExpGlobalNoStatic": "retro_no_static_gen",
            "SignExpGlobalNoStaticOptimized": "retro_no_static_gen",
            "SignExpGlobalSteadyOptimized": "retro_steady_gen",
            "SignExpGlobalSink4CompOptimized": "retro_sink4_comp_gen",
            "SignExpGlobalSink4CompLayerMaxSharedOptimized": "retro_sink4_comp_gen",
            **{name: "retro_sink4_comp_gen" for name in C10_SIGNEXP_SWEEP_CONFIGS},
            "SignExpGlobalSink4CompPerHeadOptimized": "retro_sink4_comp_gen",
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
            "shared_selection_rule": (
                "layermax"
                if attn_type == "SignExpGlobalSink4CompLayerMaxSharedOptimized"
                else C10_SIGNEXP_SWEEP_CONFIGS.get(attn_type, {}).get("rule", "rank_major_union")
            ),
            "selector_alpha": C10_SIGNEXP_SWEEP_CONFIGS.get(attn_type, {}).get("alpha", 0.75),
            "selector_beta": C10_SIGNEXP_SWEEP_CONFIGS.get(attn_type, {}).get("beta", 0.50),
            "selector_halo_width": C10_SIGNEXP_SWEEP_CONFIGS.get(attn_type, {}).get("halo", 0),
            "selector_use_idf": bool(C10_SIGNEXP_SWEEP_CONFIGS.get(attn_type, {}).get("use_idf", False)),
            "retro_default_budget_match": bool(
                retro_default_budget_match or attn_type in extra_to_retrieval_types
            ),
        }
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
            "ExactTopKLayerMaxSharedSink4CompOptimized",
    ):
        budget_reference = {
            "ExactTopKOptimized": "Native SignExpGlobalNoStaticOptimized",
            "ExactTopKSink4CompOptimized": "Native SignExpGlobalSink4CompOptimized",
            "SharedExactTopKSink4CompOptimized": "Native SignExpGlobalSink4CompOptimized",
            "ExactTopKLayerMaxSharedSink4CompOptimized": "Native SignExpGlobalSink4CompOptimized",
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
            "shared_selection_rule": "layermax" if attn_type == "ExactTopKLayerMaxSharedSink4CompOptimized" else "rank_major_union",
            "retro_default_budget_match": bool(retro_default_budget_match),
        }
    elif attn_type in MAGICPIG_PHASE2MP3_CONFIGS or attn_type in MAGICPIG_PHASE2MP4_STRICT_CONFIGS:
        is_mp4_strict = attn_type in MAGICPIG_PHASE2MP4_STRICT_CONFIGS
        method_config = (
            MAGICPIG_PHASE2MP4_STRICT_CONFIGS[attn_type]
            if is_mp4_strict
            else MAGICPIG_PHASE2MP3_CONFIGS[attn_type]
        )
        key_space = "official_centered_key" if is_mp4_strict else "raw_key"
        _config[attn_type] = {
            "method_name": attn_type,
            "retrieval_budget": retrieval_budget,
            "variant": "source_faithful",
            "lsh_k": 10,
            "lsh_l": 150,
            "seed": int(magicpig_seed),
            "sink_keep": 4,
            "local_keep": 64,
            "gen_keep": 256,
            "generation_buffer_source_default": 256,
            "collision_threshold": 2,
            "importance_correction": bool(method_config["importance_correction"]),
            "importance_correction_eps": 1e-4,
            "importance_correction_scope": "official_offloaded_lsh_candidates_only",
            "random_projector_scope": str(method_config["random_projector_scope"]),
            "full_attention_layers": [int(x) for x in method_config["full_attention_layers"]],
            "hash_table_scope": "per_layer_request_kv_head_lsh_table",
            "per_kv_head_hash_table": True,
            "query_head_to_kv_head_mapping": (
                "floor(query_head / (num_attention_heads / num_key_value_heads))"
            ),
            "fill_policy": "no_fill",
            "truncate_policy": "unused_source_faithful_variable_nnz",
            "budget_reference": "source_faithful_variable_nnz_no_budget_match",
            "source_path": str(method_config["source_path"]),
            "implementation_generation": "mp4_strict" if is_mp4_strict else "mp3_old",
            "strict_alignment_status": (
                "strict_source_aligned_centered_sparse_key_space"
                if is_mp4_strict
                else "known_mismatch_raw_sparse_logits_and_correction"
            ),
            "key_space_for_hash": "centered_prompt_middle_key",
            "key_space_for_attention_logits": key_space,
            "key_space_for_correction_dot": key_space,
            "key_space_for_correction_norm": key_space,
            "query_space_for_hash": "raw_query_l2_normalized",
            "query_space_for_attention_logits": "raw_query",
            "value_centering": "raw_value",
            "fixed_tokens_corrected_or_not": "not_corrected",
            "source_port_note": (
                (
                    "Phase2-MP4 strict MagicPIG source-port: source evidence aligns sparse attention "
                    "logits and correction probability to centered key space."
                )
                if is_mp4_strict
                else (
                    "Phase2-MP3 paper-faithful MagicPIG source-port in isolated Retro native runner; "
                    "fixed sink/local/generated tokens plus LSH collision>=2 for prompt middle."
                )
            ),
        }
    elif attn_type in (
        "magicpig_official_lsh_source_faithful",
        "magicpig_official_lsh_budget_matched",
        "magicpig_official_lsh_budget_matched_relaxed_collision_fill",
        "magicpig_source_faithful_k10l150_no_correction",
        "magicpig_source_faithful_k10l150_with_correction",
    ):
        variant = {
            "magicpig_official_lsh_source_faithful": "source_faithful",
            "magicpig_official_lsh_budget_matched": "budget_matched",
            "magicpig_official_lsh_budget_matched_relaxed_collision_fill": "budget_matched_relaxed_collision_fill",
            "magicpig_source_faithful_k10l150_no_correction": "source_faithful",
            "magicpig_source_faithful_k10l150_with_correction": "source_faithful",
        }[attn_type]
        fixed_k10l150 = attn_type in (
            "magicpig_source_faithful_k10l150_no_correction",
            "magicpig_source_faithful_k10l150_with_correction",
        )
        _config[attn_type] = {
            "retrieval_budget": retrieval_budget,
            "variant": variant,
            "lsh_k": 10 if fixed_k10l150 else int(magicpig_lsh_k),
            "lsh_l": 150 if fixed_k10l150 else int(magicpig_lsh_l),
            "seed": int(magicpig_seed),
            "sink_keep": int(magicpig_sink_keep),
            "local_keep": int(magicpig_local_keep),
            "gen_keep": int(magicpig_gen_keep),
            "collision_threshold": int(magicpig_collision_threshold),
            "importance_correction": attn_type == "magicpig_source_faithful_k10l150_with_correction",
            "importance_correction_eps": 1e-4,
            "importance_correction_scope": "official_offloaded_lsh_candidates_only",
            "fill_policy": (
                "relaxed_collision_fill"
                if attn_type == "magicpig_official_lsh_budget_matched_relaxed_collision_fill"
                else "no_fill"
            ),
            "truncate_policy": "collision_count_desc_token_asc",
            "budget_reference": "retro_default_visible_tokens" if variant != "source_faithful" else "source_faithful_variable_nnz",
            "source_port_note": (
                "MagicPIG official source-port candidate generation only; no AVX512/offload throughput path."
            ),
        }
    
    if attn_type != "Full_Flash_Attn":
        print(_config[attn_type])
    
    return _config

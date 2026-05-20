import torch
from .cache import KV_Cache
from selector_probe_recorder import NativeSelectorProbeRecorder
from visible_audit_recorder import VisibleTokenAuditRecorder


def _truncate_fp16_keep_topn(x: torch.Tensor, keep_bits: int) -> torch.Tensor:
    if keep_bits < 1 or keep_bits > 6:
        raise ValueError(f"signexp keep_bits must be in [1, 6], got {keep_bits}")
    x16 = x.to(torch.float16)
    bits = x16.view(torch.int16).to(torch.int32) & 0xFFFF
    mask = ((1 << keep_bits) - 1) << (16 - keep_bits)
    masked = bits & mask
    return masked.to(torch.int16).view(torch.float16).to(x.dtype)


class flash_attn_cache(KV_Cache):
    """
    A class representing the KV Cache of Full flash-attn.
    """

    def __init__(
        self,
        valid_start,
        layer_num: int,
        batch_size: int,
        max_length: int,
        num_key_value_heads: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        layer_mapping: dict,
        prefill_bsz: int,
        num_gpus: int,
        model_size: int
    ) -> None:
        super().__init__(layer_num, batch_size, max_length, num_key_value_heads, num_heads, head_dim, dtype, layer_mapping, prefill_bsz, num_gpus, model_size)
        self.device_list = sorted(set(self.layer_mapping.values()), key=lambda x: int(x.split(':')[-1]))

        self.valid_start_list = valid_start  # start index of valid tokens for each batch

        self.valid_length = None     # valid seq length of each batch
        self.valid_length_dict = {}  # allocate valid_length on each device
        self.signexp_keep_bits = None
        self.signexp_key_cache = None
        self.visible_audit_recorder = None
        self.full_selector_audit_recorders = None
        self.full_selector_audit_configs = None
        self.full_selector_probe_recorder = None
        self.full_selector_probe_config = None

        self.batch_indices_dict = {}
        for device_idx in self.device_list:
            self.batch_indices_dict[device_idx] = torch.arange(self.batch_size, dtype=torch.int32, device=device_idx)
        self.batch_indices = self.batch_indices_dict[self.layer_mapping[str(0)]]

        self.allocated = self.pre_allocate_decision()

        if self.allocated:
            self.key_cache = [
                torch.zeros((self.batch_size, self.max_length, self.kv_head, self.head_dim),
                    device=self.layer_mapping[str(ldx)], dtype=self.dtype
                ) for ldx in range(self.layer_num)
            ]
            self.value_cache = [
                torch.zeros((self.batch_size, self.max_length, self.kv_head, self.head_dim),
                    device=self.layer_mapping[str(ldx)], dtype=self.dtype
                ) for ldx in range(self.layer_num)
            ]
        else:
            self.key_cache = [
                torch.empty((self.batch_size, self.max_length, self.kv_head, self.head_dim),
                    device='cpu', pin_memory=True, dtype=self.dtype
                ) for _ in range(self.layer_num)
            ]
            self.value_cache = [
                torch.empty((self.batch_size, self.max_length, self.kv_head, self.head_dim),
                    device='cpu', pin_memory=True, dtype=self.dtype
                ) for _ in range(self.layer_num)
            ]

        self.copystream = torch.cuda.Stream()
        self.copyevents = {}
        self.KVreadyevents = {}
        for device_idx in self.device_list:
            with torch.cuda.device(device_idx):
                self.copyevents[device_idx] = torch.cuda.Event()
                self.KVreadyevents[device_idx] = torch.cuda.Event()
    
    # decide whether to pre-allocate GPU memory before prefilling
    def pre_allocate_decision(self):
        kv_consumption = (2 * self.layer_num * self.batch_size * self.max_length * self.kv_head * self.head_dim * 2) / 1024 / 1024 / 1024
        return self.free_memory > kv_consumption * 1.3
    
    def move_gpu(self):
        if not self.allocated:
            for ldx in range(self.layer_num):
                self.key_cache[ldx] = self.key_cache[ldx].to(self.layer_mapping[str(ldx)])
                self.value_cache[ldx] = self.value_cache[ldx].to(self.layer_mapping[str(ldx)])
                if self.signexp_key_cache is not None:
                    self.signexp_key_cache[ldx] = self.signexp_key_cache[ldx].to(self.layer_mapping[str(ldx)])

    def enable_signexp_key_cache(self, keep_bits: int):
        self.signexp_keep_bits = int(keep_bits)
        if self.allocated:
            self.signexp_key_cache = [
                torch.zeros((self.batch_size, self.max_length, self.kv_head, self.head_dim),
                    device=self.layer_mapping[str(ldx)], dtype=self.dtype
                ) for ldx in range(self.layer_num)
            ]
        else:
            self.signexp_key_cache = [
                torch.empty((self.batch_size, self.max_length, self.kv_head, self.head_dim),
                    device='cpu', pin_memory=True, dtype=self.dtype
                ) for _ in range(self.layer_num)
            ]

    def configure_full_selector_audit_logging(
        self,
        *,
        output_root: str,
        method_configs: dict,
        dataset: str,
        model_name: str,
        sample_id: int,
        prompt_tokens: int,
        max_new_tokens: int,
        target_steps: list[int],
        extra: dict | None = None,
        store_token_details: bool = False,
    ):
        self.full_selector_audit_configs = dict(method_configs)
        self.full_selector_audit_recorders = {}
        for method_name, method_config in self.full_selector_audit_configs.items():
            method_extra = {} if extra is None else dict(extra)
            method_extra.update(
                {
                    "full_selector_method": method_name,
                    "source_method": method_config.get("source_method", method_name),
                    "selector_attn_type": method_config.get("attn_type", ""),
                    "selector_is_approx": bool(method_config.get("approx", False)),
                }
            )
            self.full_selector_audit_recorders[method_name] = VisibleTokenAuditRecorder(
                output_root=output_root,
                method_name=method_name,
                dataset=dataset,
                model_name=model_name,
                sample_id=sample_id,
                prompt_tokens=prompt_tokens,
                max_new_tokens=max_new_tokens,
                target_steps=target_steps,
                extra=method_extra,
                store_token_details=store_token_details,
            )

    def finalize_full_selector_audit_logging(self):
        if not self.full_selector_audit_recorders:
            return None
        summaries = {}
        for method_name, recorder in self.full_selector_audit_recorders.items():
            summaries[method_name] = recorder.finalize()
        self.full_selector_audit_recorders = None
        self.full_selector_audit_configs = None
        return summaries

    def configure_full_selector_probe_logging(
        self,
        *,
        output_root: str,
        method_name: str,
        dataset: str,
        model_name: str,
        sample_id: int,
        prompt_tokens: int,
        max_new_tokens: int,
        signexp_bits: list[int],
        candidate_multipliers: list[float],
        signexp_dtypes: list[str],
        gen_keep: int,
        selector_lut_group_sizes: list[int],
        selector_lut_methods: list[str],
        selector_lut_timing_records: int,
        fixed_sink_keep: int,
        record_dense_signexp_selectors: bool = True,
        retrieval_budget: float = 0.018,
        extra: dict | None = None,
    ):
        self.full_selector_probe_config = {
            "retrieval_budget": float(retrieval_budget),
            "gen_keep": int(gen_keep),
            "fixed_sink_keep": int(fixed_sink_keep),
        }
        self.full_selector_probe_recorder = NativeSelectorProbeRecorder(
            output_root=output_root,
            method_name=method_name,
            dataset=dataset,
            model_name=model_name,
            sample_id=sample_id,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            signexp_bits=signexp_bits,
            candidate_multipliers=candidate_multipliers,
            signexp_dtypes=signexp_dtypes,
            gen_keep=gen_keep,
            selector_lut_compare=True,
            selector_lut_group_sizes=selector_lut_group_sizes,
            selector_lut_methods=selector_lut_methods,
            selector_lut_timing_records=selector_lut_timing_records,
            fixed_sink_keep=fixed_sink_keep,
            record_dense_signexp_selectors=record_dense_signexp_selectors,
            extra={} if extra is None else dict(extra),
        )

    def finalize_full_selector_probe_logging(self):
        if self.full_selector_probe_recorder is None:
            return None
        summary = self.full_selector_probe_recorder.finalize()
        self.full_selector_probe_recorder = None
        self.full_selector_probe_config = None
        return summary

    
    def prefill_update_kv_cache(self, query_states, key_states, value_states, layer_idx, start_bdx):
        """
        update part of batches keys and values, start from start_bdx
        Args:
            query_states: (bsz, seq_len, num_heads, head_dim)
            key_states: (bsz, seq_len, kv_head, head_dim)
            value_states: (bsz, seq_len, kv_head, head_dim)
            layer_idx: the index of the layer
            start_bdx: the start index of the batch
        """
        bsz, seq_len, _, _ = key_states.shape
        assert bsz <= self.prefill_bsz, f"Prefilling batch size ({bsz}) should <= {self.prefill_bsz}."
        assert seq_len <= self.max_length, f"Prefilling sequence length ({seq_len}) exceeds max length ({self.max_length})."

        if self.valid_length is None:
            temp_valid_length = torch.from_numpy(seq_len - self.valid_start_list).to(torch.int32)
            for device_idx in self.device_list:
                self.valid_length_dict[device_idx] = temp_valid_length.to(device_idx)
            self.valid_length = self.valid_length_dict[self.layer_mapping[str(0)]]
        
        _valid_start = self.valid_start_list[start_bdx]
        _valid_length = seq_len - _valid_start

        self.KVreadyevents[self.layer_mapping[str(layer_idx)]].record()

        with torch.cuda.stream(self.copystream):
            self.KVreadyevents[self.layer_mapping[str(layer_idx)]].wait()    # wait for KV ready
            self.key_cache[layer_idx][start_bdx:start_bdx+bsz, :_valid_length, :, :].copy_(key_states[:, _valid_start:, :, :], non_blocking=True)
            self.value_cache[layer_idx][start_bdx:start_bdx+bsz, :_valid_length, :, :].copy_(value_states[:, _valid_start:, :, :], non_blocking=True)
            if self.signexp_key_cache is not None:
                signexp_keys = _truncate_fp16_keep_topn(
                    key_states[:, _valid_start:, :, :],
                    self.signexp_keep_bits,
                )
                self.signexp_key_cache[layer_idx][start_bdx:start_bdx+bsz, :_valid_length, :, :].copy_(signexp_keys, non_blocking=True)
            self.copyevents[self.layer_mapping[str(layer_idx)]].record()
        
        if (layer_idx == self.layer_num - 1) and (start_bdx + bsz == self.batch_size):
            self.context += seq_len
        
        return key_states[:, _valid_start:, :, :], value_states[:, _valid_start:, :, :]
    
    def sync(self, layer_idx, start_bdx):
        self.copyevents[self.layer_mapping[str(layer_idx)]].synchronize()  # wait for copy done

    
    def decode_update_kv_cache(self, key_states, value_states, layer_idx):
        """
        update all batch of the key and value cache for decoding
        Args:
            key_states: (bsz, seq_len(=1), kv_head, head_dim)
            value_states: (bsz, seq_len(=1), kv_head, head_dim)
            layer_idx: the index of the layer
        """
        self.key_cache[layer_idx][self.batch_indices, self.valid_length, :, :] = key_states[:, 0, :, :]
        self.value_cache[layer_idx][self.batch_indices, self.valid_length, :, :] = value_states[:, 0, :, :]
        if self.signexp_key_cache is not None:
            self.signexp_key_cache[layer_idx][self.batch_indices, self.valid_length, :, :] = _truncate_fp16_keep_topn(
                key_states[:, 0, :, :],
                self.signexp_keep_bits,
            )
        
        if layer_idx == self.layer_num - 1:
            self.context += 1
            for device_idx in self.device_list:
                self.valid_length_dict[device_idx] += 1
            self.valid_length = self.valid_length_dict[self.layer_mapping[str(layer_idx)]]
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

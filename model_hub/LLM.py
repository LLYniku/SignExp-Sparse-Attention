import time
import torch
import flashinfer
from termcolor import colored
from visible_audit_recorder import VisibleTokenAuditRecorder


def _iter_eos_ids(value):
    if value is None:
        return
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_eos_ids(item)
        return
    try:
        yield int(value)
    except (TypeError, ValueError):
        return


def collect_active_eos_ids(tokenizer, config=None, generation_config=None):
    eos_ids = []
    for source in (generation_config, config, tokenizer):
        if source is None:
            continue
        eos_ids.extend(_iter_eos_ids(getattr(source, "eos_token_id", None)))
    return sorted(set(eos_ids))


def decode_token_texts(tokenizer, token_ids):
    texts = []
    for token_id in token_ids:
        try:
            texts.append(tokenizer.decode([int(token_id)], skip_special_tokens=False))
        except Exception:
            texts.append("")
    return texts


class LLM:
    """
    A class representing the LLM (currently support Llama and Qwen).
    """

    def __init__(
        self, 
        model_name: str,
        max_length: int,
        dtype: torch.dtype,
        device_map: str
    ) -> None:
        """ Initializes the LLM.
        Args:
            model_name (str): The name of the model.
            max_length (int): The maximum length (prefill+decode) of sequences.
            dtype (torch.dtype): The data type for model computations.
            device_map (str): The device for model, suppor 'cuda:x' or 'auto (automatically use all visible GPUs)'.
        """
        self.model_name = model_name
        self.max_length = max_length
        self.dtype = dtype
        self.device_map = device_map


    def layer_prefill(self, layer_idx, start_bdx, hidden_states):
        # print(f'Layer = {layer_idx}, start_bdx = {start_bdx}')

        bsz, seq_len, dim = hidden_states.shape
        layer = self.layers[layer_idx]
        
        # original hidden_states used as residual, clone a new one to process
        temp_hidden_states = hidden_states.clone()
        temp_hidden_states = self.layernorm(temp_hidden_states, layer.input_layernorm_variance_epsilon, layer.input_layernorm_weight)
        
        query_states, key_states, value_states = self.wqkv(temp_hidden_states, layer)
        del temp_hidden_states
        query_states, key_states = self.position_embedd(query_states, key_states)

        query_states = query_states.view(bsz, seq_len, self.num_heads, self.head_dim) # reshape [bs, seq_len, dim] => [bs, seq_len, head, head_dim]
        key_states = key_states.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)

        key_states, value_states = self.kv_cache.prefill_update_kv_cache(query_states, key_states, value_states, layer_idx, start_bdx)
        temp_attn_out = self.prefill_attention(query_states, key_states, value_states, layer_idx)
        self.kv_cache.sync(layer_idx, start_bdx)
        del query_states, key_states, value_states

        hidden_states += self.wo(temp_attn_out, layer, bsz, seq_len, dim)
        del temp_attn_out

        # post attention
        residual = hidden_states.clone()

        hidden_states = self.layernorm(hidden_states, layer.post_attention_layernorm_variance_epsilon, layer.post_attention_layernorm_weight)
        # faster when split batches
        for batch_idx in range(0, bsz, 1):
            # chunk for lower memory comsumption, especially for 1M context
            for start_idx in range(0, seq_len, 65536):
                end_idx = min(seq_len, start_idx + 65536)
                hidden_states[batch_idx:batch_idx+1, start_idx:end_idx, :] = self.mlp(hidden_states[batch_idx:batch_idx+1, start_idx:end_idx, :], layer)

        hidden_states += residual
        del residual

        return hidden_states


    def layer_decode(self, layer_idx, hidden_states):
        # print(f'Layer = {layer_idx}')

        residual = hidden_states
        bsz, seq_len, dim = hidden_states.shape
        # assert seq_len == 1, f"Error: seq_len should be 1 for decoding, but got {seq_len}."
        layer = self.layers[layer_idx]

        hidden_states = self.layernorm(hidden_states, layer.input_layernorm_variance_epsilon, layer.input_layernorm_weight)
        
        query_states, key_states, value_states = self.wqkv(hidden_states, layer)
        query_states, key_states = self.position_embedd(query_states, key_states)

        query_states = query_states.view(bsz, seq_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)

        key_states, value_states = self.kv_cache.decode_update_kv_cache(key_states, value_states, layer_idx)
        attn_out = self.decode_attention(query_states, key_states, value_states, layer_idx)
        hidden_states = self.wo(attn_out, layer, bsz, seq_len, dim)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layernorm(hidden_states, layer.post_attention_layernorm_variance_epsilon, layer.post_attention_layernorm_weight)
        hidden_states = self.mlp(hidden_states, layer)
        hidden_states = residual + hidden_states

        return hidden_states


    def prefill_forward(self, inputs_ids):
        bsz, seq_len = inputs_ids.shape
        device = inputs_ids.device

        last_hidden_states = torch.empty((bsz, 1, self.hidden_size), dtype=self.dtype, device=device).contiguous()
        for start_bdx in range(0, bsz, self.prefill_bsz):
            end_bdx = min(bsz, start_bdx + self.prefill_bsz)
            hidden_states = self.word_embedding(inputs_ids[start_bdx:end_bdx])  # [prefill_batch_size, seq_len, hidden_size]

            if self.num_gpus > 1:
                for ldx in range(self.num_layers):
                    hidden_states = self.layer_prefill(ldx, start_bdx, hidden_states)
                    hidden_states = self.parameter_move(hidden_states, ldx)
                last_hidden_states[start_bdx:end_bdx] = hidden_states[:, -1:, :].to(self.layers[0].device)
            else:
                for ldx in range(self.num_layers):
                    hidden_states = self.layer_prefill(ldx, start_bdx, hidden_states)
                last_hidden_states[start_bdx:end_bdx] = hidden_states[:, -1:, :]
        
        last_hidden_states = self.layernorm(last_hidden_states, self.norm_variance_epsilon, self.norm_weight)
        logits = self.lm(last_hidden_states)
        
        return logits
        

    def decode_forward(self, inputs_ids):
        hidden_states = self.word_embedding(inputs_ids)

        if self.num_gpus > 1:
            for ldx in range(self.num_layers):
                hidden_states = self.layer_decode(ldx, hidden_states)
                hidden_states = self.parameter_move(hidden_states, ldx)
            hidden_states = hidden_states.to(self.layers[0].device)
        else:
            for ldx in range(self.num_layers):
                hidden_states = self.layer_decode(ldx, hidden_states)
        
        hidden_states = self.layernorm(hidden_states, self.norm_variance_epsilon, self.norm_weight)
        logits = self.lm(hidden_states)
        
        return logits


    def sampling(self, logits, do_sample=False, temperature=0.6, top_p=0.95, top_k=20):
        if not do_sample:
            output_ids = logits.argmax(dim=-1)  # [bsz, 1], torch.int64
        else:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)  # [bsz, 1, vocab_size]
            probs = probs.squeeze(1) # [bsz, vocab_size]
            if top_k != 0:
                output_ids = flashinfer.sampling.top_k_top_p_sampling_from_probs(probs, top_p=top_p, top_k=top_k)
            else:
                output_ids = flashinfer.sampling.top_p_sampling_from_probs(probs, top_p=top_p)
            output_ids = output_ids.unsqueeze(1) # [bsz, 1], torch.int32

        return output_ids


    def inference(self, inputs_ids, do_sample=False, temperature=0.6, top_p=0.95, top_k=20, ignore_eos=True):
        outputs_ids = []    # multi iteration, multi request
        output_ids = []     # single iteration, multi request
        active_eos_ids = collect_active_eos_ids(
            tokenizer=self.tokenizer,
            config=getattr(self, "config", None),
            generation_config=getattr(self, "generation_config", None),
        )
        self.last_generation_stop_reason = "max_new_tokens"
        self.last_generation_eos_observed = False
        self.last_generation_stop_eos_token_id = None
        self.last_generation_stop_eos_token_text = None
        self.last_generation_active_eos_ids = list(active_eos_ids)
        self.last_generation_active_eos_texts = decode_token_texts(self.tokenizer, active_eos_ids)
        self.last_generated_new_tokens = 0
        self.last_generation_ignore_eos = bool(ignore_eos)
        
        # Prefilling
        print("Start prefilling ...")
        torch.cuda.synchronize()
        prefill_start = time.time()

        logits = self.prefill_forward(inputs_ids=inputs_ids)
        output_ids = self.sampling(logits, do_sample=do_sample, temperature=temperature, top_p=top_p, top_k=top_k)
        outputs_ids.append(output_ids)
        self.move()

        torch.cuda.synchronize()
        prefill_end = time.time()
        print(colored(f"Prefilling latency: {round((prefill_end - prefill_start), 4)} s", 'green'))

        # CUDAGraph Capture (if enabled)
        if self.attention_type == "RetroInfer":
            self.kv_cache.capture_cuda_graph()
        
        # check if generation reaches any standard EOS token from tokenizer/config/generation_config
        if not ignore_eos:
            if not active_eos_ids:
                raise ValueError("stop_on_eos=True but no EOS token ids were found from tokenizer/config/generation_config")
            end_of_text = torch.zeros((self.batch_size, 1), dtype=torch.bool, device=inputs_ids.device)
            eos_tokens = torch.tensor(active_eos_ids, dtype=output_ids.dtype, device=output_ids.device)
            eos_hits = torch.isin(output_ids, eos_tokens)
            end_of_text |= eos_hits
            if eos_hits.any():
                eos_id = int(output_ids[eos_hits][0].item())
                self.last_generation_eos_observed = True
                self.last_generation_stop_eos_token_id = eos_id
                self.last_generation_stop_eos_token_text = decode_token_texts(self.tokenizer, [eos_id])[0]
            if end_of_text.all():
                self.last_generation_stop_reason = "eos"
                print(colored("All sequences have reached an active EOS token after prefill, stop decoding.", 'yellow'))
        
        # Decoding
        print("Start decoding ...")
        decode_start = time.time()

        if self.last_generation_stop_reason != "eos":
            for _ in range(self.max_new_length-1):
                logits = self.decode_forward(inputs_ids=output_ids)
                output_ids = self.sampling(logits, do_sample=do_sample, temperature=temperature, top_p=top_p, top_k=top_k)
                outputs_ids.append(output_ids)
                if not ignore_eos:
                    eos_hits = torch.isin(output_ids, eos_tokens)
                    end_of_text |= eos_hits
                    if eos_hits.any():
                        self.last_generation_eos_observed = True
                        if self.last_generation_stop_eos_token_id is None:
                            eos_id = int(output_ids[eos_hits][0].item())
                            self.last_generation_stop_eos_token_id = eos_id
                            self.last_generation_stop_eos_token_text = decode_token_texts(self.tokenizer, [eos_id])[0]
                    if end_of_text.all():
                        self.last_generation_stop_reason = "eos"
                        print(colored("All sequences have reached an active EOS token, stop decoding.", 'yellow'))
                        break

        decode_end = time.time()
        decode_elapsed = decode_end - decode_start
        decode_steps = max(len(outputs_ids) - 1, 0)
        print(colored(
            f"Decoding latency: {round(decode_elapsed, 4)} s "
            f"({round(decode_elapsed * 1000 / decode_steps, 2) if decode_steps else 0.0} ms/step), "
            f"Throughput: {round(self.batch_size * decode_steps / decode_elapsed, 2) if decode_elapsed > 0 else 0.0} tokens/s",
            'green'
        ))

        print(colored(f"End2End Latency: {round((prefill_end - prefill_start + decode_end - decode_start), 4)} s\n", 'green'))
        
        self.last_generated_new_tokens = len(outputs_ids)
        outputs_ids_tensor = torch.cat(outputs_ids, dim=-1)
        if not ignore_eos:
            all_eos_hits = torch.isin(outputs_ids_tensor, eos_tokens)
            self.last_generation_eos_observed = bool(self.last_generation_eos_observed or all_eos_hits.any().item())
            if self.last_generation_stop_eos_token_id is None and all_eos_hits.any():
                eos_id = int(outputs_ids_tensor[all_eos_hits][0].item())
                self.last_generation_stop_eos_token_id = eos_id
                self.last_generation_stop_eos_token_text = decode_token_texts(self.tokenizer, [eos_id])[0]
            if (
                self.last_generation_stop_reason != "eos"
                and self.last_generation_eos_observed
                and self.last_generated_new_tokens < self.max_new_length
            ):
                self.last_generation_stop_reason = "eos"
        outputs_ids = outputs_ids_tensor.tolist()
        
        return outputs_ids


    def generate(self, attention_type, inputs_ids, attention_masks, max_new_length, attn_config,
                 do_sample=False, temperature=0.6, top_p=0.95, top_k=20, ignore_eos=True, 
                 prefill_bsz=1, prefill_method="full"):
        """ LLM Inference.
        Args:
            attention_type: str, Full_Flash_Attn or RetroInfer
            input_ids (torch.tensor): The input of LLM.
            attention_masks (torch.tensor): The attention masks of LLM.
            max_new_length (int): The maximum length of generated sequences.
            attn_config (dict): The decoding attention configuration.
            do_sample, temperature, top_p, top_k, ignore_eos: The sampling parameters.
            prefill_bsz (int): The batch size for prefill.
            prefill_method (str): The method for prefill, support full and xattn.
        """
        self.attention_type = attention_type

        bs, input_length = inputs_ids.shape
        self.batch_size = bs
        self.input_length = input_length
        self.max_new_length = max_new_length
        assert self.input_length + self.max_new_length <= self.max_length, \
            f"Error: input_length({self.input_length}) + max_new_length({self.max_new_length}) exceeds max_length({self.max_length})"

        # compute valid start position for each sequence
        valid_start = attention_masks.shape[1] - torch.sum(attention_masks, dim=-1).detach().cpu().numpy()
        del attention_masks

        self.prefill_bsz = min(prefill_bsz, self.batch_size)
        self.prefill_method = prefill_method
        # set prefill batch size to 1 and prefill method to full attention if input sequences are not in the same length
        if not (valid_start == 0).all():
            self.prefill_bsz = 1
            self.prefill_method = "full"

        print("Allocate GPU buffers and CPU pin memory ...")
        self.init_kv_cache(valid_start, attn_config)
        self.last_budget_summary = None
        self.last_topk_overlap_summary = None
        self.last_selector_probe_summary = None
        self.last_visible_audit_summary = None
        self.last_full_selector_audit_summary = None
        self.last_full_selector_probe_summary = None
        budget_context = getattr(self, "budget_context", None)
        if (
            self.attention_type == "RetroInfer"
            and budget_context is not None
            and hasattr(self.kv_cache, "configure_budget_logging")
        ):
            self.kv_cache.configure_budget_logging(
                output_root=budget_context["output_root"],
                dataset=budget_context["dataset"],
                model_name=budget_context["model_name"],
                attn_type=budget_context["attn_type"],
                sample_id=budget_context["sample_id"],
                prompt_tokens=budget_context["prompt_tokens"],
                max_new_tokens=max_new_length,
                extra=budget_context.get("extra"),
            )
        topk_overlap_context = getattr(self, "topk_overlap_context", None)
        if (
            self.attention_type == "RetroInfer"
            and topk_overlap_context is not None
            and hasattr(self.kv_cache, "configure_topk_overlap_logging")
        ):
            self.kv_cache.configure_topk_overlap_logging(
                output_root=topk_overlap_context["output_root"],
                method_name=topk_overlap_context["method_name"],
                dataset=topk_overlap_context["dataset"],
                model_name=topk_overlap_context["model_name"],
                sample_id=topk_overlap_context["sample_id"],
                prompt_tokens=topk_overlap_context["prompt_tokens"],
                max_new_tokens=max_new_length,
                gen_keep=topk_overlap_context.get("gen_keep", 1024),
                extra=topk_overlap_context.get("extra"),
            )
        selector_probe_context = getattr(self, "selector_probe_context", None)
        if (
            self.attention_type == "RetroInfer"
            and selector_probe_context is not None
            and hasattr(self.kv_cache, "configure_selector_probe_logging")
        ):
            self.kv_cache.configure_selector_probe_logging(
                output_root=selector_probe_context["output_root"],
                method_name=selector_probe_context["method_name"],
                dataset=selector_probe_context["dataset"],
                model_name=selector_probe_context["model_name"],
                sample_id=selector_probe_context["sample_id"],
                prompt_tokens=selector_probe_context["prompt_tokens"],
                max_new_tokens=max_new_length,
                signexp_bits=selector_probe_context.get("signexp_bits", [2, 3, 4]),
                candidate_multipliers=selector_probe_context.get(
                    "candidate_multipliers",
                    [1.0, 2.0, 4.0],
                ),
                signexp_dtypes=selector_probe_context.get("signexp_dtypes", ["fp16"]),
                gen_keep=selector_probe_context.get("gen_keep", 1024),
                selector_lut_compare=selector_probe_context.get("selector_lut_compare", False),
                selector_lut_group_sizes=selector_probe_context.get("selector_lut_group_sizes", [4, 8]),
                selector_lut_methods=selector_probe_context.get(
                    "selector_lut_methods",
                    ["direct_ternary", "as"],
                ),
                selector_lut_timing_records=selector_probe_context.get(
                    "selector_lut_timing_records",
                    64,
                ),
                fixed_sink_keep=selector_probe_context.get("fixed_sink_keep", 0),
                extra=selector_probe_context.get("extra"),
            )
        visible_audit_context = getattr(self, "visible_audit_context", None)
        if visible_audit_context is not None:
            if hasattr(self.kv_cache, "configure_visible_audit_logging"):
                self.kv_cache.configure_visible_audit_logging(
                    output_root=visible_audit_context["output_root"],
                    method_name=visible_audit_context["method_name"],
                    dataset=visible_audit_context["dataset"],
                    model_name=visible_audit_context["model_name"],
                    sample_id=visible_audit_context["sample_id"],
                    prompt_tokens=visible_audit_context["prompt_tokens"],
                    max_new_tokens=max_new_length,
                    target_steps=visible_audit_context.get("target_steps", []),
                    extra=visible_audit_context.get("extra"),
                    store_token_details=visible_audit_context.get("store_token_details", True),
                )
            else:
                self.kv_cache.visible_audit_recorder = VisibleTokenAuditRecorder(
                    output_root=visible_audit_context["output_root"],
                    method_name=visible_audit_context["method_name"],
                    dataset=visible_audit_context["dataset"],
                    model_name=visible_audit_context["model_name"],
                    sample_id=visible_audit_context["sample_id"],
                    prompt_tokens=visible_audit_context["prompt_tokens"],
                    max_new_tokens=max_new_length,
                    target_steps=visible_audit_context.get("target_steps", []),
                    extra=visible_audit_context.get("extra", {}),
                    store_token_details=visible_audit_context.get("store_token_details", True),
                )
        full_selector_audit_context = getattr(self, "full_selector_audit_context", None)
        if (
            self.attention_type == "Full_Flash_Attn"
            and full_selector_audit_context is not None
            and hasattr(self.kv_cache, "configure_full_selector_audit_logging")
        ):
            prompt_length = torch.from_numpy(self.input_length - valid_start).to(torch.int32)
            self.kv_cache.prompt_length_dict = {
                device_idx: prompt_length.to(device_idx)
                for device_idx in self.kv_cache.device_list
            }
            self.kv_cache.prompt_length = self.kv_cache.prompt_length_dict[self.layer_mapping[str(0)]]
            self.kv_cache.configure_full_selector_audit_logging(
                output_root=full_selector_audit_context["output_root"],
                method_configs=full_selector_audit_context["method_configs"],
                dataset=full_selector_audit_context["dataset"],
                model_name=full_selector_audit_context["model_name"],
                sample_id=full_selector_audit_context["sample_id"],
                prompt_tokens=full_selector_audit_context["prompt_tokens"],
                max_new_tokens=max_new_length,
                target_steps=full_selector_audit_context.get("target_steps", []),
                extra=full_selector_audit_context.get("extra"),
                store_token_details=full_selector_audit_context.get("store_token_details", False),
            )
        full_selector_probe_context = getattr(self, "full_selector_probe_context", None)
        if (
            self.attention_type == "Full_Flash_Attn"
            and full_selector_probe_context is not None
            and hasattr(self.kv_cache, "configure_full_selector_probe_logging")
        ):
            prompt_length = torch.from_numpy(self.input_length - valid_start).to(torch.int32)
            self.kv_cache.prompt_length_dict = {
                device_idx: prompt_length.to(device_idx)
                for device_idx in self.kv_cache.device_list
            }
            self.kv_cache.prompt_length = self.kv_cache.prompt_length_dict[self.layer_mapping[str(0)]]
            self.kv_cache.configure_full_selector_probe_logging(
                output_root=full_selector_probe_context["output_root"],
                method_name=full_selector_probe_context["method_name"],
                dataset=full_selector_probe_context["dataset"],
                model_name=full_selector_probe_context["model_name"],
                sample_id=full_selector_probe_context["sample_id"],
                prompt_tokens=full_selector_probe_context["prompt_tokens"],
                max_new_tokens=max_new_length,
                signexp_bits=full_selector_probe_context.get("signexp_bits", [2]),
                candidate_multipliers=full_selector_probe_context.get("candidate_multipliers", [1.0]),
                signexp_dtypes=full_selector_probe_context.get("signexp_dtypes", ["bf16"]),
                gen_keep=full_selector_probe_context.get("gen_keep", 1024),
                selector_lut_group_sizes=full_selector_probe_context.get("selector_lut_group_sizes", [8]),
                selector_lut_methods=full_selector_probe_context.get("selector_lut_methods", ["as"]),
                selector_lut_timing_records=full_selector_probe_context.get("selector_lut_timing_records", 0),
                fixed_sink_keep=full_selector_probe_context.get("fixed_sink_keep", 4),
                record_dense_signexp_selectors=full_selector_probe_context.get(
                    "record_dense_signexp_selectors",
                    True,
                ),
                retrieval_budget=full_selector_probe_context.get("retrieval_budget", 0.018),
                extra=full_selector_probe_context.get("extra"),
            )
        c25_mass_dump_context = getattr(self, "c25_mass_dump_context", None)
        if self.attention_type == "Full_Flash_Attn" and c25_mass_dump_context is not None:
            prompt_length = torch.from_numpy(self.input_length - valid_start).to(torch.int32)
            self.kv_cache.prompt_length_dict = {
                device_idx: prompt_length.to(device_idx)
                for device_idx in self.kv_cache.device_list
            }
            self.kv_cache.prompt_length = self.kv_cache.prompt_length_dict[self.layer_mapping[str(0)]]
            self.kv_cache.c25_mass_dump_context = dict(c25_mass_dump_context)

        outputs = self.inference(
            inputs_ids, 
            do_sample=do_sample, 
            temperature=temperature, 
            top_p=top_p, 
            top_k=top_k,
            ignore_eos=ignore_eos
        )

        if hasattr(self.kv_cache, "finalize_budget_logging"):
            self.last_budget_summary = self.kv_cache.finalize_budget_logging()
        if hasattr(self.kv_cache, "finalize_topk_overlap_logging"):
            self.last_topk_overlap_summary = self.kv_cache.finalize_topk_overlap_logging()
        if hasattr(self.kv_cache, "finalize_selector_probe_logging"):
            self.last_selector_probe_summary = self.kv_cache.finalize_selector_probe_logging()
        if hasattr(self.kv_cache, "finalize_visible_audit_logging"):
            self.last_visible_audit_summary = self.kv_cache.finalize_visible_audit_logging()
        elif getattr(self.kv_cache, "visible_audit_recorder", None) is not None:
            self.last_visible_audit_summary = self.kv_cache.visible_audit_recorder.finalize()
            self.kv_cache.visible_audit_recorder = None
        if hasattr(self.kv_cache, "finalize_full_selector_audit_logging"):
            self.last_full_selector_audit_summary = self.kv_cache.finalize_full_selector_audit_logging()
        if hasattr(self.kv_cache, "finalize_full_selector_probe_logging"):
            self.last_full_selector_probe_summary = self.kv_cache.finalize_full_selector_probe_logging()

        return outputs

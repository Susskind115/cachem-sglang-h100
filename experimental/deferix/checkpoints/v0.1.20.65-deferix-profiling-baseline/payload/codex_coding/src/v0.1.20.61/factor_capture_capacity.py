"""CPU-only bounds for the fixed token-to-Factor capture mapping."""


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def capture_mapping_capacity(runtime):
    """Resolve once after runtime initialization, before any graph capture.

    Chunk size is an aggregate budget, independent of request-slot count.
    Unchunked admission permits the first request to exceed max_prefill_tokens.
    """
    runner = runtime.model_runner
    args = runner.server_args
    for name in ("enable_dynamic_chunking", "enable_mixed_chunk"):
        if getattr(args, name, False):
            raise ValueError(f"Full Factor mapping does not support {name}")
    if getattr(args, "dllm_algorithm", None):
        raise ValueError("Full Factor mapping does not support diffusion scheduling")
    chunk = getattr(args, "chunked_prefill_size", None)
    if isinstance(chunk, bool) or not isinstance(chunk, int) or (chunk != -1 and chunk <= 0):
        raise ValueError("chunked_prefill_size must be resolved to -1 or a positive integer")
    prefill = _positive(args.max_prefill_tokens, "max_prefill_tokens")
    if chunk > 0:
        model_impl = getattr(args, "model_impl", "")
        if (
            getattr(getattr(runner, "model_config", None), "is_multimodal", False)
            and str(getattr(model_impl, "value", model_impl)).lower() == "transformers"
        ):
            raise ValueError("Transformers multimodal scheduling disables chunking")
        batch_bound = chunk
    else:
        single = getattr(runtime, "max_req_input_len", None)
        if single is None:
            single = getattr(runner, "max_req_input_len", None)
        if single is None:
            context = _positive(
                getattr(getattr(runner, "model_config", None), "context_len", None),
                "model_config.context_len (required for unchunked prefill)",
            )
            pool = getattr(runner, "effective_max_total_num_tokens", None)
            if pool is None:
                # Model context alone is a conservative legal input ceiling.
                single = context
            else:
                # TpModelWorker.get_worker_info: max_req_len minus five tokens.
                single = min(
                    context - 1,
                    _positive(pool, "effective_max_total_num_tokens")
                    * _positive(getattr(runner, "dcp_size", 1), "dcp_size") - 1,
                ) - 5
        batch_bound = max(prefill, _positive(single, "max_req_input_len"))

    config = getattr(args, "cuda_graph_config", None)
    if config is not None:
        graph = config["prefill"]
        if graph.backend == "disabled":
            return batch_bound
        buckets = getattr(graph, "bs", None)
        ceiling = getattr(graph, "max_bs", None)
    else:
        if getattr(args, "disable_prefill_cuda_graph", False):
            return batch_bound
        buckets = getattr(args, "cuda_graph_bs_prefill", None)
        ceiling = getattr(args, "cuda_graph_max_bs_prefill", None)
    bounds = [_positive(x, "prefill graph bucket") for x in (buckets or [])]
    if ceiling is not None:
        bounds.append(_positive(ceiling, "prefill graph max_bs"))
    if not bounds:
        raise ValueError("Enabled prefill graph requires resolved token buckets or max_bs")
    return max(batch_bound, *bounds)

# DeepSeek V4 Flash: Ascend KV-cache registrations and specs

This table describes the registrations made by vLLM-Ascend 0.23.0 for an A3
deployment with `cache_config.block_size=32`.

For one decoder attention layer, let

```text
P = model.layers.i.self_attn
C = vllm_config.cache_config.cache_dtype       # default: "auto"
H = config.head_dim                            # DeepSeek V4: 512
H_idx = config.index_head_dim                  # DeepSeek V4: 128
W = config.sliding_window                      # standard DeepSeek V4: 128
```

On A3, the DeepSeek V4 block-size table is:

```text
DSV4_BLOCK_SIZES[32] = [[32, 32, 2, 8], [4160, 32768]]
                         |   |   |  |      |       |
                         MLA SWA C4 C128   pad-1   pad-2
```

The source mapping is [`DSV4_BLOCK_SIZES`](../vllm-ascend/vllm_ascend/models/layer/attention/layer.py#L32).
The outer wrapper and inner attention are constructed in
[`dsa.py`](../vllm-ascend/vllm_ascend/ops/dsa.py#L61), while the cache-specific
constructors are in [`deepseek_v4.py`](../vllm-ascend/vllm_ascend/models/deepseek_v4.py#L108)
and [`layer.py`](../vllm-ascend/vllm_ascend/models/layer/attention/layer.py#L175).

| Registered name | Registered class | Presence and manager | KV-cache spec and effective values |
|---|---|---|---|
| `P` | `AscendDeepseekSparseAttention` | Every attention layer; no KV-cache manager | No `KVCacheSpec`. This is the outer execution wrapper. It is registered in `static_forward_context`, but it is not an `AttentionLayerBase` cache entry. |
| `P.attn` | `DSAAttention` | C4 layer; `CompressAttentionManager` | `AscendMLAAttentionSpec(block_size=32, num_kv_heads=1, head_size=512, dtype=kv_cache_dtype_str_to_dtype(C, model_config), model_version="deepseek_v4", compress_ratio=4, cache_dtype_str=C)`. Effective defaults: `alignment=None`, `scale_dim=0`, `scale_dtype=torch.int8`, `sparse_head_dim=None`, `cache_sparse_sfa_c8=False`, `cache_sparse_li_c8=False`, `c8_k_cache_dtype=torch.int8`, `c8_k_scale_cache_dtype=torch.float16`, `sfa_dcp_replicated_indexer_size=1`, `page_size_padded=None`, `kv_quant_mode=NONE`, `head_size_v=512`, `sliding_window=None`, `attention_chunk_size=None`. |
| `P.attn` | `DSAAttention` | C128 layer; `CompressAttentionManager` | Same `AscendMLAAttentionSpec` arguments as the C4 row, except `compress_ratio=128`. |
| `P.attn` | `DSAAttention` | SWA-only layer (`compress_ratio <= 1`; the Ascend helper returns `0` when no ratio is configured) | `get_kv_cache_spec()` returns `None`. Its SWA cache is registered separately as `P.swa_cache`. |
| `P.swa_cache` | `AscendDeepseekV4SWACache` | Every attention layer; `SlidingWindowManager` | `AscendSlidingWindowMLASpec(block_size=32, num_kv_heads=1, head_size=512, dtype=torch.bfloat16, sliding_window=W=128, cache_dtype_str=C, model_version="deepseek_v4", alignment=None)`. Effective defaults: `compress_ratio=1`, `page_size_padded=None` before later grouping, `kv_quant_mode=NONE`, `head_size_v=512`. |
| `P.compressor.state_cache` | `AscendCompressorStateCache` | C4 layer; `SlidingWindowManager` | `AscendSlidingWindowMLASpec(block_size=2, num_kv_heads=1, head_size=2048, dtype=torch.float32, sliding_window=8, alignment=None, page_size_padded=32768)`. Effective defaults: `cache_dtype_str=None`, `compress_ratio=1`, `model_version=None`, `kv_quant_mode=NONE`, `head_size_v=2048`. Here `head_size=2 * coff * H`, with `coff=2` because C4 uses overlap. |
| `P.compressor.state_cache` | `AscendCompressorStateCache` | C128 layer; `SlidingWindowManager` | `AscendSlidingWindowMLASpec(block_size=8, num_kv_heads=1, head_size=1024, dtype=torch.float32, sliding_window=128, alignment=None, page_size_padded=32768)`. Effective defaults: `cache_dtype_str=None`, `compress_ratio=1`, `model_version=None`, `kv_quant_mode=NONE`, `head_size_v=1024`. Here `head_size=2 * H`; C128 has no overlap. |
| `P.indexer.k_cache` | `AscendDeepseekV4IndexerCache` | C4 layer only; `CompressAttentionManager` | `AscendMLAAttentionSpec(block_size=32, num_kv_heads=1, head_size=128, dtype=torch.int8, model_version="deepseek_v4", compress_ratio=4, cache_dtype_str=C, scale_dim=1, scale_dtype=torch.float16)`. Effective defaults: `alignment=None`, `sparse_head_dim=None`, `cache_sparse_sfa_c8=False`, `cache_sparse_li_c8=False`, `c8_k_cache_dtype=torch.int8`, `c8_k_scale_cache_dtype=torch.float16`, `sfa_dcp_replicated_indexer_size=1`, `page_size_padded=None`, `kv_quant_mode=NONE`, `head_size_v=128`. |
| `P.indexer.compressor.state_cache` | `AscendCompressorStateCache` | C4 layer only; `SlidingWindowManager` | `AscendSlidingWindowMLASpec(block_size=2, num_kv_heads=1, head_size=512, dtype=torch.float32, sliding_window=8, alignment=None, page_size_padded=4160)`. Effective defaults: `cache_dtype_str=None`, `compress_ratio=1`, `model_version=None`, `kv_quant_mode=NONE`, `head_size_v=512`. Here `head_size=2 * coff * H_idx = 2 * 2 * 128`. |

## Important interpretation

- The `compress_ratio` stored in the **compressor-state** spec is `1` because
  `AscendCompressorStateCache` does not pass that field to
  `AscendSlidingWindowMLASpec`; the cache object's own `compress_ratio` remains
  `4` or `128` and determines its state dimensions and sliding window.
- `block_size=32` is the scheduler/full-MLA/SWA block size. The compressor-state
  specs intentionally use physical state block sizes `2` (C4) and `8` (C128).
- `page_size_padded` is in bytes. For this A3 mapping, the C4 indexer state uses
  `4160` bytes, while the main C4 state and C128 state use `32768` bytes.
- `P` is excluded when vLLM collects KV specs because
  [`get_kv_cache_spec()`](../vllm/vllm/v1/worker/gpu/attn_utils.py#L39) filters
  `static_forward_context` by `AttentionLayerBase`. `P.attn` is also omitted
  when its compression ratio is `<= 1` because it returns `None`.
- Ascend subsequently groups MLA specs by compression ratio and SWA/state specs
  by sliding-window block size. During that grouping, an SWA spec whose direct
  constructor value is `page_size_padded=None` may receive a padding value to
  match the full-MLA page-size buckets.
- The `P(4DP4TP)` and `D(16DP1TP)` topology does not change these per-layer
  constructor values. In particular, all of these specs use
  `num_kv_heads=1`; topology changes replication and capacity, not the
  registration names or per-layer spec fields.


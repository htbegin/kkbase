# Inferred `KVCacheConfig` for DeepSeek-V4 Flash on A3

This note infers the returned `KVCacheConfig` for the configuration discussed
in this investigation:

- vLLM commit `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`;
- vLLM-Ascend branch `dev_v0.23.0`, commit
  `55ebfc47cc62efee3d679e44dfaa8d338c38a003`;
- Atlas A3, `cache_config.block_size=32`;
- DeepSeek-V4-Flash with one MTP layer (`num_speculative_tokens=1`);
- `PP=1`; the P/D DP/TP choices do not change the per-rank layer layout.

The exact integer value of `num_blocks` cannot be known from the command line
alone: it depends on each worker's profiled `available_memory` and any
`num_gpu_blocks_override`. The structure and tensor count can be inferred
exactly.

## Model-layer counts

The local DeepSeek-V4-Flash model description has 43 main layers and the
following compression-ratio array ([model config](../lmcache/docs/source/_static/modelconfig.json#L79-L88)):

```text
[0, 0] + [4, 128] * 20 + [4, 0]
```

Thus the main model contains:

```text
21 C4 layers:       indices 2, 4, 6, ..., 42
20 C128 layers:     indices 3, 5, 7, ..., 41
 2 SWA-only layers: indices 0 and 1
```

The final `0` at index 43 is used by the one MTP layer. Its attention module
has no compressed MLA cache (`compress_ratio=0`), but it does have an SWA
cache.

For notation below:

```text
A4_i   = model.layers.i.self_attn.attn                 (C4 main MLA)
I4_i   = model.layers.i.self_attn.indexer.k_cache      (C4 indexer MLA)
A128_i = model.layers.i.self_attn.attn                 (C128 main MLA)
S_i    = model.layers.i.self_attn.swa_cache            (main-model SWA)
C4_i   = model.layers.i.self_attn.compressor.state_cache
J4_i   = model.layers.i.self_attn.indexer.compressor.state_cache
C128_i = model.layers.i.self_attn.compressor.state_cache
M      = mtp.0.self_attn.swa_cache                     (MTP SWA)
```

The `A4_i`/`A128_i` and state aliases use different layer-index sets, so the
same textual suffix is intentional.

## Page and block values

For A3, the DeepSeek-V4 table is
`DSV4_BLOCK_SIZES[32] = [[32, 32, 2, 8], [4160, 32768]]`
([source](../vllm-ascend/vllm_ascend/models/layer/attention/layer.py#L32-L38)):

```text
                  block_size       page_size_bytes after padding
C4 main MLA             32                    32768
C4 indexer MLA          32                     4160
C128 main MLA           32                    32768
SWA                     32                    32768
C4 compressor state      2                    32768
C4 indexer state         2                     4160
C128 compressor state    8                    32768
```

The two canonical page buckets used by the allocator are therefore:

```python
page_sizes = [4160, 32768]
layer_tuple_page_bytes = 4160 + 32768 = 36928
```

## `kv_cache_groups`

`group_and_unify_kv_cache_specs()` first produces five logical uniform specs
([Ascend grouping](../vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_utils.py#L150-L181)):

| Logical spec | Layer-name count | Page buckets | Raw tuple count |
|---|---:|---|---:|
| C4 MLA (`A4_i`, `I4_i`) | 42 | 21 x 32768, 21 x 4160 | 21 |
| C128 MLA (`A128_i`) | 20 | 20 x 32768 | 20 |
| SWA (`S_i`, `M`) | 44 | 44 x 32768 | 44 |
| C4 state (`C4_i`, `J4_i`) | 42 | 21 x 32768, 21 x 4160 | 21 |
| C128 state (`C128_i`) | 20 | 20 x 32768 | 20 |

The current model's first-seen SWA block-size order is 32, 2, 8. The grouping
code chooses common tuple granularity 22 and pads the raw tuple counts
`[21, 20, 44, 21, 20]` to `[22, 22, 44, 22, 22]`. It then interleaves the 44
SWA tuples into two 22-name groups ([group construction](../vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_utils.py#L206-L273)).

Consequently, the six returned `KVCacheGroupSpec` objects are structurally:

| Group | `layer_names` | Inner page buckets | `is_eagle_group` |
|---|---|---|---|
| `G0` C4 MLA | 21 `A4_i` + 21 `I4_i` | 32768 + 4160 | `False` |
| `G1` C128 MLA | 20 `A128_i` | 32768 | `False` |
| `G2` SWA-0 | `S_0, S_2, ..., S_42` | 32768 | `False` |
| `G3` SWA-1 | `S_1, S_3, ..., S_41, M` | 32768 | `True` |
| `G4` C4 state | 21 `C4_i` + 21 `J4_i` | 32768 + 4160 | `False` |
| `G5` C128 state | 20 `C128_i` | 32768 | `False` |

`G3` is the group containing the last (MTP) KV-cache layer; vLLM marks that
group as the EAGLE/MTP group.

## Exact structural value of `KVCacheConfig`

The dataclass has `num_blocks`, `kv_cache_tensors`, and `kv_cache_groups`
([definition](../vllm/vllm/v1/kv_cache_interface.py#L854-L871)). For this setup:

```python
MTP_count = 1
longest_non_mtp_bucket = 22
planner_num_layer_tuples = longest_non_mtp_bucket + MTP_count  # 23
```

The Ascend planner computes the block count as ([planner](../vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_utils.py#L293-L322)):

```python
N0 = available_memory // (36928 * 23)  # available_memory // 849344
N = may_override_num_blocks(vllm_config, N0)
```

Here `N` is the returned `kv_cache_config.num_blocks` before the multi-worker
normalization. `get_kv_cache_configs()` later changes every worker to the
minimum `N` across workers and shrinks tensor sizes proportionally.

The returned object is therefore exactly describable as:

```python
KVCacheConfig(
    num_blocks=N,
    kv_cache_tensors=[45 KVCacheTensor descriptors],
    kv_cache_groups=[G0, G1, G2, G3, G4, G5],
)
```

### Tensor descriptors

The planner emits two descriptors for each of 22 regular tuple positions, then
one separate descriptor for MTP ([tensor loops](../vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_utils.py#L324-L336)):

```text
for tuple_idx = 0 .. 21:
    append KVCacheTensor(size=4160  * N, shared_by=B4160[tuple_idx])
    append KVCacheTensor(size=32768 * N, shared_by=B32768[tuple_idx])
append KVCacheTensor(size=32768 * N, shared_by=[M])
```

The `shared_by` contents are:

| Tuple positions | 4160-byte descriptor | 32768-byte descriptor |
|---|---|---|
| `0..19` | matching `I4_i` and `J4_i` | matching `A4_i`, `A128_i`, `SWA-0`, `SWA-1`, `C4_i`, `C128_i` |
| `20` | matching `I4_i` and `J4_i` | matching `A4_i`, `SWA-0`, `SWA-1`, `C4_i` |
| `21` | `shared_by=[]` (still emitted as a descriptor) | final regular `SWA-0` layer |
| MTP append | not emitted | `[M]` |

Therefore:

```text
regular descriptors = 22 tuple positions x 2 page buckets = 44
MTP descriptors     = 1
len(kv_cache_tensors) = 45
```

The two page buckets do not mean two tensors total; they are repeated for each
aligned tuple position. `KVCacheTensor` is a raw-buffer allocation descriptor,
not a block-size-class descriptor.

The descriptor bytes per `N` blocks are `22*4160 + 23*32768 = 845184*N`.
The planner's capacity divisor is `23*(4160+32768) = 849344` bytes per block
because it reserves a full two-bucket tuple for alignment even though the MTP
descriptor uses only the 32768-byte bucket.

## P/D deployment interpretation

P(4DP4TP) and D(16DP1TP) have the same six-group/45-descriptor structure when
they use the same one-MTP model. Their `N` values can differ if their profiled
available memory differs. DP and TP change replication and capacity, not the
registered layer names or the number of descriptors. PP would project groups
onto each pipeline stage and can change the per-worker list.

If MTP is disabled, `MTP_count=0`, the regular planner tuple count is 22 and
the tensor count is `22*2 = 44`.

## Runtime check

After initialization, the exact runtime values can be printed with:

```python
print(kv_cache_config.num_blocks)
print(len(kv_cache_config.kv_cache_tensors))
for idx, tensor in enumerate(kv_cache_config.kv_cache_tensors):
    print(idx, tensor.size, tensor.shared_by)
```

# `AscendDeepseekSparseAttention` in DeepSeek-V4 Flash

## Scope

This note describes how `AscendDeepseekSparseAttention` is constructed,
registered, discovered, and executed for DeepSeek-V4 Flash in the checkout used
for this analysis:

- vLLM `v0.23.0` (`0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`);
- vLLM-Ascend `v0.23.0-3-g55ebfc47c`.

The deployment context is A3 with vLLM-Ascend 0.23.0 and KV-cache
`block_size=32`.

## Short answer

`AscendDeepseekSparseAttention` is the execution wrapper for one complete
DeepSeek-V4 attention layer on Ascend. It turns a logical layer containing SWA,
C4/C128 compression, an optional C4 indexer, persistent compressed attention,
output projection, and optional HCCL collectives into one graph-capturable NPU
custom operation.

It is not the object that owns the persistent compressed KV-cache allocation.
The inner `DSAAttention` object owns that cache specification. This produces two
important registrations for a layer prefix `P`:

```text
P       -> AscendDeepseekSparseAttention, the execution handle
P.attn  -> DSAAttention, the persistent compressed-cache owner
```

## Construction path

Model construction follows this path:

```text
model loader
  -> AscendDeepseekV4ForCausalLM.__init__()
     -> DeepseekV4Model.__init__()
        -> make_layers()
           -> DeepseekV2DecoderLayer.__init__()
              -> DeepseekV4Attention.__init__()
                 -> construct compressors, indexer, and SWA cache
                 -> collect them in DSAModules
                 -> construct AscendDeepseekSparseAttention
                    -> construct inner DSAAttention
```

The relevant model construction is in
[`deepseek_v4.py`](../vllm-ascend/vllm_ascend/models/deepseek_v4.py#L709-L924).

`DeepseekV4Attention.__init__()` first constructs the modules needed by the
layer:

- Q and KV projections and their norms;
- output projections;
- the attention sink;
- an SWA cache on every layer;
- a main compressor on C4 and C128 layers;
- an indexer and indexer compressor on C4 layers;
- the optional top-k reuse buffer.

It places those references in `DSAModules` and passes the bundle to
`AscendDeepseekSparseAttention`:

```python
dsa_modules = DSAModules(
    wq_a=self.wq_a,
    q_norm=self.q_norm,
    q_norm_without_weight=self.q_norm_without_weight,
    wq_b=self.wq_b,
    wkv=self.wkv,
    kv_norm=self.kv_norm,
    wo_a=self.wo_a,
    wo_b=self.wo_b,
    attn_sink=self.attn_sink,
    indexer=self.indexer,
    compressor=self.compressor,
    swa_cache_layer=swa_cache_layer,
    topk_indices_buffer=topk_indices_buffer,
    skip_topk=skip_topk,
)

self.dsa_attn = AscendDeepseekSparseAttention(
    ...,
    dsa_modules=dsa_modules,
    prefix=prefix,
)
```

The wrapper retains these modules and creates an inner `DSAAttention` at
`f"{prefix}.attn"`. The implementation is in
[`ops/dsa.py`](../vllm-ascend/vllm_ascend/ops/dsa.py#L61-L155).

## Registration into `static_forward_context`

There is no centralized DeepSeek-V4 registration procedure. Registration is a
side effect of the constructors of the execution wrapper and each cache-owning
module.

The common pattern is:

```python
compilation_config = get_current_vllm_config().compilation_config
if prefix in compilation_config.static_forward_context:
    raise ValueError(f"Duplicate layer name: {prefix}")
compilation_config.static_forward_context[prefix] = self
```

For a layer prefix such as `P = model.layers.0.self_attn`, the relevant
registrations are:

| Registry key | Object | Role |
| --- | --- | --- |
| `P` | `AscendDeepseekSparseAttention` | Recover the complete execution wrapper from `dsa_forward` |
| `P.attn` | `DSAAttention` | Persistent C4/C128 compressed cache, backend, and implementation |
| `P.swa_cache` | `AscendDeepseekV4SWACache` | Rolling 128-token SWA cache |
| `P.compressor.state_cache` | `AscendCompressorStateCache` | Main FP32 compressor state |
| `P.indexer.k_cache` | `AscendDeepseekV4IndexerCache` | C4 index key and scale cache |
| `P.indexer.compressor.state_cache` | `AscendCompressorStateCache` | C4 indexer FP32 compressor state |

The last two entries exist only on C4 layers. The main compressor state exists
on both C4 and C128 layers. The SWA entry exists on every attention layer.

The direct Ascend registrations are in:

- [`AscendDeepseekSparseAttention.__init__()`](../vllm-ascend/vllm_ascend/ops/dsa.py#L152-L155);
- [`DSAAttention.__init__()`](../vllm-ascend/vllm_ascend/models/layer/attention/layer.py#L142-L145).

The Ascend cache wrappers call upstream base constructors which perform the
other registrations:

- [`CompressorStateCache.__init__()`](../vllm/vllm/models/deepseek_v4/compressor.py#L121-L142);
- [`DeepseekV4IndexerCache.__init__()`](../vllm/vllm/models/deepseek_v4/attention.py#L620-L639);
- [`DeepseekV4SWACache.__init__()`](../vllm/vllm/v1/attention/backends/mla/sparse_swa.py#L49-L68).

All registrations perform a duplicate-prefix check before inserting the
object.

## Relationship to `get_layers_from_vllm_config()`

vLLM-Ascend imports `get_layers_from_vllm_config()` from upstream vLLM. The
function does not register or recursively scan model modules. It only reads
`static_forward_context` and filters its entries by type:

```python
forward_context = vllm_config.compilation_config.static_forward_context
if layer_names is None:
    layer_names = forward_context.keys()

return {
    layer_name: layer
    for layer_name in layer_names
    if isinstance(layer := forward_context.get(layer_name), layer_type)
}
```

See
[`get_layers_from_vllm_config()`](../vllm/vllm/config/vllm.py#L2242-L2263).

`AscendDeepseekSparseAttention` inherits `MultiHeadLatentAttentionWrapper`, not
`AttentionLayerBase`. Consequently, the following cache-discovery call does not
return the outer wrapper at `P`:

```python
get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
```

It returns the cache-owning entries such as `P.attn`, `P.swa_cache`, and the
compressor/indexer cache objects. This prevents vLLM from allocating a duplicate
cache for the outer execution wrapper.

## Forward execution path

The model calls the wrapper from `DeepseekV4Attention.forward()`:

```python
def forward(self, positions, hidden_states, llama_4_scaling):
    return self.dsa_attn(positions, hidden_states, llama_4_scaling)
```

In the current Ascend wrapper, `positions` and the third positional argument
are not consumed directly. Runtime positions, block tables, slot mappings, and
other attention metadata are obtained through the current `ForwardContext`.

The wrapper's `forward()` then:

1. checks whether FlashComm requires Q/KV gathering;
2. allocates an output tensor with the same shape and dtype as `hidden_states`;
3. invokes `torch.ops.vllm.dsa_forward()` with `hidden_states`, the gather flag,
   the output tensor, and the layer prefix;
4. returns the output after restoring the expected two-dimensional view.

The runtime path is:

```text
DeepseekV4Attention.forward()
  -> AscendDeepseekSparseAttention.forward()
     -> torch.ops.vllm.dsa_forward(..., layer_prefix)
        -> recover wrapper from ForwardContext.no_compile_layers
        -> gather and sort all metadata under the layer prefix
        -> assemble the layer's cache tuple
        -> AscendDSAImpl.forward()
           -> split prefill and decode work
           -> perform cache writes, compression, and index selection
           -> run SWA plus compressed attention
           -> run output projection and collectives
           -> notify the KV connector
```

## Why the static registration is needed at execution time

Every `ForwardContext` points `no_compile_layers` at
`vllm_config.compilation_config.static_forward_context`:

```python
ForwardContext(
    no_compile_layers=vllm_config.compilation_config.static_forward_context,
    ...,
)
```

See
[`create_forward_context()`](../vllm/vllm/forward_context.py#L210-L229).

The custom op receives a string prefix rather than a Python module. Its
implementation uses that prefix to recover the wrapper:

```python
forward_context = get_forward_context()
self = forward_context.no_compile_layers[layer_name]
```

The recovered wrapper provides the weights, submodules, inner `DSAAttention`,
and all cache references needed for the real operation. This is why the outer
`P` registration is required even though it does not produce a KV-cache spec.

## Metadata aggregation

An ordinary attention layer usually consumes one metadata object. One logical
DeepSeek-V4 C4 layer consumes metadata belonging to five cache-owning entries:

```text
P.attn
P.compressor.state_cache
P.indexer.compressor.state_cache
P.indexer.k_cache
P.swa_cache
```

`dsa_forward()` selects every metadata entry whose name begins with `P` and
sorts them by key:

```python
attn_metadata = filter_metadata(
    forward_context.attn_metadata,
    self.prefix,
)
```

The ratio-specific implementation expects the resulting order:

```text
C4:   attn, main state, indexer state, index cache, SWA
C128: attn, main state, SWA
SWA:  SWA only
```

This collection happens in
[`dsa_forward()`](../vllm-ascend/vllm_ascend/ops/dsa.py#L178-L207), while the
ratio-specific unpacking is visible in
[`AscendDSAImpl._forward_prefill()`](../vllm-ascend/vllm_ascend/attention/dsa_v1.py#L1837-L1871)
and the corresponding decode path.

## KV-cache aggregation

The cache tensors are independently allocated and assigned to their owning
objects by vLLM's KV-cache initialization. The outer wrapper later gathers
those references into one tuple for the fused DSA implementation.

On A3, `_build_kv_cache()` constructs:

```text
0: persistent compressed MLA cache, or None for SWA-only
1: SWA cache
2: main compressor state, or None
3: indexer compressor state, or None
4: C4 index key cache, or None
5: C4 index scale cache, or None
```

A5 has an additional full index cache at position 6.

The tuple is assembled in
[`_build_kv_cache()`](../vllm-ascend/vllm_ascend/ops/dsa.py#L230-L287). The
device-specific helper exposes only the appropriate fields for C4, C128, or
SWA execution in
[`unpack_dsa_forward_kv_cache()`](../vllm-ascend/vllm_ascend/device/device_op.py#L953-L970).

This aggregation does not change ownership. In particular:

- `self.dsa_attn.kv_cache` is the persistent compressed cache;
- `self.swa_cache_layer.kv_cache` is the SWA cache;
- `self.compressor.state_cache.kv_cache` is the main compressor state;
- the C4 indexer owns its state, key, and scale caches.

## The custom-op and ACL-graph boundary

The wrapper deliberately places the complete DSA forward path inside one NPU
custom op:

```python
direct_register_custom_op(
    op_name="dsa_forward",
    op_func=dsa_forward,
    mutates_args=["output"],
    fake_impl=dsa_forward_fake,
    dispatch_key="PrivateUse1",
)
```

See
[`dsa_forward` registration](../vllm-ascend/vllm_ascend/ops/dsa.py#L209-L216).

The wrapper preallocates `output`, and the custom op mutates it. The fake
implementation gives tracing a stable operator contract, while the NPU
implementation may use Python-selected runtime metadata, several cache tensors,
multiple kernels, and HCCL collectives.

The boundary includes more than the attention kernel:

- Q and KV projections and normalization;
- SWA writes;
- C4/C128 compressor-state updates and persistent compressed writes;
- C4 index compression, key/scale writes, and top-k selection;
- prefill and decode attention paths;
- output projection;
- optional OTP and FlashComm collectives.

The code comment in `AscendDeepseekSparseAttention.forward()` explicitly states
that keeping attention, output projection, and OTP HCCL collectives inside this
custom op is required for ACL graph capture.

## Profiling and graph capture

When attention metadata is `None`, `dsa_forward()` treats the invocation as a
profiling run. It calls the implementation with no KV-cache or metadata. The
implementation either zeroes the output or runs the output-projection path on a
zero input when OTP is enabled, ensuring the relevant HCCL collectives and
stable buffers are present before graph capture.

During a real invocation, the implementation:

1. optionally gathers and unpads hidden states for FlashComm;
2. splits decode tokens from prefill tokens;
3. waits for the KV connector before reading the layer cache;
4. executes the ratio-specific prefill and/or decode path;
5. applies the final partial rotary operation and output projection;
6. notifies the connector after the cache writes.

The main implementation is
[`AscendDSAImpl.forward()`](../vllm-ascend/vllm_ascend/attention/dsa_v1.py#L1665-L1742).

## Why `AscendDeepseekSparseAttention` is special

### It represents one logical layer with several cache managers

C4 persistent cache, C128 persistent cache, SWA, compressor states, and C4
index caches have different block sizes, lifetimes, and runtime metadata. The
wrapper reunites them for computation after vLLM has managed them independently.

### It separates execution identity from cache identity

`P` identifies the complete executable layer, while `P.attn` and the other
sub-prefixes identify independently allocated cache objects. This separation is
why the outer wrapper can be recovered by the custom op without appearing in
KV-cache discovery.

### It wraps the outer MLA layer, not only the attention kernel

The class inherits upstream `MultiHeadLatentAttentionWrapper`, which is the
out-of-tree pluggable outer MLA layer. Its Ascend implementation keeps the
projections, cache mutations, sparse selection, attention, output projection,
and collectives under one execution boundary.

### It is a synchronization boundary for P/D transfer

`AscendDSAImpl.forward()` waits for a layer's externally supplied KV data before
using it and signals the connector after writes. The logical attention-layer
wrapper is therefore also the point where Mooncake/other KV connector activity
meets attention computation.

## Common misconceptions

1. **The outer wrapper does not own another KV cache.** Cache allocation belongs
   to `DSAAttention`, SWA, state, and index-cache objects.
2. **`get_layers_from_vllm_config()` does not create or register these objects.**
   Constructors register them; the helper only filters the registry.
3. **The `P` and `P.attn` entries are not duplicates.** They are execution and
   cache/backend identities respectively.
4. **`dsa_forward` is not just the sparse-attention kernel.** It covers the
   surrounding projections, cache updates, and collective operations required
   by the Ascend execution path.
5. **The individual cache groups remain independently managed.** Building one
   tuple for forward execution does not merge their block tables, block sizes,
   or lifetimes.

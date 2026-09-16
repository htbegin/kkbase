# DeepSeek-V4-Flash KV-cache management in vLLM and vLLM-Ascend

## Scope

This is a source-code trace for the following deployment:

- two Ascend A3 nodes;
- Prefill (P): `4DP x 4TP`;
- Decode (D): `16DP x 1TP`;
- vLLM and vLLM-Ascend `0.23.0`;
- `MooncakeHybridConnector` for the live P-to-D cache transfer;
- `--max-num-batched-tokens 8192` on P and `120` on D, as in the
  vLLM-Ascend A3 PD example;
- one MTP speculative token;
- prefix caching disabled in that example;
- **`--block-size 32`**, overriding the example's value of 128.

The source snapshots inspected are:

| Repository | Revision inspected | Relationship to the deployment |
| --- | --- | --- |
| vLLM | `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665` | exact tag `v0.23.0` |
| vLLM-Ascend | tag `v0.23.0` at `5cb98caa...`; checkout `17cfca23edf96a4fdba0927e197dd02971fb656a` | checkout is one commit ahead; the only runtime change is Mooncake IOV-size logging, not allocation or transfer semantics |
| Mooncake | deployed tag `v0.3.11.post1` at `e9c61075720039bcfc5fffd19f847608402be3d0`; checkout `31b5983ee9e648f3b79207205ccbae9a484f8cd0` | the registered-memory batched-read mechanism used here is present in the deployed tag |

This is a static analysis. It does not include an A3 runtime capture.

## Short answer

DeepSeek-V4-Flash does not have one conventional K tensor and one V tensor per
layer. vLLM-Ascend manages several cache objects together:

1. a persistent C4 or C128 compressed attention history;
2. a 128-token sliding-window attention (SWA) cache on every attention layer;
3. an FP32 rolling compressor-state cache on every C4/C128 compressor;
4. on C4 layers, an INT8 index-key cache plus an FP16 scale;
5. on C4 layers, a second FP32 rolling state for the indexer compressor.

The attention-compressor state is therefore **part of the vLLM KV-cache
management system**: it has a `KVCacheSpec`, a cache group, a request block
table, slot mappings, HBM backing, reclamation, and P-to-D transfer. It is not,
however, the same thing as the persistent compressed attention history. It is
a short, rolling FP32 state represented as a sliding-window cache.

There are three different meanings of "size proportional to input length":

- **Allocated HBM pool:** no. Each worker preallocates a fixed pool at startup
  from its available cache memory. A request later receives block IDs inside
  that pool; it does not allocate new HBM tensors as its prompt grows.
- **Persistent compressed history:** yes, stepwise. C4 grows by one physical
  page per 128 raw prompt tokens and C128 by one page per 4096 raw prompt
  tokens when `block_size=32`.
- **SWA and compressor state:** no in steady state. They retain bounded tails.
  During a large P prefill chunk, though, enough temporary pages must exist for
  all tokens written by that chunk; old pages are reclaimed before the next
  chunk.

## Cache objects created by the model

The official DeepSeek-V4-Flash configuration has 43 main attention layers and
one MTP layer. Its `compress_ratios` describe:

- 21 C4 layers;
- 20 C128 layers;
- 2 main SWA-only layers;
- 1 MTP SWA-only layer when the configured one-token MTP model is active.

The model configuration is visible in the
[official DeepSeek-V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json).
vLLM maps a ratio of zero to an SWA-only layer and also treats an unspecified
MTP ratio as SWA-only
([upstream model setup](./vllm/vllm/models/deepseek_v4/attention.py#L170-L181)).
On Ascend, the plugin replaces the upstream implementation with
`AscendDeepseekV4ForCausalLM`
([model registration](./vllm-ascend/vllm_ascend/models/__init__.py#L1-L12))
and creates the cache-bearing modules in
[the Ascend attention model](./vllm-ascend/vllm_ascend/models/deepseek_v4.py#L709-L874).

For A3 and `block_size=32`, the logical objects are:

| Cache object | Layers | Shape of one page | Page stride | Raw-token role |
| --- | ---: | --- | ---: | --- |
| C4 compressed MLA | 21 | `32 x 1 x 512`, BF16 | 32,768 B | persistent; one page covers `32 x 4 = 128` raw tokens |
| C4 index key + scale | 21 | `32 x 1 x 128`, INT8, plus `32 x 1 x 1`, FP16 | 4,160 B | persistent; shares the C4 block IDs and covers 128 raw tokens |
| C128 compressed MLA | 20 | `32 x 1 x 512`, BF16 | 32,768 B | persistent; one page covers `32 x 128 = 4096` raw tokens |
| SWA | 44 with MTP, otherwise 43 | `32 x 1 x 512`, BF16 | 32,768 B | rolling 128-raw-token window |
| C4 main compressor state | 21 | `2 x 1 x 2048`, FP32 | 32,768 B padded; 16,384 B payload | rolling 8-token window |
| C4 indexer compressor state | 21 | `2 x 1 x 512`, FP32 | 4,160 B padded; 4,096 B payload | rolling 8-token window |
| C128 main compressor state | 20 | `8 x 1 x 1024`, FP32 | 32,768 B | rolling 128-token window |

The A3 mapping from user block size to per-cache block sizes and padded page
strides is explicit in
[`DSV4_BLOCK_SIZES`](./vllm-ascend/vllm_ascend/models/layer/attention/layer.py#L32-L48):

```text
user block size 32
    -> compressed MLA block size 32
    -> SWA block size 32
    -> C4 compressor-state block size 2
    -> C128 compressor-state block size 8
    -> small padded page 4,160 B
    -> large padded page 32,768 B
```

The state widths come from `kv_state + score_state`. C4 has an overlap
coefficient of two, so its main state width is 2048 and indexer state width is
512. C128 has no overlap and has state width 1024
([Ascend compressor construction](./vllm-ascend/vllm_ascend/models/deepseek_v4.py#L596-L667)).
The state windows are `2 x 4 = 8` raw tokens for C4 and `1 x 128 = 128`
raw tokens for C128, matching the upstream compressor-state definition
([state registration](./vllm/vllm/models/deepseek_v4/compressor.py#L121-L174)).

## Step-by-step lifecycle

### 1. Model construction registers every cache-bearing module

Each cache-bearing module implements `AttentionLayerBase` and inserts itself
into `static_forward_context`. This includes the normal DSA attention layer,
the SWA cache, the C4 index cache, and both types of compressor state.

The important consequence is that compressor state is not hidden model-local
scratch memory. The model runner can discover it in exactly the same scan used
for attention KV caches.

### 2. The worker asks every module for a `KVCacheSpec`

During startup, the Ascend model runner scans all `AttentionLayerBase` modules
and calls `get_kv_cache_spec()`
([spec collection](./vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L4907-L4940)).

The modules return different specs:

- C4/C128 persistent compressed cache and C4 index cache return
  `AscendMLAAttentionSpec`;
- SWA and compressor state return `AscendSlidingWindowMLASpec`;
- an SWA-only attention layer returns no persistent main-cache spec because
  its separately registered SWA module owns all of its cache.

The main compressed-cache decision is in
[`DSAAttention.get_kv_cache_spec()`](./vllm-ascend/vllm_ascend/models/layer/attention/layer.py#L176-L195).
The state, index, and SWA specs are produced in
[the Ascend cache wrappers](./vllm-ascend/vllm_ascend/models/deepseek_v4.py#L108-L209).

`AscendMLAAttentionSpec.page_size_bytes` includes the C4 indexer's per-token
scale in its page size, so the 4096-byte INT8 key payload and 64-byte FP16
scale occupy one 4160-byte block stride
([page-size calculation](./vllm-ascend/vllm_ascend/core/kv_cache_interface.py#L48-L121)).

### 3. vLLM-Ascend groups heterogeneous specs

The plugin patches upstream vLLM's DeepSeek-V4 grouping code. It first groups
persistent MLA layers by compression ratio, with C4 before C128. It groups
sliding caches by their physical block size
([grouping patch](./vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_utils.py#L146-L181)).

For this official model plus one MTP layer, the cache classes become six
runtime groups:

1. one C4 persistent group containing both the 21 main compressed caches and
   the 21 index caches;
2. one C128 persistent group;
3. two SWA subgroups, produced by the layer-tuple balancing algorithm;
4. one C4 state group containing both main and indexer state caches;
5. one C128 state group.

The distinction between "cache class" and "runtime group" matters: a single
group has one request block-ID list, but all cache tensors named by that group
use those IDs. Thus a C4 block ID indexes both that layer's compressed MLA page
and its index-key-plus-scale page.

The grouping code pads small state pages to either 4160 or 32768 bytes and
splits sliding groups so their layer tuples can share physical tensor storage
with the canonical C4 page-size buckets
([group construction](./vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_utils.py#L184-L274)).

### 4. Each worker preallocates a fixed HBM pool

vLLM profiles available cache memory, unifies the worker specs, creates the
groups, and chooses one common `num_blocks` for all ranks. vLLM-Ascend's
DeepSeek-V4 planner computes that count from the available bytes and the
layer-tuple page layout, then emits `KVCacheTensor` descriptions
([Ascend pool planner](./vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_utils.py#L276-L336)).

The Ascend worker allocates each `KVCacheTensor` once as an INT8 raw byte
buffer. With KV transfer enabled, the raw buffer is 2 MiB aligned. Layers in
different groups can appear in `shared_by` and receive the same underlying raw
tensor; safety comes from assigning them different IDs from a common block
pool
([raw allocation](./vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L4080-L4161)).

The worker then exposes typed, strided views over those bytes. This is where a
single 4160-byte C4-index page becomes an INT8 key view and an FP16 scale view,
and where the smaller state payloads receive their padded strides
([reshape path](./vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L4318-L4433)).
Finally, the views are bound back to the cache-bearing modules
([cache binding](./vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L3915-L3947)).

No request has been admitted yet, but the HBM pool already exists at its full
configured size.

### 5. The scheduler assigns block IDs, not tensors

At runtime, vLLM creates one manager per cache group. All managers share one
`BlockPool`, while each manager maintains its own request-to-block-list mapping
([Ascend hybrid coordinator](./vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L60-L140)).

- `CompressAttentionManager` divides the raw-token count by 4 or 128 before
  computing the number of 32-entry compressed pages
  ([compressed allocation](./vllm-ascend/vllm_ascend/core/single_type_kv_cache_manager.py#L30-L156)).
- Upstream `SlidingWindowManager` handles SWA and compressor state. It replaces
  old logical entries with the null block and returns their real IDs to the
  common pool before allocating the next chunk
  ([sliding reclamation](./vllm/vllm/v1/core/single_type_kv_cache_manager.py#L448-L501)).

The request's block IDs need not be numerically contiguous. IDs are taken from
the current free queue and can reflect prior frees, evictions, and reuse.

The default `scheduler_reserve_full_isl=true` first performs a full-sequence
admission check. Persistent C4/C128 groups are checked against the whole input
length. Recycling groups use a bounded peak based on the sliding window plus
`max_num_batched_tokens`. Passing that gate does **not** allocate the whole P
prompt: the actual allocation is still for the current chunk plus MTP
lookahead
([slot allocation](./vllm/vllm/v1/core/kv_cache_manager.py#L238-L436)).

### 6. Block tables and slot mappings connect scheduler IDs to kernels

The scheduler output contains one block-ID list per runtime group. The model
runner builds group-specific block tables and per-token slot mappings. The DSA
metadata builder formats the mappings for the Ascend paged layout
([metadata builder](./vllm-ascend/vllm_ascend/attention/dsa_v1.py#L360-L470),
[prefill metadata](./vllm-ascend/vllm_ascend/attention/dsa_v1.py#L613-L647)).

For a token, the slot mapping identifies a physical block ID and an offset
inside that group's block. The same raw token therefore has different slots in
different groups: for example, a C4 main/index page advances every four raw
tokens after compression, while its state page has two raw-token slots.

### 7. Prefill writes SWA, rolling state, and persistent compressed pages

The Ascend DSA wrapper assembles the cache objects for a layer into a fixed
tuple. On A3 it is conceptually:

```text
(
    compressed_mla,
    swa,
    main_compressor_state,
    indexer_compressor_state,
    index_key,
    index_scale,
)
```

Entries that do not apply to a C128 or SWA-only layer are `None`
([cache tuple construction](./vllm-ascend/vllm_ascend/ops/dsa.py#L223-L287)).

The prefill kernel path then proceeds in this order:

1. project and normalize the ordinary 512-wide MLA value;
2. scatter it into the SWA cache;
3. for C4, update the indexer state and write the quantized index key and
   scale used by the Lightning Indexer;
4. update the main FP32 compressor state;
5. whenever a C4/C128 compression boundary produces output, scatter the
   512-wide compressed value into the persistent compressed cache;
6. attend over the SWA tail plus the persistent compressed history; C4 uses
   indexer top-k positions to select sparse compressed pages.

The relevant writes and attention calls are in
[the Ascend prefill path](./vllm-ascend/vllm_ascend/attention/dsa_v1.py#L1837-L2140).

With P `max_num_batched_tokens=8192` and one MTP lookahead token, the first
chunk needs slots through raw position 8193. Starting from an empty request,
the approximate real-ID counts **per runtime group** are:

| Group | First-chunk IDs with block 32 |
| --- | ---: |
| C4 persistent | `ceil(floor(8193 / 4) / 32) = 64` |
| C128 persistent | `ceil(floor(8193 / 128) / 32) = 2` |
| each SWA subgroup | `ceil(8193 / 32) = 257` |
| C4 state group | `ceil(8193 / 2) = 4097` |
| C128 state group | `ceil(8193 / 8) = 1025` |

The large temporary state counts are intentional: all tokens in the active
prefill chunk need writable state slots while the chunk kernel runs. Before a
later chunk is allocated, `remove_skipped_blocks()` frees state/SWA pages that
fall before the live window. Persistent C4/C128 pages are never window-freed.

### 8. Decode repeats the same writes one step at a time

Decode uses the same group tables and cache tuple. Each accepted token:

1. writes one SWA entry;
2. advances C4/C128 rolling state;
3. writes a persistent compressed entry only when its compression boundary is
   reached;
4. runs sparse attention over SWA plus compressed history.

The decode implementation mirrors the prefill sequence
([decode path](./vllm-ascend/vllm_ascend/attention/dsa_v1.py#L2143-L2440)).
Because decode normally advances by one accepted token, its rolling state and
SWA occupancy remain near their steady bounded tails rather than the large P
chunk peak.

### 9. Request completion releases all group IDs

At normal completion, the coordinator asks every per-group manager to free the
request. Persistent groups return their IDs; sliding groups return only real
IDs and ignore null placeholders. If automatic prefix caching is enabled,
cached full blocks can remain evictable in the pool; in this deployment
`--no-enable-prefix-caching` makes them ordinary frees
([manager free path](./vllm/vllm/v1/core/single_type_kv_cache_manager.py#L363-L378),
[coordinator free](./vllm/vllm/v1/core/kv_cache_coordinator.py#L264-L272)).

The HBM tensors themselves remain allocated for the lifetime of the worker.

## P-to-D transfer through Mooncake

### 1. The P side retains transferable blocks

For compressed DeepSeek-V4, `MooncakeHybridConnector` uses the same trailing
state convention as other recurrent-state models: P exposes state through
`N-1` prompt tokens and D recomputes the trailing token. The P-side request is
truncated once, and the transfer length is based on the truncated prompt
([truncation logic](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1312-L1344)).

At P completion, the connector derives a block list for every cache group:

- non-sliding C4/C128 groups use `prompt_len // compress_ratio`, then divide
  by that group's block size;
- SWA and state groups use raw prompt length;
- sliding groups are clipped to `ceil(window / group_block_size) + 1` remote
  blocks;
- P delays freeing the selected IDs until transfer completion.

See [transfer block selection](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1288-L1357)
and [P completion metadata](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1450-L1493).

### 2. D allocates destination IDs without running the model

On D, the connector advertises the externally computed `N-1` tokens. The
scheduler sets `num_new_tokens=0`, disables MTP lookahead for the async load,
and calls the normal KV manager with those tokens marked as external
([async-load scheduling](./vllm/vllm/v1/core/sched/scheduler.py#L606-L772)).

Consequently:

- D allocates all persistent C4/C128 destination pages in one admission;
- `SlidingWindowManager.allocate_new_computed_blocks()` inserts null entries
  for the old prefix and allocates only the live SWA/state tail;
- no attention forward pass runs while Mooncake fills those pages.

This is why D does not allocate the huge P `8192`-token state-chunk peak when
loading a completed prompt.

### 3. Cache buffers are registered once with Mooncake

The Ascend worker enumerates the real cache views, records each base address,
page stride, page length, and group membership, then registers the backing
regions once
([cache registration](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1670-L1735)).
The thin `GlobalTE` wrapper invokes Mooncake `register_memory()` for every
region
([registration wrapper](./vllm-ascend/vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py#L20-L43)).

Mooncake's Python binding forwards this to `registerLocalMemory()`, and a
batched read becomes a vector of `TransferRequest::READ` entries
([Mooncake registered memory](./Mooncake/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L828-L864),
[Mooncake batched read](./Mooncake/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L419-L428),
[batch request construction](./Mooncake/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L544-L604)).

Mooncake does not interpret C4, C128, SWA, or compressor state. vLLM-Ascend
supplies byte addresses and lengths; Mooncake moves those bytes.

### 4. D pulls one replicated P cache copy

For DeepSeek MLA, `tp_num_need_pulls` is forced to one
([TP pull calculation](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1597-L1609)).
This is valid for the P `TP4` layout because the DSA context-parallel path
all-gathers the hidden states used for cache updates before scattering cache
entries, so each P TP rank holds a full cache copy
([P cache all-gather and write](./vllm-ascend/vllm_ascend/attention/context_parallel/dsa_cp.py#L1286-L1391)).

For a request handled by one P DP replica:

- its four P TP ranks contain redundant full cache data;
- request-hash-based mapping selects one of those P ranks;
- the target D rank is TP1 and receives one full copy;
- the other three P TP replicas are not concatenated into the D cache.

The `4DP` and `16DP` dimensions are independent request replicas. They do not
shard one request's KV history across all 4 P or all 16 D replicas.

### 5. D coalesces page runs and performs the read

For each runtime group and registered cache buffer, D pairs remote P IDs with
its local IDs. If P supplied the conservative extra sliding block but D owns a
shorter live tail, D keeps only the final matching remote IDs. Consecutive
remote/local ID pairs are coalesced into larger IOVs; fragmented block IDs
remain separate IOVs. D then calls `batch_transfer_sync_read()`
([all-group read](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L655-L745)).

The checkout's one post-`v0.23.0` commit logs IOV count, total bytes, and
min/average/max IOV length. That is useful validation instrumentation but does
not change the transfer.

After the read completes, D marks the external tokens computed, recomputes the
trailing token, and starts decode. P releases the blocks it held for the
handoff.

## Exact effect of `block_size=32` instead of 128

| Property | Block 128 | Block 32 | Effect |
| --- | ---: | ---: | --- |
| Main compressed/SWA page | 131,072 B | 32,768 B | one quarter |
| C4 index-key-plus-scale page | 16,640 B | 4,160 B | one quarter |
| C4 compressed raw-token coverage | 512 | 128 | one quarter |
| C128 compressed raw-token coverage | 16,384 | 4,096 | one quarter |
| SWA raw-token coverage per page | 128 | 32 | one quarter |
| C4 state raw-token slots per page | 8 | 2 | one quarter |
| C128 state raw-token slots per page | 32 | 8 | one quarter |
| Hybrid full-prefix alignment | 16,384 raw tokens | 4,096 raw tokens | finer hit boundary |

For long, fully occupied persistent caches, bytes per raw token are essentially
unchanged: pages are one quarter as large but there are about four times as
many. The practical differences are:

- lower partial-page waste;
- smaller conservative SWA/state tails in bytes;
- approximately four times as many block IDs and block-table entries for the
  same context;
- potentially more Mooncake IOV fragments when reused IDs are non-contiguous;
- 4K rather than 16K common-prefix boundaries if prefix caching is enabled.

The current deployment disables prefix caching, so the 4K hit-granularity
benefit is not active. The allocation and P-to-D transfer granularity still use
32.

## Length formulas for block 32

Let `M` be the number of raw tokens whose cache state is present. For a normal
local request this is the current computed length. For the Mooncake P-to-D
handoff, `M = N - 1` because of the trailing-token convention.

Persistent group pages per request are:

```text
C4 blocks   = ceil(floor(M / 4)   / 32)
C128 blocks = ceil(floor(M / 128) / 32)
```

Across the 21 C4 and 20 C128 layers, the asymptotic persistent-cache growth on
one rank is:

```text
21 * (32768 + 4160) / (32 * 4)
+ 20 * 32768         / (32 * 128)
= 6218.5 bytes per raw token
= 6.073 KiB per raw token per rank
```

For a sliding cache with raw-token window `W` and group block size `B`, the D
external-load path allocates this many real tail blocks after representing the
older prefix with null blocks:

```text
real_tail_blocks(M, W, B)
    = ceil(M / B) - floor(max(0, M - W + 1) / B)
```

Thus the steady live tails are bounded:

- SWA: 4 or 5 blocks per SWA group (`W=128`, `B=32`);
- C4 state: 4 blocks (`W=8`, `B=2`);
- C128 state: 16 or 17 blocks (`W=128`, `B=8`).

These are per runtime group, not per layer. Every layer tensor named by a group
uses that group's IDs.

## Worked 40,960-token P-to-D example

For an original prompt `N=40,960`, the handoff state length is `M=40,959`.
With one MTP SWA layer active:

| Data transferred to one D TP1 rank | Block count | Bytes |
| --- | ---: | ---: |
| C4 persistent, all 21 main + index caches | 320 | 248,156,160 |
| C128 persistent, all 20 caches | 10 | 6,553,600 |
| C4 main + indexer state, all 21 C4 layers | 4 | 3,101,952 |
| C128 state, all 20 C128 layers | 16 | 10,485,760 |
| SWA, 43 main + 1 MTP layer | 4 in each SWA subgroup | 5,767,168 |
| **Total** | — | **274,064,640 B = 261.37 MiB** |

The persistent block counts are:

```text
C4:   floor(40959 / 4)   = 10239 compressed entries -> ceil(10239 / 32) = 320
C128: floor(40959 / 128) =   319 compressed entries -> ceil(319 / 32)   = 10
```

For this particular `M`, the live sliding counts land on the smaller boundary
case: 4 C4-state, 16 C128-state, and 4 SWA blocks. P may advertise a
conservative tail of 5, 17, and 5 remote blocks respectively; the receive path
trims that to D's actual local destination count before constructing IOVs.

This byte total is the live Hybrid transfer for one request/rank pair. It is
not additional HBM allocation: both P and D pools were preallocated. It also
does not multiply by P TP4, because D reads one of the four replicated P
caches. Across the P TP group, however, the same request cache is physically
present four times.

## Operational conclusions

1. Treat compressor state as cache-managed and transfer-required. Omitting its
   state groups would leave D with persistent compressed history but the wrong
   recurrence boundary.
2. Do not estimate request HBM by multiplying one group's block count by one
   page size. All groups consume IDs from one common pool, and several layer
   specs alias planned raw tensors. Startup HBM is fixed; per-request block
   counts describe occupancy and address selection.
3. Distinguish P chunk peak from D handoff tail. With 8192-token P chunks, the
   temporary state-ID demand is large even though the completed prompt transfers
   only bounded state tails.
4. Persistent C4 plus C128 history is the component that makes long-request
   occupancy and transfer bytes grow with prompt length.
5. With block 32, monitor block-table size and the post-tag IOV statistics.
   A high IOV count means block-ID fragmentation is preventing Mooncake from
   coalescing transfers, even if total bytes match the formulas above.
6. If prefix caching is later enabled, expect common hits only at boundaries
   compatible with every group. Block 32 reduces the DeepSeek-V4 alignment to
   4096 raw tokens; it does not make arbitrary partial blocks reusable.

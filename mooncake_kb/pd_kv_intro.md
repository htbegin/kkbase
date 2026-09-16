# Introduction to Mooncake KV-cache management in a P/D deployment

This document explains how vLLM, vLLM-Ascend, and Mooncake cooperate to
generate, reuse, and transfer the attention cache for DeepSeek-V4-Flash. It is
written for architects and programmers who know how a distributed service
works but are new to Mooncake.

In this deployment, Mooncake serves two purposes. `MooncakeHybridConnector`
uses its Transfer Engine to move the current request's live cache from the
prefill worker to the decode worker. `AscendStoreConnector` uses Mooncake
Store to keep reusable cache objects beyond a single request. vLLM owns model
execution and the active cache in NPU memory; the connectors bridge that
cache to these two Mooncake paths.

The explanation below comes from the local source trees. Examples illustrate
the code's behavior; they are not measurements from the two A3 nodes.

## 1. Deployment

### 1.1 Versions and source baseline

The target software versions are vLLM **0.23.0**, vLLM-Ascend **0.23.0**, and
Mooncake **0.3.11.post1**. The following checkouts were inspected on 2026-09-05:

| Component | Local source | Inspected revision | Relationship to target version |
| --- | --- | --- | --- |
| vLLM | [vllm](../vllm) | `0fc695fc6d1d` | Tag `v0.23.0` |
| vLLM-Ascend | [vllm-ascend](../vllm-ascend) | `55ebfc47cc62` | Tag `v0.23.0` (`5cb98caaadef`) plus three Hybrid instrumentation/test commits |
| Mooncake | [wt_mooncake_ascend_timing](../wt_mooncake_ascend_timing) | `2b75baa78847` | Tag `v0.3.11.post1` (`e9c610757200`) plus three Transfer Engine timing commits |

The source links refer to these local checkouts. The relevant changes beyond
the release tags add transfer timing, metrics, and tests. The separate
`../Mooncake` checkout is newer and is not the behavioral baseline for this
document. In particular, its newer allocation policies must not be assumed
to exist in 0.3.11.post1.

### 1.2 Node and connector layout

DeepSeek-V4-Flash runs on two Ascend A3 nodes with prefill/decode (P/D)
disaggregation:

| Node | Work | Data parallelism (DP) | Tensor parallelism (TP) | Model worker ranks, assuming PP/CP = 1 |
| --- | --- | --- | --- | --- |
| P | Process prompts and prepare cache for handoff | 4 | 4 | 16, arranged as four groups of four |
| D | Continue generation one token at a time | 16 | 1 | 16, arranged as sixteen groups of one |

DP groups serve different requests. TP ranks cooperate on one group's model
execution. Thus P has four request-serving groups, not sixteen independent
prefill instances. These counts exclude schedulers, API servers, and other
service processes. Pipeline parallelism (PP) and context parallelism (CP)
were not specified in the outline; the examples assume both are one.

Each side uses this connector order:

```text
MultiConnector
  1. MooncakeHybridConnector
  2. AscendStoreConnector, backend = mooncake
```

The Ascend connector registry maps `MultiConnector` to
`AscendMultiConnector`, and `MooncakeHybridConnector` to the class named
`MooncakeConnector` in `mooncake_hybrid_connector.py`. These names are useful
when moving from launch configuration to source code. See [connector
registration](../vllm-ascend/vllm_ascend/distributed/kv_transfer/__init__.py).

The outline does not specify the child `kv_role` values. P/D examples below
use the usual `kv_producer` on P and `kv_consumer` on D. Store behavior on D
also depends on the flags described in section 4.2. The examples use the
default `use_layerwise=false`: Store transfers gather the required layer
buffers into chunk objects, rather than saving/loading each layer through
separate per-layer hooks.

### 1.3 Mooncake JSON and its scope

The relevant configuration fragment is:

```json
{
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend",
  "preferred_segment": false,
  "prefer_alloc_in_same_node": true
}
```

This is a fragment, not a complete launch configuration. The backend reads
the file selected by `MOONCAKE_CONFIG_PATH`; a Store deployment also needs
its master address and memory-capacity configuration.

The original outline spells the metadata mode as `p2phandshake`. The code
defines the sentinel as uppercase `P2PHANDSHAKE` and compares it exactly
when initializing a fresh Transfer Engine. The example uses that spelling.
The shared Ascend `GlobalTE` helper also supplies the uppercase value.
See [GlobalTE](../vllm-ascend/vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py),
[the sentinel definition](../wt_mooncake_ascend_timing/mooncake-transfer-engine/include/transfer_metadata.h),
and [connection-string parsing](../wt_mooncake_ascend_timing/mooncake-integration/transfer_engine/transfer_engine_py.cpp).

| Setting | What the checked-out code does |
| --- | --- |
| `metadata_server: P2PHANDSHAKE` | Selects peer exchange of Transfer Engine metadata. It does not replace the Mooncake Store master, which tracks object keys and replicas. |
| `protocol: ascend` | Selects the Ascend transport. The Store backend in this checkout rejects other protocols. Hardware and environment settings determine the concrete transport path. |
| `preferred_segment: false` | The Ascend backend leaves `ReplicateConfig.preferred_segment` unset. It does not explicitly ask the master to place objects in the writer's own segment. |
| `prefer_alloc_in_same_node: true` | Enables single-replica batch placement and transfer grouping. If the first key allocates successfully, subsequent keys prefer its selected segment. In 0.3.11.post1, this does not establish writer-host-first placement. |

There are two levels to `preferred_segment`: the JSON field is a boolean
switch in the Ascend backend, while the Mooncake `ReplicateConfig` field is
a segment-name string. If the switch were enabled, the backend would fill
that string from `self.local_seg`. Without fabric memory, this is normally
`<host-IP>:<Transfer-Engine-port>`; with
`ASCEND_ENABLE_USE_FABRIC_MEM=1`, the backend uses the host IP. The outline
does not specify fabric mode, so the document does not assume it is enabled.

For the given flags, a batch written on P can be allocated in a D-side
segment. Later keys prefer that segment, with allocation fallback if it is
full or unavailable. The preference is reset for each batch; it is not a
placement rule for an entire conversation. The 0.3.11.post1 master accepts
`random`, `free_ratio_first`, and `cxl`; `local_first` is unrecognized and
falls back to `random`.

Sources: [MooncakeBackend and MooncakeStoreConfig](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py),
[`WrappedMasterService::BatchPutStart`](../wt_mooncake_ascend_timing/mooncake-store/src/rpc_service.cpp),
[`Client::BatchPutWhenPreferSameNode`](../wt_mooncake_ascend_timing/mooncake-store/src/client_service.cpp),
and [master configuration parsing](../wt_mooncake_ascend_timing/mooncake-store/include/master_config.h).

### 1.4 Workload

The workload models a coding agent with 30 concurrent conversations, each
lasting ten rounds. The input grows from approximately 40 KB initially to
200 KB in the final round, with an average output of approximately 2K per
round.

Input KB describes text size, not token count or cache size. The outline
does not state whether output “2K” means tokens or bytes; no conversion is
assumed here. Capacity planning requires actual tokenized lengths and the
model's cache layout. Thirty concurrent conversations also does not imply
that every conversation is simultaneously decoding: requests can be queued,
prefilling, transferring, decoding, or waiting for the next round.

The opportunity for reuse is the unchanged prefix of each later prompt. If
round two includes round one's prompt followed by its answer and new tool
results, the original prompt prefix can be reused wherever its compatible
cache remains available. Newly appended content still needs processing.

## 2. Main components

The architecture separates decisions and metadata from the movement of
cache bytes:

```mermaid
flowchart LR
    subgraph P["P node: 4 DP groups, each TP=4"]
        PS["vLLM scheduler and connectors"]
        PH["Active KV cache in NPU HBM"]
        PC["AscendStore client"]
        PS --> PH
        PH -->|"PUT reusable objects"| PC
        PC -->|"GET reusable prefix"| PH
    end
    subgraph Pool["Mooncake Store"]
        M["Master: keys, replicas, allocation, lifetime"]
        S["Contributed host-memory segments on P and/or D"]
        M -. "location metadata" .-> S
    end
    subgraph D["D node: 16 DP groups, each TP=1"]
        DS["vLLM scheduler and connectors"]
        DH["Active KV cache in NPU HBM"]
        DC["AscendStore client"]
        DS --> DH
        DC -->|"GET if enabled and selected"| DH
        DH -->|"PUT if enabled"| DC
    end
    PH ==>|"Hybrid: D initiates a direct READ"| DH
    PC -. "object RPCs" .-> M
    DC -. "object RPCs" .-> M
    PC <-->|"cache bytes"| S
    DC <-->|"cache bytes"| S
```

Pool segments are physically on contributing hosts; the middle box groups
them logically and does not imply a third storage machine. Hybrid also
exchanges request and address metadata over its own side channel, omitted
from this diagram for clarity. RPC means a remote procedure call: a control
request such as asking the master for an object's location. TE is shorthand
for Transfer Engine.

| Component | Responsibility |
| --- | --- |
| P/D request router or proxy | Chooses serving instances and carries P's handoff parameters into D's request. The outline does not identify a particular router implementation. |
| vLLM scheduler and cache manager | Account for local hits, allocate active cache blocks, schedule computation or loading, and decide when blocks can be reused. |
| vLLM-Ascend model runner and attention implementation | Allocate/bind cache tensors and generate or consume their contents on the NPU. |
| `AscendMultiConnector` | Select one external loader per request and forward save/completion work to the relevant children. |
| `MooncakeHybridConnector` | Expose P's live cache buffers, resolve rank/address metadata on D, initiate reads, and coordinate release of P's blocks. |
| `AscendStoreConnector` | Convert token-prefix hashes and cache layouts into Store keys and address lists; coordinate lookup, loading, saving, and completion. |
| `MooncakeBackend` / `MooncakeDistributedStore` | Adapt the connector's operations to Mooncake's batch existence, PUT, and GET APIs. |
| Mooncake Store master | Maintain object metadata, choose allocations, publish completed replicas, and manage leases and eviction. Cache payloads do not pass through this master. |
| Mooncake Transfer Engine | Move bytes between registered memory regions. It does not tokenize prompts or interpret the model's cache contents. |

The connectors have scheduler and worker instances. For the non-layerwise
Store path used here, a local lookup service lets the scheduler ask a worker
to perform layout-aware prefix lookup. The worker owns the tensor addresses
and transfer work. See [AscendStoreConnector and LookupKeyServer](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py).

## 3. Basic concepts

### 3.1 What the KV cache contains

During attention, the model derives information from earlier tokens that
later tokens need to attend to. Keeping that information avoids recomputing
the entire earlier context at every generation step. “KV cache” commonly
means the retained attention keys and values, but this deployment uses the
term more broadly for the state needed to resume DeepSeek-V4 computation.

Prefill processes a prompt and builds this state. Decode repeatedly consumes
the existing state, processes the next token, and extends or updates the
cache. Mooncake copies state produced by the model; it does not generate it.

DeepSeek-V4 uses several cache layouts: compressed attention cache,
sliding-window attention (SWA) cache, indexer cache where configured, and
compressor state. SWA retains the recent context required by its window;
compressed groups represent longer token spans with fewer cache entries.
These layouts have different block sizes and retention rules.

MLA means Multi-head Latent Attention, which caches a compact latent
representation. Names such as C4 and C128 identify compression families
with ratios of four and 128; their associated state buffers retain the
intermediate information needed to continue compression.

The code exposes them through cache specifications and groups. A group lets
the cache manager and connectors handle a compatible collection of layers
or state buffers together. HMA in the code means support for managing these
different attention/cache requirements. A valid restore must supply the
state required by every relevant group at the same resumption position.

For illustration, when `cache_config.block_size=32`, the A3 mapping in
`DSV4_BLOCK_SIZES` contains `[32, 32, 2, 8]` for the MLA, SWA, C4-state, and
C128-state block sizes, with two padded page-size entries `[4160, 32768]`.
This is a layout example, not an assumption that this deployment selected
32. It shows why one universal “bytes per KV block” is insufficient.

Sources: [DeepSeek-V4 cache classes](../vllm-ascend/vllm_ascend/models/deepseek_v4.py),
[`DSV4_BLOCK_SIZES` and attention cache specification](../vllm-ascend/vllm_ascend/models/layer/attention/layer.py),
and [AscendStoreCoordinator](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/coordinator.py).

### 3.2 Tokens, blocks, keys, and segments

These names refer to different units:

| Term | Meaning and example |
| --- | --- |
| Token | A tokenizer output ID. A text byte count cannot determine it without tokenization. |
| Logical cache block | A chunk of the model's cache sequence. For a compressed group, one block can represent `group_block_size × compress_ratio` original tokens. |
| Physical block ID | A slot in a particular worker's allocated cache tensors. P's block 17 need not correspond to D's block 17. |
| Prefix/block hash | An identity derived from a token block, the preceding prefix, and additional cache-affecting inputs. It enables reuse across requests. |
| Store key/object | A string key plus the opaque bytes for one cache chunk, group, and layout/rank namespace. One object can gather slices from several layer buffers. |
| Slice / IOV entry | An address and length describing a memory range to transfer. It need not be contiguous with other slices in the same object. |
| Registered region / TE segment | Memory made addressable to a Transfer Engine peer. Registration by itself creates no reusable Store object. |
| Store segment | Contributed memory in which the Store master allocates object replicas. It has a lifetime and capacity separate from active vLLM cache blocks. |
| Replica | One stored copy of an object. Mooncake's default `ReplicateConfig.replica_num` is one; DP and TP counts are not Store replica counts. |

For a full physical cache block, an address is conceptually:

```text
address = tensor_base + physical_block_id × block_stride
payload length = block_len
```

The stride and payload length can differ because of padding/layout. Both
connectors inspect the actual registered tensors and group metadata instead
of deriving addresses from text length. See [`KVPoolWorker.register_kv_caches`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py)
and [`ChunkedTokenDatabase.prepare_value`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py).

### 3.3 How reusable content is named

vLLM's `hash_block_tokens()` combines the parent block hash, current token
IDs, and extra keys. The parent hash makes the identity depend on the whole
preceding prefix. Identical text in the middle of different prompts does
not automatically represent reusable state.

AscendStore adds the model and layout namespace. Its `PoolKey.to_string()`
produces a key shaped like this:

```text
<model>@pcp0@dcp0@head_or_tp_rank:0@pp_rank:0@group:2@cache_role:kv@cache_family:c4@<chunk_hash>
```

The numbers are illustrative. The fields distinguish context/pipeline
partitions, the KV-head or TP partition, cache group, role, and compression
family. DP rank and request ID are absent from this normal prefix-key
format, allowing compatible DP instances and different requests to reuse
the same objects. The namespace uses the model path's final component; it
does not by itself fingerprint every weight revision or cache-layout option.
Processes sharing a pool therefore need consistent model, layout, and
hashing configuration.

Although the key schema includes `cache_role`, this DeepSeek-V4 branch
registers compressor/indexer state among `kv_caches`. It does not implement
a separate populated `cache_role:state` buffer path. Compression-family
hashes cover the appropriate original-token span while addresses refer to
the compressed cache blocks.

Sources: [`hash_block_tokens`](../vllm/vllm/v1/core/kv_cache_utils.py) and
[`PoolKey`, grouped hashes, and buffer registration](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py).

### 3.4 Active memory and pooled memory have different lifetimes

Active cache lives in each worker's NPU high-bandwidth memory (HBM). Its
blocks can be held for a running request, retained for local prefix reuse,
or recycled when no longer needed. Hybrid temporarily keeps P's source
blocks available for D's read.

Store objects occupy separately contributed memory. In the inspected Ascend
allocator, normal host allocations use `aclrtMallocHost`; fabric mode uses
host fabric-memory allocation. A saved object can remain after the original
P request and its HBM blocks have been released. It can later disappear
through eviction, removal, or loss of its storage owner. The memory pool is
not a permanent archive.

`global_segment_size` configures contributed Store capacity;
`local_buffer_size` is a separate client-buffer setting. Neither is vLLM's
active NPU cache budget. Scheduler-only backend clients contribute zero
capacity. Count actual mounted backing allocations when sizing the pool:
32 model ranks do not automatically imply 32 distinct segment names or
32 copies of each object. If all 32 ranks independently contribute `S`
bytes, their aggregate contribution is `32 × S`, before overhead; that
premise must be checked against the selected client/fabric mode.

SSD offload is a separate optional tier. The outline does not enable it, so
the generation, lookup, and transfer examples below describe memory objects.

Sources: [`MooncakeBackend._setup_store`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py),
[`RealClient::setup_internal`](../wt_mooncake_ascend_timing/mooncake-store/src/real_client.cpp),
and [Ascend memory allocation](../wt_mooncake_ascend_timing/mooncake-transfer-engine/src/transport/ascend_transport/ascend_allocator.cpp).

## 4. P/D KV-cache lifecycle

### 4.1 Generation

#### Allocate and register the cache

At worker initialization, the model runner obtains the model's cache
specifications, allocates tensors, binds them to the attention modules,
and calls `register_kv_caches()`. The connectors record addresses, block
strides, lengths, and group membership. Transfer Engine registration allows
later byte transfers; it does not execute the model or save objects to the
Store. Subsequent per-request block allocation assigns slots in these
preallocated tensors; it does not allocate a new tensor for each prompt
block. See [`NPUModelRunner.initialize_kv_cache`](../vllm-ascend/vllm_ascend/worker/model_runner_v1.py).

#### Process a prompt on P

For each request, P first accounts for reusable cache already resident in
its own HBM. The scheduler then asks the connectors whether they can supply
more of the prefix. AscendStore can load a reusable prefix into newly
allocated P blocks. P computes the remaining prompt suffix.

Chunked prefill can do this computation over several scheduler steps.
AscendStore builds save work as eligible chunks become available; saving
is not restricted to one operation at final request completion. Its worker
selects chunks according to group retention masks, skips objects already
found in the pool, and waits on an NPU event before copying their contents.

In the non-layerwise path, `KVPoolWorker.wait_for_save()` queues work to the
sending thread and then calls `request_queue.join()`. This means Store
saving can contribute to model-step/request latency even though a separate
thread performs the copy. The outline's connector composition alone does
not guarantee that all save latency is hidden behind computation.

Sources: [`KVPoolScheduler.build_connector_meta`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py),
[`KVPoolWorker.wait_for_save`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py),
and [`KVCacheStoreSendingThread._handle_stored_request`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py).

#### Hand off to D and continue generation

At P's handoff point, Hybrid returns request metadata containing P's engine
identity, host/port information, per-group physical block IDs, TP size, and
other transfer parameters. P delays releasing transferable blocks. The
router carries these parameters to D, which allocates its own destination
blocks and reads the missing state from P.

For DeepSeek-V4's compressed state, the Hybrid scheduler sets
`need_truncate`: when the original prompt has `N > 1` tokens, P removes its
last prompt token for this handoff and produces state through `N-1`. D
resumes by processing the trailing token with the correct preceding state.
Consequently, a near-complete cache hit can still require computation of a
boundary token. After loading, D continues normal token generation and
updates its active cache.

Source: [`MooncakeConnectorScheduler` truncation and completion methods](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py).

#### What P TP=4 and D TP=1 mean for cache data

DeepSeek-V4's inspected cache specifications use one KV head, and the
Hybrid rank-mapping code treats MLA/sparse cache as replicated across
eligible P TP ranks. Under the assumed PP/CP=1 layout, D can select one
eligible P TP rank using a deterministic request-ID-derived choice. A
TP=1 decoder does not automatically need to gather four distinct KV shards
merely because P used TP=4. The selected P DP instance still comes from the
request's handoff/routing information.

AscendStore also distinguishes physical TP rank from `head_or_tp_rank`.
For a one-head cache on P TP=4, `put_step=4` and the ranks share logical
head identity zero. In this non-layerwise sending path, eligible chunks
are distributed among those redundant ranks using `shard_rank` and
`shard_size`. This avoids storing each chunk four times while sharing the
PUT work. D TP=1 uses the same logical head identity for compatible groups.
Group-specific state and layout rules still apply.

Sources: [Hybrid remote-rank mapping](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py),
[`KVPoolWorker._init_key_head_config`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py),
and [Store sending and chunk partitioning](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py).

### 4.2 Query: decide what can be reused and where to load it

#### Local HBM lookup comes first

An external hit is counted beyond the prefix already available in the
request's local HBM. For example, if the local cache covers 512 tokens and
the Store can restore through token 2048, the useful external extension is
1536 tokens, subject to group alignment and boundary-token handling.

#### MultiConnector selects one external loader

For the configured children, `get_num_new_matched_tokens()` selects the
first connector reporting a positive count. The method may query later
children too, but a larger later hit does not replace the first selection.
An unresolved lookup (`None`) can defer scheduling. Only the selected child
receives the actual destination blocks and external token count.

| Situation | Expected external loader |
| --- | --- |
| P request preparing a remote decode, with a Store hit beyond local HBM | AscendStore; Hybrid has no remote-prefill load to perform on P |
| P request with no reusable external prefix | None; P computes the missing prompt state |
| D request with live `do_remote_prefill` metadata and missing prompt state | Hybrid, because it is first and reports a positive count |
| D request for which Hybrid reports zero, with Store loading enabled and a usable Store hit | AscendStore |
| The needed prefix is already available in local HBM | No additional external load for that prefix |

The two children do not combine their prefix lengths into a larger hit, and
this selection loop does not retry through Store after a Hybrid transfer
fails. Save/completion hooks are nevertheless forwarded to both children.

Sources: [`MultiConnector.get_num_new_matched_tokens` and allocation routing](../vllm/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py)
and [AscendMultiConnector](../vllm-ascend/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py).

#### Hybrid lookup refers to the live P request

Hybrid checks `request.kv_transfer_params`, including `do_remote_prefill`,
and reports how much prompt state is missing locally. It is not asking the
Store master to search content hashes. Worker-side metadata exchange later
resolves the P cache addresses and Transfer Engine endpoint.

#### Store lookup resolves a restorable prefix

For non-layerwise AscendStore, the scheduler sends token length, hashes,
group IDs, and local-HBM hit length to its local lookup service. The worker
generates the required Store keys and calls `MooncakeBackend.exists()`,
which invokes `batch_is_exist()`.

DeepSeek-V4 lookup is more than stopping at the first absent ordinary
block. `AscendStoreCoordinator` applies the group's sliding-window,
compressed-cache, and retention requirements. The worker expands keys for
required rank partitions, records which are present, and asks the
coordinator for the longest valid common resumption point. Old SWA blocks
outside the needed window need not all be retained. Conversely, finding
most keys is insufficient if one required group cannot resume there.

The lookup result is a token position, not loaded bytes. GET is a later
operation and still has to succeed. The scheduler also reserves a trailing
token for computation when the hit covers the entire request.

Sources: [`KVPoolScheduler.get_num_new_matched_tokens`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py),
[`KVPoolWorker.lookup_scheduler` and `_lookup_with_coordinator`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py),
and [AscendStoreCoordinator](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/coordinator.py).

#### D-side Store use requires additional flags

The outline does not set these `kv_connector_extra_config` fields:

| Flag | Default in this checkout | Effect |
| --- | --- | --- |
| `consumer_is_to_load` | `false` | With `kv_role=kv_consumer`, Store reports zero loadable tokens unless this is enabled. Hybrid selection still takes priority. |
| `consumer_is_to_put` | `false` | With `kv_role=kv_consumer`, disables Store save work unless enabled. |
| `save_decode_cache` | `false` | Skips save metadata for continuing decode increments. Chunked-prefill increments are handled separately. |
| `load_async` | `false` | Controls whether Store loading is asynchronous relative to scheduling; it does not enable consumer loading by itself. |

In particular, saving D's continuing generated cache requires both allowing
consumer PUTs and enabling the decode-increment save path. Merely placing
AscendStore on D does not save every generated token. This distinction
matters when assessing how much of the next coding-agent round is reusable.
Source: [KVPoolScheduler configuration and running-request handling](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py).

### 4.3 Transfer: move bytes and manage their lifetime

#### Path A: live P-to-D transfer through Hybrid

```mermaid
sequenceDiagram
    participant P as P scheduler / worker
    participant R as P/D router
    participant D as D scheduler / worker
    participant T as Mooncake Transfer Engine
    P->>P: Finish transferable prompt state and hold source blocks
    P-->>R: Return remote block IDs and endpoint metadata
    R->>D: Submit decode request with handoff parameters
    D->>D: Select Hybrid and allocate missing cache blocks
    D->>P: Obtain peer cache address metadata if not cached
    D->>T: batch_transfer_sync_read(peer, local, remote, lengths)
    T->>P: Read registered source ranges
    T-->>D: Complete copies into D HBM
    D-->>P: Send completion/cleanup notification
    D->>D: Process boundary token and continue decode
    P->>P: Release source holds when completion obligations finish
```

The diagram shows the successful path. D's receive thread builds address
vectors for each required group and cache buffer. It coalesces suitable
contiguous block runs and calls:

```python
engine.batch_transfer_sync_read(
    session_id, local_addresses, remote_addresses, lengths
)
```

The local addresses are destinations for this READ; the remote addresses
are sources. Names such as `src_list` and `dst_list` in the connector should
be interpreted through the READ opcode, not assumed to describe byte
direction. The Python call is synchronous inside a receive thread, while
the scheduler sees an asynchronous request load.

This path copies directly between active P and D cache buffers. It does not
first PUT the request into Store or consult the Store master for content
keys. The two connectors can share transport infrastructure without sharing
their lookup and object-lifetime semantics.

Source: [`_transfer_kv_cache_all_groups`](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py)
and [`TransferEnginePy::batchTransferSyncRead`](../wt_mooncake_ascend_timing/mooncake-integration/transfer_engine/transfer_engine_py.cpp).

#### Path B: PUT reusable objects into Store

The Store sending thread produces a key and a list of source addresses and
sizes for each chosen chunk. The backend calls
`batch_put_from_multi_buffers(keys, addresses, sizes, replicate_config)`.
Mooncake wraps those ranges as slices and performs the following sequence:

1. `BatchPutStart` asks the master to allocate object replicas. The master
   returns segment endpoints and destination buffer descriptors; new
   replicas are in `PROCESSING` state.
2. The client writes the slices into those destinations. With the configured
   same-node flag, it groups operations by the selected destination segment.
3. After successful transfer, `BatchPutEnd` marks replicas `COMPLETE`, making
   them available for reads. Failed operations follow the revoke/error path.

Publication happens per object; a batch is not one atomic commit covering
every group and key. Existing objects are normally skipped by AscendStore's
existence check. If another writer wins a race, Mooncake can return
`OBJECT_ALREADY_EXISTS`; a PUT does not automatically replace the object.

After a successful PUT, the Store owns an independent copy. Releasing the
original P HBM block does not remove that copy. The default replica count
is one, and allocation may place it on either node according to available
segments and the policy described in section 1.3.

Sources: [`RealClient::batch_put_from_multi_buffers_internal`](../wt_mooncake_ascend_timing/mooncake-store/src/real_client.cpp),
[`Client::BatchPut` and `FinalizeBatchPut`](../wt_mooncake_ascend_timing/mooncake-store/src/client_service.cpp),
[`MasterService::PutStart` and `PutEnd`](../wt_mooncake_ascend_timing/mooncake-store/src/master_service.cpp),
and [ReplicateConfig](../wt_mooncake_ascend_timing/mooncake-store/include/replica.h).

#### Path C: GET Store objects into P or D

The receiving worker derives destination addresses from its own allocated
physical blocks and calls
`batch_get_into_multi_buffers(keys, addresses, sizes)`. Mooncake queries
replica metadata, selects readable replicas, and copies their bytes into
those destination slices.

`GetReplicaList` returns completed replicas and grants a time-bounded lease
to protect the object during reading. The client checks lease validity
around transfer completion. An earlier existence result is not an
indefinite reservation: GET can still encounter a missing object, an
expired lease, or a transfer failure. With one replica, the reader has to
reach that replica's actual location; GET does not relocate it to the
reader's preferred host.

A normal later-round request can therefore follow this route:

```text
Store segment on either host -> P HBM -> D HBM
         AscendStore GET        Hybrid READ
```

These are separate loads on two separate scheduler requests. The P request
uses the pool to reduce prompt computation; the D request uses the live P
handoff. This explains why good Store hit rates can coexist with substantial
P-to-D transfer traffic.

Sources: [`RealClient::batch_get_into_multi_buffers_internal`](../wt_mooncake_ascend_timing/mooncake-store/src/real_client.cpp),
[`Client::BatchQuery` and GET completion checks](../wt_mooncake_ascend_timing/mooncake-store/src/client_service.cpp),
and [`MasterService::GetReplicaList`](../wt_mooncake_ascend_timing/mooncake-store/src/master_service.cpp).

#### Completion and errors

P's source memory must remain valid while an operation still needs it.
`AscendMultiConnector.request_finished_all_groups()` collects child
completion obligations, and the parent connector aggregates their send
completion reports. Freeing a request's active blocks is separate from
evicting its independently saved Store objects.

For diagnosis, distinguish “cleanup finished” from “data arrived correctly.”
Hybrid's receive handler sends cleanup notifications in a `finally` block,
including after a transfer exception. A DONE notification alone is
therefore not proof of success. Store GET exposes per-key errors, and the
Ascend connector has an invalid-block reporting path. The configured
vLLM failure policy and connector error propagation govern request handling;
the MultiConnector ordering itself supplies no automatic Store retry.

Sources: [MultiConnector completion aggregation](../vllm/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py),
[Ascend all-group completion](../vllm-ascend/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py),
[Hybrid receive handler](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py),
and [Store load-error reporting](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py).

### 4.4 Apply the lifecycle to ten coding-agent rounds

Consider one conversation, assuming later prompts preserve the earlier
token prefix and the required objects survive in the pool:

| Round | Work on P | Live handoff to D | Reuse opportunity for later rounds |
| --- | --- | --- | --- |
| 1: about 40 KB input | Load any shared prefix already cached, then compute the missing prompt state; save eligible chunks | D reads missing state from P and generates the answer | Saved prompt chunks become reusable once their PUTs complete |
| 2: prior prompt, answer, and new input | Reuse the valid prefix from local HBM or Store; compute the missing suffix | D again receives the current request's required state | Previous answer tokens may require prefill now if D did not save them; they can become part of newly saved prompt chunks |
| 3–10: input grows toward 200 KB | Repeat lookup, restore, and suffix computation under each group's retention rules | Each request still has its own handoff and destination blocks | Reuse depends on stable hashes, compatible layouts, successful saves, retention, and available capacity |

Changing an early system prompt, tool description, or tokenized chat
template can invalidate the hash chain from that point onward. Likewise,
a pool with many existing objects can have a short usable prefix if a
required group or partition is missing. Cache quality should be measured
as restorable tokens and saved computation, not only as object hit count.

For this workload, keep three budgets separate:

- **Active NPU memory:** model weights, execution workspace, active cache,
  local prefix retention, and P blocks held for transfers.
- **Store capacity:** bytes of distinct retained objects, multiplied by
  their actual replica counts, plus allocator overhead. Sharing reduces
  duplicate objects; group-specific retention changes which chunks exist.
- **Transfer work:** Store GET/PUT payloads plus live Hybrid payloads. The
  same request can incur all three, with local versus remote placement
  affecting where traffic flows.

For a conventional uncompressed attention layer, an illustrative payload
estimate is `tokens × KV_heads × head_dimension × element_bytes × 2`, where
the factor two counts keys and values. DeepSeek-V4's compressed, windowed,
indexer, and state layouts require accounting from their actual tensors and
cache specifications. Use the sum of emitted slice lengths to measure
transfer payload; use physical allocations and distinct stored keys to
measure capacity. Neither 200 KB of input nor a TP count is a cache-byte
estimate.

Useful observations are local-HBM hit tokens, Store hit/load tokens, saved
key counts and per-key errors, actual segment placement, transfer bytes,
queue time, transfer duration, and time until P's held blocks are released.
The local instrumentation commits add Hybrid IOV/transfer metrics and
Mooncake timing detail. Those additions describe this checkout; they should
not be assumed present in an unmodified release wheel. No latency,
throughput, or capacity result is claimed by this source-based introduction.

## 5. Programmer's reading guide

Follow a request through these entry points to connect the concepts above
to the implementation:

| Question | Source and useful symbols |
| --- | --- |
| Where are active tensors allocated and registered? | [model_runner_v1.py](../vllm-ascend/vllm_ascend/worker/model_runner_v1.py): `initialize_kv_cache`, `initialize_kv_cache_tensors`, `_allocate_kv_cache_tensors` |
| Which connector is selected? | [multi_connector.py](../vllm/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py): `get_num_new_matched_tokens`, `update_state_after_alloc`; [ascend_multi_connector.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py): all-group completion |
| How is a Store object named and addressed? | [config_data.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py): `PoolKey`, `ChunkedTokenDatabase`, `prepare_value` |
| How does the scheduler plan Store work? | [pool_scheduler.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py): lookup, `build_connector_meta`, `_process_running_cached_request` |
| How is a valid hybrid-cache hit determined? | [pool_worker.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py): `lookup_scheduler`, `_lookup_with_coordinator`; [coordinator.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/coordinator.py): `find_longest_cache_hit` and masks |
| Where do Store transfers wait and execute? | [pool_worker.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py): `wait_for_save`; [kv_transfer.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py): sending/receiving threads |
| Where are JSON settings passed into Mooncake? | [mooncake_backend.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py): `MooncakeStoreConfig`, `_setup_store`, `exists`, `put`, `get` |
| Where are P/D ranks and live reads resolved? | [mooncake_hybrid_connector.py](../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py): scheduler handoff, `_get_remote_ranks_for_req`, `_transfer_kv_cache_all_groups`, receive-handler cleanup |
| How do Python address lists become Store operations? | [real_client.cpp](../wt_mooncake_ascend_timing/mooncake-store/src/real_client.cpp): multi-buffer PUT/GET; [client_service.cpp](../wt_mooncake_ascend_timing/mooncake-store/src/client_service.cpp): `BatchPut`, `BatchQuery`, transfer finalization |
| Who chooses placement and publishes readable replicas? | [rpc_service.cpp](../wt_mooncake_ascend_timing/mooncake-store/src/rpc_service.cpp): `BatchPutStart`; [master_service.cpp](../wt_mooncake_ascend_timing/mooncake-store/src/master_service.cpp): allocation, `PutEnd`, `GetReplicaList`, eviction |
| What does the live READ API mean? | [transfer_engine_py.cpp](../wt_mooncake_ascend_timing/mooncake-integration/transfer_engine/transfer_engine_py.cpp): `batchTransferSyncRead`, `batchTransferSync` |

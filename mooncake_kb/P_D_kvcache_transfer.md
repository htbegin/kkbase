# DeepSeek-V4-Flash KV-cache transfer between Ascend A3 P and D nodes

## Scope and confirmed deployment

This analysis covers a two-node Prefill/Decode deployment:

- one Ascend A3 node runs the Prefill (P) workers;
- one Ascend A3 node runs the Decode (D) workers;
- the configured `MultiConnector` order is:
  1. `MooncakeHybridConnector`;
  2. `AscendStoreConnector`;
- `AscendStoreConnector` uses `backend: mooncake`;
- the Mooncake in-memory pool is **2 TB in aggregate**, calculated as the sum of the registered `global_segment_size` values contributed by worker ranks on both the P and D nodes.

The source snapshot inspected on 2026-08-20 is:

| Repository | Branch | Commit |
| --- | --- | --- |
| vLLM | `main` | `db92053e97b5630a6a36118693b1dffe9b03be36` |
| vLLM-Ascend | `main` | `1ba7ee4e0319e5a0333ed0e50042b91823f49c26` |
| Mooncake | `main` | `f90ae691f109e49a60920e0c8abbf7e572826d8c` |

This is a static source-code trace. It does not include an A3 runtime capture, transfer log, or failure-injection test.

## Executive conclusion

The two child connectors provide two independent data paths:

1. `MooncakeHybridConnector` is the latency-critical, live P-HBM-to-D-HBM path for the current PD request. D initiates a Mooncake Transfer Engine read from P's registered KV-cache addresses.
2. `AscendStoreConnector` is the reusable, content-addressed cache path. It copies KV-cache blocks between NPU HBM and the shared 2 TB collection of Mooncake memory segments contributed by P and D worker ranks.

`MultiConnector` does not stripe, merge, or dynamically fail over between those paths. For each scheduler request, it loads from the **first child in configuration order that advertises a positive external prefix**, while request completion is offered to every child so that all applicable save/send operations can run. This policy is stated directly in [vLLM's `MultiConnector`](./vllm/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L128-L136), and the first-positive selection is implemented in the same file at [lines 391-410](./vllm/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L391-L410).

On Ascend, the connector factory replaces upstream `MultiConnector` with `AscendMultiConnector`, and maps both requested child names to the Ascend implementations ([registration](./vllm-ascend/vllm_ascend/distributed/kv_transfer/__init__.py#L20-L49)). `AscendMultiConnector` preserves first-positive loading and invokes every HMA-capable child at request completion ([all-group completion](./vllm-ascend/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L129-L156)).

## Physical and logical data paths

```mermaid
flowchart LR
    subgraph P["Ascend A3 Prefill node"]
        PS["P scheduler<br/>Hybrid first, Store second"]
        PHBM["P NPU HBM<br/>DeepSeek-V4 cache groups"]
        HP["P MooncakeHybrid<br/>metadata/send side"]
        ASP["P AscendStore<br/>Mooncake backend"]
        PS --> PHBM
        PHBM -. "registered addresses and block IDs" .-> HP
        PHBM -->|"put newly available blocks"| ASP
        ASP -->|"load reusable prefix"| PHBM
    end

    subgraph POOL["Mooncake Store: aggregate registered capacity = 2 TB"]
        MASTER["Mooncake master<br/>keys, replicas, placement, leases"]
        PSEG["Segments contributed<br/>by P worker ranks"]
        DSEG["Segments contributed<br/>by D worker ranks"]
        MASTER -. "placement metadata" .-> PSEG
        MASTER -. "placement metadata" .-> DSEG
    end

    subgraph D["Ascend A3 Decode node"]
        DS["D scheduler<br/>Hybrid first, Store second"]
        DHBM["D NPU HBM<br/>allocated destination blocks"]
        HD["D MooncakeHybrid<br/>read/receive side"]
        ASD["D AscendStore<br/>Mooncake backend"]
        DEC["Decode and MTP"]
        DS --> DHBM
        HD --> DHBM
        ASD -->|"load pool prefix if enabled"| DHBM
        DHBM --> DEC
        DHBM -. "optional consumer_is_to_put" .-> ASD
    end

    HP -. "control metadata and handshake" .-> HD
    PHBM == "D-initiated batch READ<br/>HCCS or RDMA" ==> DHBM
    HD -. "DONE; release P blocks" .-> HP

    ASP --> PSEG
    ASP --> DSEG
    PSEG --> ASP
    DSEG --> ASP
    PSEG --> ASD
    DSEG --> ASD
```

There are two distinct uses of Mooncake in this graph:

- Hybrid uses Mooncake **Transfer Engine** directly against registered P and D KV-cache buffers. It does not consume capacity from the 2 TB Store pool.
- AscendStore uses **Mooncake Store**, including the master and the P/D registered segments. The pool may internally use the same Ascend transport facilities, but its object lookup, placement, lifetime, and reuse semantics are separate from Hybrid's live request transfer.

## End-to-end lifecycle

### 1. P schedules the prefill request

P first accounts for any prefix already resident in its local HBM. It then asks both child connectors how many additional tokens they can supply.

For a normal PD prefill request carrying `do_remote_decode`, `MooncakeHybridConnector` does not load KV into P; it prepares the request for a later P-to-D handoff. Consequently, on P:

- if AscendStore has a reusable prefix, AscendStore can load it from any pool segment into P HBM;
- if the Store has only a partial prefix, P loads that prefix and computes the suffix;
- if the Store misses, P computes the required prompt state normally.

Therefore a repeated request can legitimately take this two-stage route:

```text
Mooncake pool segment -> P HBM -> D HBM
       AscendStore load     Hybrid live read
```

This is not one `MultiConnector` load combining two children. The P scheduler selected AscendStore for its load; later, the separate D scheduler selects Hybrid to receive the now-available P HBM state.

### 2. P finishes the transferable prompt state

When the P request reaches its handoff point, `MooncakeHybridConnector` returns transfer parameters containing the remote block IDs, P engine identity, host, handshake port, topology mapping, and trailing token information. P delays freeing those HBM blocks ([P transfer metadata and delayed free](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1423-L1470)).

At the same completion boundary, `AscendStoreConnector` may save the content-addressed KV blocks to the Mooncake pool. Thus the same P HBM buffers can be consumed independently by:

- D's live Hybrid read; and
- Mooncake Store's `put` operation for future reuse.

`AscendMultiConnector` counts all asynchronous completion obligations, so the request's blocks are not considered releasable merely because one child finishes before the other ([completion aggregation](./vllm-ascend/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L129-L156)). Existing pool objects may be skipped rather than rewritten.

### 3. D chooses its load source

On D, `MooncakeHybridConnector` is first in the configured list. When valid `do_remote_prefill` metadata exists, it advertises the prompt state still missing after D's local HBM hit ([Hybrid scheduler lookup](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1335-L1370)). Because that count is positive, Hybrid wins even if AscendStore also reports the same prefix.

D allocates destination HBM blocks for every required hybrid-memory group. The worker resolves P's registered base addresses and maps the relevant P TP/PP ranks to the D rank. For each group and cache buffer, it builds local address, remote address, and length vectors, then calls `batch_transfer_sync_read()` ([all-group transfer](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L638-L715)). Mooncake defines that operation as copying remote buffers into local buffers ([Transfer Engine API](./Mooncake/docs/source/api-reference/python/transfer-engine.md#L337-L351)).

After all reads finish, D acknowledges completion and P can release its held blocks. With DeepSeek-V4 compressed state, P may provide state through prompt token `N-1`, while D recomputes the required trailing token before decode so that the recurrent/compressed state is correct.

### 4. D uses AscendStore only when Hybrid does not claim the load

Because Hybrid is first, AscendStore becomes D's loader only when Hybrid advertises zero tokens before selection. The meaningful case is a request entering D without active `do_remote_prefill` state. A complete D-local HBM hit can also reduce Hybrid's external count to zero, but then no external loader is normally needed.

Malformed Hybrid metadata is not a clean Store-selection case. If `do_remote_prefill` is still true, Hybrid can advertise a positive token count before the worker discovers missing block/address fields; the request does not automatically fall through to AscendStore.

D-side Store loading is additionally gated by `consumer_is_to_load`. Its default is `false`; when false, the D Store connector always reports zero external tokens ([scheduler gate](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L521-L540), [documented default](./vllm-ascend/docs/source/user_guide/feature_guide/kv_pool.md#L32-L41)). Merely listing `AscendStoreConnector` in `MultiConnector` does not enable D-side pool reads.

When enabled and selected, AscendStore finds the largest prefix that is simultaneously present for every required rank and every DeepSeek-V4 cache group. The worker explicitly intersects the hit positions across groups ([pool lookup](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L2335-L2440)). It then calls Mooncake `batch_get_into_multi_buffers()` to copy the selected objects into D HBM ([Mooncake backend get](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L223-L247)). Any uncached suffix follows the deployment's normal compute/reschedule path.

## Routing decision graph for the confirmed order

```mermaid
flowchart TD
    subgraph PR["P-side request"]
        P0["Start with P-local HBM prefix"] --> P1["Probe Hybrid then Store"]
        P1 --> P2{"Store common-prefix hit?"}
        P2 -- Yes --> P3["Load pool prefix into P HBM"]
        P2 -- No --> P4["Compute prompt state on P"]
        P3 --> P5["Compute missing suffix / trailing state"]
        P4 --> P6["P handoff point"]
        P5 --> P6
        P6 --> P7["Hybrid exposes live P blocks to D"]
        P6 --> P8["AscendStore puts reusable objects"]
    end

    subgraph DR["D-side request"]
        D0["Start with D-local HBM prefix"] --> D1["Probe Hybrid then Store"]
        D1 --> D2{"Hybrid advertises positive tokens?"}
        D2 -- Yes --> D3["Hybrid selected"]
        D3 --> D4["D reads P HBM directly"]
        D4 --> D5{"Read succeeds?"}
        D5 -- Yes --> D6["Acknowledge P; decode"]
        D5 -- No --> DF["Log/complete cleanup;<br/>no Store retry"]

        D2 -- No --> D7{"consumer_is_to_load=true<br/>and pool hit?"}
        D7 -- Yes --> D8["AscendStore selected"]
        D8 --> D9{"Replica location"}
        D9 -- "D-side segment" --> DL["Local/fabric-memory get"]
        D9 -- "P-side segment" --> DRR["Remote get"]
        DL --> D10["Compute suffix; decode"]
        DRR --> D10
        D7 -- No --> D11["No external load;<br/>normal compute/reschedule path"]
    end
```

## Complete case matrix

### P-side cases

| P-local HBM | Mooncake pool | Selected external loader | Result |
| --- | --- | --- | --- |
| Complete usable prefix | Irrelevant | None | P reuses local blocks, computes any required trailing token, then prepares the Hybrid handoff. |
| Partial prefix | Longer common Store prefix | AscendStore | Store fills the gap up to its common hit; P computes the suffix. |
| No useful prefix | Full or partial Store hit | AscendStore | Pool-to-P-HBM transfer, followed by any remaining P computation. |
| Partial or no prefix | Miss, eviction, lookup error, or cold lazy store | None | P computes the missing prompt state. |

### D-side cases

| D-local HBM | Hybrid advertisement | Store state | Selected loader | Result |
| --- | --- | --- | --- | --- |
| Complete usable prefix | Zero remaining tokens | Any | None | No payload read; if P is holding blocks, Hybrid can still send the cleanup acknowledgement. |
| Partial or no prefix | Positive | Hit or miss | Hybrid | D pulls only the state missing after its local HBM prefix. Store cannot override Hybrid. |
| Partial or no prefix | Zero | Hit and `consumer_is_to_load=true` | AscendStore | D loads the longest common pool prefix and computes/reschedules the suffix. |
| Partial or no prefix | Zero | Hit but `consumer_is_to_load=false` | None | The configured Store is not a D loader; normal compute/reschedule path follows. |
| Partial or no prefix | Zero | Miss, eviction, lookup error, or cold store | None | No external KV is available. |
| Partial or no prefix | Positive, then transfer fails | Pool may contain data | Hybrid remains selected | No post-selection fallback to Store. |
| Partial or no prefix | Zero | Store selected, then get fails | Hybrid may have become available later | No post-selection fallback to Hybrid. |

The two external connectors never contribute different pieces to the same scheduler load. A request may combine local HBM with one selected external source, but not Hybrid-prefix plus Store-suffix or Store-prefix plus Hybrid-suffix in one scheduling decision.

## Meaning and placement of the 2 TB pool

The confirmed capacity is:

```text
2 TB = sum(P worker-rank global segments)
     + sum(D worker-rank global segments)
```

More explicitly:

```text
2 TB = sum(global_segment_size[p], p in contributing P workers)
     + sum(global_segment_size[d], d in contributing D workers)
```

`global_segment_size` is per contributing card/worker rank and must be 1 GiB aligned ([KV Pool configuration](./vllm-ascend/docs/source/user_guide/feature_guide/kv_pool.md#L95-L123)). The worker-side Mooncake backend contributes its configured global segment; the scheduler-only client passes zero and therefore does not add capacity ([backend setup](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L93-L166)).

If all contributing ranks use the same segment size:

```text
per-rank global_segment_size = 2 TB / (number of P contributors + number of D contributors)
```

Capacity arithmetic should use the configured byte values rather than relying on the ambiguous `TB` label. If the reported total means 2048 GiB, 16 contributing ranks imply 128 GiB per rank and 32 contributors imply 64 GiB per rank. The actual divisor must be taken from the number of worker processes that initialize a contributing Mooncake backend, not merely from the count of two physical nodes.

The Mooncake master does not hold the 2 TB payload. It holds object metadata and chooses one or more registered segments for each replica. The default `ReplicateConfig` creates one memory replica ([default replica count](./Mooncake/mooncake-store/include/replica.h#L104-L120)), so an object normally occupies one P-side or D-side segment rather than being copied once to every segment.

The vLLM-Ascend backend sets `prefer_alloc_in_same_node=true` by default ([backend configuration](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L269-L313)). Consequently, a P-originated put normally prefers capacity on the P node, but placement can use another eligible segment when local capacity or master policy requires it. During a get, Mooncake prefers a local memory replica and then any memory replica ([replica selection](./Mooncake/mooncake-store/src/real_client.cpp#L6090-L6169)). Therefore:

- object on a P segment, D reader: remote pool-to-D-HBM transfer;
- object on a D segment, D reader: local/fabric-memory transfer into D HBM;
- object on a P segment, P reader: local/fabric-memory transfer into P HBM;
- object on a D segment, P reader: remote pool-to-P-HBM transfer.

On supported A3 systems, `ASCEND_ENABLE_USE_FABRIC_MEM=1` enables the Mooncake Store fabric-memory path. The documented transport supports HCCS and RDMA; HCCS is the default within supported A3 supernodes, while `HCCL_INTRA_ROCE_ENABLE=1` selects RDMA ([Ascend transport](./Mooncake/docs/source/design/transfer-engine/ascend_direct_transport.md#L7-L101)).

The deployment's 2 TB figure is specifically the sum of `global_segment_size` contributions. It must not be confused with `MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES`, whose 2 TiB default is a **per-rank SSD reporting limit**, not in-memory pool capacity ([SSD quota warning](./vllm-ascend/docs/source/user_guide/feature_guide/kv_pool.md#L455-L467)).

## DeepSeek-V4-Flash cache layout implications

DeepSeek-V4-Flash uses hybrid attention with Compress-4 and Compress-128 layers ([model guide](./vllm-ascend/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1-L10)). The current vLLM backend distinguishes SWA-only, C4A, and C128A layer types, each with different cache behavior ([sparse/SWA backend](./vllm/vllm/v1/attention/backends/mla/sparse_swa.py#L29-L55)).

Both selected connectors implement HMA-aware transfer. They enumerate the runtime cache groups and their physical cache buffers, rather than assuming one flat K/V tensor. AscendStore derives the byte length and stride from each real cache tensor ([block metadata](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L685-L745)); its Mooncake object payload is the sum of the slices passed by the connector. The 2 TB capacity does not change compression ratios or inflate a block to a fixed pool object size.

## Failure and edge-case semantics

### No cross-connector retry after selection

The `_requests_to_connector` mapping fixes one loader for the request. Non-selected children receive zero external tokens and empty blocks unless they explicitly require full-block visibility ([Ascend allocation dispatch](./vllm-ascend/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L81-L93)). There is no mechanism that retries the next child after the chosen worker transfer fails.

Hybrid's receive worker currently catches a transfer exception, logs it, always sends cleanup notifications, and marks its task complete ([Hybrid error path](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L591-L625)). It does not query AscendStore after that failure.

For DeepSeek-V4's multiple cache groups, the Store worker logs failed blocks and explicitly skips its invalid-block fallback to avoid a scheduler crash ([Store HMA error handling](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L970-L1012)). The documented `kv_load_failure_policy=recompute` is not yet supported for hybrid-attention models such as DeepSeek-V4 ([policy documentation](./vllm-ascend/docs/source/user_guide/feature_guide/kv_pool.md#L21-L30)). The deployment must therefore treat post-selection transfer errors as failures, not as automatic switching between Hybrid and Store.

### Pool save failure versus current-request transfer

A failed AscendStore put prevents or reduces future pool reuse, but it does not reroute the current Hybrid payload through the Store. Conversely, successful Store persistence does not make it a fallback for a Hybrid read that has already been selected.

### Cold/lazy Store

For compressed models with A3 fabric memory, the Mooncake backend can defer Store initialization. Before initialization, `exists()` returns misses ([lazy lookup behavior](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L63-L80), [exists path](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L179-L187)). Initial requests can therefore use P computation plus Hybrid even when the 2 TB segments are correctly configured.

### Eviction and capacity pressure

The 2 TB is configured registered capacity, not a guarantee that every historical prefix remains present. Replica placement, allocation overhead, eviction watermarks, leases, fragmentation, and failed puts reduce the prefix set actually reusable by a later request. An evicted object is simply a lookup miss before selection; it does not disable the live Hybrid path.

### Recompute scheduler is separate

DeepSeek-V4's `recompute_scheduler_enable=true` sends requests back to P when D lacks sufficient KV-cache capacity ([model deployment guide](./vllm-ascend/docs/source/tutorials/models/DeepSeek-V4-Flash.md#L1068-L1072)). This is a capacity/preemption mechanism. It must not be interpreted as `MultiConnector` retrying AscendStore after a Hybrid transfer failure.

## Topology constraints

The current `MooncakeHybridConnector` imposes these configuration constraints:

- `prefill_context_parallel_size * decode_context_parallel_size == 1` ([scheduler assertion](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1184-L1200));
- P TP must be greater than or equal to D TP ([worker validation](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1488-L1500));
- Decode PP size must be 1 ([parallel configuration](./vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1590-L1607)).

These are startup/configuration constraints. `AscendStoreConnector` supporting additional rank-key layouts does not relax them, because Hybrid remains an active child in this deployment.

## Operational checks for this deployment

1. Confirm both nodes use the exact child order `MooncakeHybridConnector`, then `AscendStoreConnector`.
2. Confirm P and D use the same Mooncake master address and hash environment, including synchronized `PYTHONHASHSEED`.
3. Sum only contributing worker-rank `global_segment_size` values and verify the result is 2 TB in the intended byte units; do not count scheduler clients.
4. Verify whether D is intended to read the pool. If yes, set and log `consumer_is_to_load=true`; otherwise the D-side 2 TB segments still contribute capacity but AscendStore never wins a D load.
5. Decide whether D should publish decode-generated KV. It is disabled unless `consumer_is_to_put=true`.
6. Validate `PCP=DCP=1`, P TP >= D TP, and D PP = 1 before runtime testing.
7. Log the selected child per request and distinguish:
   - Hybrid P-HBM-to-D-HBM bytes;
   - AscendStore pool-to-P-HBM or pool-to-D-HBM bytes;
   - Store puts and placement segment;
   - local-HBM hits and recomputed suffixes.
8. Treat a post-selection transfer error as a hard correctness event; do not assume the other child was attempted.

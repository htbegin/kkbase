# Mooncake `prefer_alloc_in_same_node` vs. `allocation_strategy=local_first`

Audited: 2026-09-05

## Summary

The two settings do not conflict in recent upstream Mooncake. They operate at
different scopes:

- `prefer_alloc_in_same_node=true` is a client/request-level hint carried in
  `ReplicateConfig`.
- `allocation_strategy=local_first` is a global Mooncake master policy.

For a single memory replica, the master enables host-aware placement when
either setting requests it:

```cpp
(allocation_strategy_type_ == AllocationStrategyType::LOCAL_FIRST ||
 config.prefer_alloc_in_same_node) &&
config.replica_num == 1
```

Setting both does not execute local-first selection twice. However,
`prefer_alloc_in_same_node=true` also changes the BatchPut procedure: after the
first key is allocated, later keys in that batch prefer the exact segment used
by the first key. Therefore the two settings overlap for placement but are not
completely redundant.

The correct master option spelling is `allocation_strategy`. The misspelled
form `allocation_strategry` is not the intended configuration field.

## Configuration scopes

| Setting | Owner | Scope | Main purpose |
| --- | --- | --- | --- |
| `prefer_alloc_in_same_node=true` | Client / upper layer | The current write request | Request writer-host placement and enable same-segment batch behavior |
| `allocation_strategy=local_first` | Mooncake master | All eligible clients and writes | Apply writer-host-first placement cluster-wide |

Mooncake's bare `ReplicateConfig` defaults
`prefer_alloc_in_same_node` to `false`. The vLLM-Ascend Mooncake backend defaults
its corresponding configuration to `true` and passes it in the
`ReplicateConfig` used by `batch_put_from_multi_buffers()`.

The Mooncake master defaults to `allocation_strategy=random`; `local_first`
must be enabled explicitly on a version that supports it:

```yaml
allocation_strategy: "local_first"
```

or:

```bash
mooncake_master --allocation_strategy=local_first
```

## Behavior matrix

| Request flag | Master strategy | Effective behavior |
| --- | --- | --- |
| `false` | Not `local_first` | Use the configured master strategy, normally random |
| `true` | Not `local_first` | Host-aware placement for this eligible request, plus same-segment batching |
| `false` | `local_first` | Host-aware placement for all eligible requests; keys are placed independently |
| `true` | `local_first` | The same host-aware placement, plus same-segment batching for this request |

## Exact upstream placement procedure

The following describes recent upstream Mooncake for a memory write with
`replica_num == 1`.

### 1. Establish the host identity

The client obtains a stable `host_id` and attaches it to both mounted segment
metadata and write requests. Recent upstream documentation supports overriding
the derived value with `MOONCAKE_HOST_ID`.

All writer and store processes on one physical or logical host must report the
same host ID. In Kubernetes, a stable node identity such as `spec.nodeName` is
more suitable than a pod IP.

Loopback, wildcard, empty, or inconsistent host identities cannot reliably
activate writer-local placement. In that case, allocation falls back to the
ordinary strategy.

### 2. Maintain the active host-to-segment index

When store segments are mounted, the master maintains an index equivalent to:

```text
host_id -> active segment names
client_id -> writer host_id
```

Unmounted, unavailable, or otherwise non-allocatable segments are removed from
the active placement candidates.

### 3. Decide whether local-first applies

During `PutStart`, writer-host placement is enabled when:

```text
(master is LOCAL_FIRST OR request prefers the same node)
AND replica_num == 1
```

This condition applies to memory placement. It does not make NoF allocation
host-local.

### 4. Construct the ordered candidate list

The master constructs the allocation order as follows:

```text
explicit preferred_segment or preferred_segments
    -> segments on the writer's host
    -> segments on later hosts in ordered fallback
    -> ordinary strategy fallback, if any candidates remain
```

Explicit preferred segments are tried first, but they are still preferences.
If an explicit segment is full or unavailable, allocation continues through
the automatically constructed host order.

### 5. Order hosts and segments

Active host IDs are sorted lexicographically and visited cyclically, beginning
with the writer's host when it exists. For example:

```text
writer host0: host0 -> host1 -> host2 -> host3
writer host1: host1 -> host2 -> host3 -> host0
writer host2: host2 -> host3 -> host0 -> host1
```

If the writer's host has no active segment, traversal starts at the next
greater active host ID and wraps at the end.

Within each host, segment names are sorted and the starting point is rotated
for every key:

```text
start = hash(key) % number_of_segments_on_host
```

Consequently, `local_first` alone does not force all keys onto the first local
segment. Different keys can start from different local segments and distribute
pressure within the host.

### 6. Attempt allocation

The allocator tries candidates in order:

```text
local segment 0
    -> another local segment
    -> next remote host's segments
    -> subsequent remote hosts
```

The first segment with sufficient space wins. Local placement is therefore a
best-effort preference, not a strict guarantee. If every eligible allocator
fails, `PutStart` returns `NO_AVAILABLE_HANDLE`.

Internally, upstream `LOCAL_FIRST` creates a `RandomAllocationStrategy`, but
the host-aware ordering has already been encoded in the strategy's
`preferred_segments` argument. The random fallback is normally reached only
when the host-derived list is empty or does not cover every allocator.

### 7. Transfer and publish

After `PutStart` returns the selected replica descriptor, the client transfers
the object to that segment. A successful `PutEnd` changes the object metadata
from the processing state to a readable completed state.

## Extra BatchPut effect of `prefer_alloc_in_same_node=true`

The request flag selects an additional batch procedure:

1. Allocate the first key.
2. Read the actual memory segment selected for that key.
3. Set that exact segment as `preferred_segment` for subsequent keys in the
   batch.
4. Group the transfers by destination segment and submit batched transfers.

For example, suppose writer host A owns segments `A0` and `A1`:

```text
allocation_strategy=local_first only:
    key0 may select A0
    key1 may select A1 because its key hash is different

prefer_alloc_in_same_node=true:
    key0 selects A0
    key1, key2, ... try A0 first
```

If `A0` becomes full, a later key can still fall back to `A1` and then to
remote hosts. Thus the request flag encourages exact-segment batch colocation;
it does not make colocation mandatory.

## Restrictions and non-effects

- Host-aware local-first placement currently targets memory writes with
  `replica_num == 1`.
- The `prefer_alloc_in_same_node` BatchPut path rejects
  `replica_num != 1` and NoF replicas.
- The policy is host-level, not NUMA-, GPU-, NPU-, or NIC-level placement.
- `allocation_strategy=local_first` is one master strategy; it cannot
  simultaneously be `free_ratio_first` or another strategy.
- These settings decide PUT placement. They do not move an existing object or
  change its location during GET.
- With only one replica, a GET must read that replica even if PUT fell back to a
  remote host.

## Important behavior of this worktree

The checked-out Mooncake worktree
`../wt_mooncake_ascend_timing` is on commit
`2b75baa788471fde186de34a30f165166fff7fff` and predates upstream
host-aware `local_first` support.

Its master configuration parser accepts only:

```text
random
free_ratio_first
cxl
```

On this branch, setting the correctly spelled
`allocation_strategy=local_first` produces an unrecognized-value warning and
falls back to `random`.

The older branch implements `prefer_alloc_in_same_node=true` as follows:

```text
allocate the first batch key using the existing allocation strategy
    -> use the first key's selected segment as preferred_segment
       for the remaining batch keys
```

It has no writer `host_id` placement step. Therefore the first key is not
guaranteed to land on the writer's host. Later keys merely prefer the same
segment that happened to be selected for the first key.

To make the first allocation local on this older branch, the upper layer must
provide a correct local `preferred_segment`, such as by enabling the separate
vLLM-Ascend `preferred_segment` option. Otherwise the first allocation follows
the configured master strategy, which is random after the unsupported
`local_first` value falls back.

## References

- [Upstream Mooncake local-first deployment documentation](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/mooncake-store-deployment-guide.md#local-first-allocation)
- [Upstream master host-aware allocation](https://github.com/kvcache-ai/Mooncake/blob/31b5983ee9e648f3b79207205ccbae9a484f8cd0/mooncake-store/src/master_service.cpp#L4013-L4092)
- [Upstream host and segment ordering](https://github.com/kvcache-ai/Mooncake/blob/31b5983ee9e648f3b79207205ccbae9a484f8cd0/mooncake-store/src/segment.cpp#L53-L95)
- [Upstream same-segment BatchPut behavior](https://github.com/kvcache-ai/Mooncake/blob/31b5983ee9e648f3b79207205ccbae9a484f8cd0/mooncake-store/src/rpc_service.cpp#L434-L490)
- [vLLM-Ascend request configuration](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L1338-L1353)
- [Current worktree's strategy parser](../wt_mooncake_ascend_timing/mooncake-store/include/master_config.h#L437-L450)
- [Current worktree's older BatchPut behavior](../wt_mooncake_ascend_timing/mooncake-store/src/rpc_service.cpp#L994-L1034)

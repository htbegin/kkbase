# Mooncake Get Procedure

How a client retrieves a key from the Mooncake KV store. The master is **metadata-only** during Get: it returns replica descriptors + a read lease and is then bypassed for data transfer. The client pulls data itself via RDMA, SPDK NVMe-oF, shared-filesystem file read, or a holder RPC depending on replica type.

## Two client layers

- **`Client`** (`mooncake-store/src/client_service.cpp`) — base layer; handles MEMORY / NOF_SSD / DISK replicas directly.
- **`RealClient`** (`mooncake-store/src/real_client.cpp`) — wraps `Client`; adds the LOCAL_DISK holder-RPC path and the XDS SSD->NPU direct-read path.

## Sequential flow (single key)

### 1. Query master for replica list

- `Client::Query(key)` -> `master_client_.GetReplicaList(key, tenant_id)` RPC (`master_client.cpp:517`).
- Master handler `MasterService::GetReplicaList` (`master_service.cpp:1308-1375`):
  - Builds `vector<Replica::Descriptor>` of all `COMPLETE` replicas.
  - `GrantLeaseForGroup(...)` grants a read lease (default TTL `default_kv_lease_ttl_`) that prevents eviction during the transfer.
  - If `promotion_on_hit_` is on and only LOCAL_DISK replicas exist, sets `promotion_eligible` and calls `TryPushPromotionQueue(object_id)` after releasing the metadata lock (`master_service.cpp:1359-1372`).
  - Returns `GetReplicaListResponse{replicas, lease_ttl_ms}`.
- Note: `BatchGetReplicaList` is **not a true batch** — `WrappedMasterService::BatchGetReplicaList` (`rpc_service.cpp:999-1043`) loops per key server-side.

### 2. Pick a replica

- `Client::Get` uses `FindFirstCompleteReplica` (first COMPLETE) (`client_service.cpp:1067, 3832`).
- `RealClient::SelectBestReplica` (`real_client.cpp:293-329`) is the production selector, with preference order:
  1. local MEMORY replica
  2. local NOF_SSD replica
  3. any MEMORY replica
  4. any NOF_SSD replica
  5. LOCAL_DISK replica
  6. DISK replica
- Optional hot-cache redirect: `RedirectToHotCache(key, replica)` rewrites the descriptor to a local buffer on cache hit (`client_service.cpp:1078`).

### 3. Pull data — strategy depends on replica type

`TransferSubmitter::submit` (`transfer_task.cpp:950-1005`) picks a strategy per replica type:

| Replica type | Holder RPC? | How data is pulled |
|---|---|---|
| **MEMORY** | No | `selectStrategy`: local endpoint -> `LOCAL_MEMCPY` (same-process memcpy via `MemcpyWorkerPool`); else `TRANSFER_ENGINE` -> `engine_.openSegment(endpoint)` + `submitTransfer` (one-sided RDMA READ). |
| **NOF_SSD** | No | `submitSpdkNofOperation` — SPDK NVMe-oF READ directly to the SSD target; reader must supply one contiguous `{ptr, size}`. No range reads. |
| **DISK** | No | `submitFileReadOperation` — `StorageBackend::LoadObject(file_path)` on `FilereadWorkerPool`; works because DISK uses a shared filesystem visible to the reader. |
| **LOCAL_DISK** | **Yes** | The file is on the holder's private SSD. See section 4 below. |

### 4. LOCAL_DISK path (holder RPC + RDMA)

Lives in `RealClient` (`real_client.cpp:5586-5755`):

1. Reader extracts `transport_endpoint` (= holder's `ip:port`) from `LocalDiskDescriptor`.
2. **Optional XDS direct path** (`real_client.cpp:5603-5720`): if reader == holder and `XdsLocalReader` is configured, looks up the file via `BucketStorageBackend::LookupKey` and issues `xds_reader->BatchRead(file_fd, entries)` — a zero-CPU-copy SSD -> NPU HBM read through `/dev/p2p_device`. Falls back to RPC on alignment/lookup failure.
3. **Standard RPC path**: `client_requester_->batch_get_offload_object(holder_endpoint, keys, sizes)` — coro_rpc call to the holder's `RealClient::batch_get_offload_object` (`real_client.cpp:5547-5575`).
4. Holder runs `FileStorage::BatchGet` (`file_storage.cpp:341-380`):
   - `AllocateBatch` — allocates a registered CPU staging buffer per key from `client_buffer_allocator_`.
   - `BatchLoad` — reads SSD files into the staging buffers via `storage_backend_->BatchLoad`.
   - Returns `{batch_id, pointers[], transfer_engine_addr, gc_ttl_ms}` where `pointers[i]` is the holder-side virtual address of the staged data.
5. Reader: `client_->BatchGetOffloadObject(transfer_engine_addr, keys, pointers, slices)` (`client_service.cpp:3005`) -> `transfer_submitter_->submit_batch_get_offload_object` (`transfer_task.cpp:1049-1087`) -> opens the holder's TransferEngine segment once, emits one RDMA READ per slice into the reader's buffer.
6. Reader: `release_offload_buffer(holder_endpoint, batch_id)` fire-and-forget (`real_client.cpp:5752`); holder reclaims via `ClientBufferGCThreadFunc` after `client_buffer_gc_ttl_ms` if the RPC is lost.

### 5. Promotion-on-hit (async, best-effort)

Triggered by the master in step 1 when only LOCAL_DISK replicas exist (`master_service.cpp:3331-3433`):

- Gates:
  - Frequency: `CountMinSketch` must reach `promotion_admission_threshold_` (default 2).
  - Watermark: global DRAM usage ratio must be below `eviction_high_watermark_ratio_`.
  - Dedup: skip if a `PromotionTask` already exists or a MEMORY replica has appeared.
  - Cap: `promotion_in_flight_` must be below `promotion_queue_limit_` (default 50000).
- Enqueues a `PromotionTask` on the holder's `LocalDiskSegment::promotion_objects` map.
- Holder's `FileStorage::Heartbeat` thread (`file_storage.cpp:600+`) pulls tasks:
  1. `PromotionObjectHeartbeat` RPC to master — returns up to `promotion_max_per_heartbeat_` (default 1) tasks.
  2. `PromotionAllocStart` RPC — master allocates a new MEMORY replica in `PROCESSING` status via `allocation_strategy_->Allocate`, returns `PromotionAllocStartResponse{memory_descriptor}`.
  3. Holder reads SSD -> staging buffer.
  4. `PromotionWrite` — RDMA write from staging into the new MEMORY replica.
  5. `NotifyPromotionSuccess` — master flips the replica to `COMPLETE`, decrements source LOCAL_DISK replica refcnt, erases the `PromotionTask`.
  6. On failure past `PromotionAllocStart`, `NotifyPromotionFailure` lets the master reclaim the staged buffer and in-flight slot promptly.
- The reader's `Get` **does not wait** for promotion — it still reads from LOCAL_DISK. Subsequent reads see the MEMORY replica once `NotifyPromotionSuccess` commits.

### 6. Cleanup (no `GetEnd` RPC)

There is no `GetEnd` / `GetRelease` RPC in Mooncake. Cleanup is implicit / distributed:

- **Lease**: client checks `query_result.IsLeaseExpired()` after the transfer (`client_service.cpp:1108, 1153, 1430`); if expired, returns `LEASE_EXPIRED`. The master-side lease handles eviction safety — no client-side release RPC.
- **Hot cache refs**: `hot_cache_->ReleaseHotKey(key)` after transfer completes (`client_service.cpp:1086`).
- **LOCAL_DISK staged buffer**: fire-and-forget `release_offload_buffer` + holder `ClientBufferGCThreadFunc` reclaims after TTL.
- **Promotion task**: cleaned by `NotifyPromotionSuccess` / `NotifyPromotionFailure`, or by the master-side reaper on TTL expiry.

## Batch optimizations

- **`BatchQuery`** -> single `BatchGetReplicaList` RPC (server-side loop) (`client_service.cpp:1025`).
- **`BatchGetWhenPreferSameNode`** (`client_service.cpp:1169-1284`): groups ops by `transport_endpoint_`, uses `transfer_submitter_->submit_batch` to coalesce slices into one TransferEngine `BatchID` per endpoint.
- **`submit_batch_get_offload_object`** (`transfer_task.cpp:1049-1087`): opens the holder segment once for many keys/slices.
- **`ProcessSlicesAsync`**: populates the local hot cache post-read (gated by `CountMinSketch` frequency admission).
- All transfer strategies are asynchronous with worker pools (`MemcpyWorkerPool`, `SpdkNofWorkerPool`, `FilereadWorkerPool`); `TransferFuture::get()` blocks until completion.

## TL;DR

```
Client::Get(key, slices)
  |
  |--> Query(key) --> RPC GetReplicaList(key) --> Master
  |                                                    |
  |                                        (replicas, lease_ttl) <--+
  |                                                    |
  |                                        (optional: enqueue promotion)
  |
  |--> FindFirstCompleteReplica / SelectBestReplica
  |--> (optional) RedirectToHotCache  --> local memcpy (done)
  |
  |--> TransferRead(replica, slices) --> TransferSubmitter::submit
        |
        |--> MEMORY:      local memcpy  OR  one-sided RDMA READ (no holder RPC)
        |--> NOF_SSD:     SPDK NVMe-oF READ (no holder RPC)
        |--> DISK:        shared-filesystem file read (no holder RPC)
        |--> LOCAL_DISK:  holder RPC -> staged CPU buffer -> RDMA READ
        |                 (or XDS SSD->NPU direct path if reader == holder)
        |
  |--> future.get()
  |--> ReleaseHotKey (if cache used)
  |--> ProcessSlicesAsync (optional, populate hot cache)
  |--> IsLeaseExpired check -> return
```

No `GetEnd` RPC. Cleanup via lease expiry, fire-and-forget `release_offload_buffer`, and async promotion callbacks.

## Key file references

| Purpose | File | Lines |
|---|---|---|
| `Client::Get` entry | `mooncake-store/src/client_service.cpp` | 931, 1062, 1122 |
| `Client::Query` / `BatchQuery` | `mooncake-store/src/client_service.cpp` | 1003, 1021 |
| `Client::TransferRead` / `TransferData` | `mooncake-store/src/client_service.cpp` | 3448, 3391 |
| `FindFirstCompleteReplica` | `mooncake-store/src/client_service.cpp` | 3832 |
| `GetPreferredReplica` | `mooncake-store/src/client_service.cpp` | 3847 |
| `BatchGetOffloadObject` (reader side) | `mooncake-store/src/client_service.cpp` | 3005 |
| `SelectBestReplica` / LOCAL_DISK paths | `mooncake-store/src/real_client.cpp` | 293, 2543, 4370, 5586 |
| Holder-side `batch_get_offload_object` | `mooncake-store/src/real_client.cpp` | 5547 |
| `MasterService::GetReplicaList` | `mooncake-store/src/master_service.cpp` | 1308-1375 |
| `TryPushPromotionQueue` | `mooncake-store/src/master_service.cpp` | 3331-3433 |
| Promotion RPCs | `mooncake-store/src/master_service.cpp` | 3435-3630 |
| `TransferSubmitter::submit` + strategies | `mooncake-store/src/transfer_task.cpp` | 950-1315 |
| `FileStorage::BatchGet` / `BatchLoad` | `mooncake-store/src/file_storage.cpp` | 341, 854 |
| `Replica::Descriptor` | `mooncake-store/include/replica.h` | 467-569 |
| `GetReplicaListResponse` | `mooncake-store/include/rpc_types.h` | 32-42 |
| `AllocatedBuffer::Descriptor` | `mooncake-store/include/allocator.h` | 77-83 |

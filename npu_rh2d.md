# Mooncake Ascend NPU RH2D Implementation

This note traces how Mooncake transfers KV cache from host memory on host A to
an Ascend device buffer, for example device B1, on host B. In Mooncake terms this
is a `WRITE` request whose `source` is a local host pointer on A and whose
`target_offset` is a remote device virtual address published by B.

The relevant implementation is `AscendDirectTransport`, not the older HCCL
`USE_ASCEND` transport and not the `USE_ASCEND_HETEROGENEOUS` RDMA wrapper. The
repo documentation describes Ascend Direct as the CANN ADXL based transport for
Host-to-Device, Device-to-Host, and Device-to-Device transfers, built when
`USE_ASCEND_DIRECT` is enabled (`docs/source/design/transfer-engine/ascend_direct_transport.md:5-9`).

## Short Answer

Mooncake does not implement RH2D as "RDMA writes into NPU memory" in its own
RDMA layer. For Ascend NPU RH2D it delegates the cross-host copy to CANN ADXL:

1. Host B starts an `AscendDirectTransport` instance on device B1 or in
   multi-device agent mode, publishes an `ascend` segment, and registers the B1
   KV-cache device buffer as `adxl::MEM_DEVICE`.
2. Host A registers its local KV-cache host buffer as `adxl::MEM_HOST`.
3. Host A submits a Mooncake `TransferRequest` with `opcode = WRITE`,
   `source = host_A_addr`, `target_id = host_B_segment_id`,
   `target_offset = device_B1_addr`, and `length = bytes`.
4. `MultiTransport` chooses the `ascend` transport from the remote segment
   protocol.
5. `AscendDirectTransport` converts the request to a `Slice`, groups it by
   target segment, chooses a local ADXL engine/context, resolves the remote ADXL
   engine endpoint for host B/device B1, then calls
   `AdxlEngine::TransferSync` or `TransferAsync`.
6. The ADXL operation descriptor contains only `local_addr`, `remote_addr`, and
   `len`; memory type and access details come from prior ADXL memory
   registration on both hosts.

For the A host -> B1 device case, the data direction is determined by Mooncake's
`WRITE` opcode. `WRITE` means "write local memory to remote memory"; if the local
memory is host and the remote registered memory is NPU memory, the effective
transfer is RH2D.

## Public Request Shape

The public transfer shape is generic across transports:

```cpp
struct TransferRequest {
    enum OpCode { READ, WRITE };

    OpCode opcode;
    void *source;
    SegmentID target_id;
    uint64_t target_offset;
    size_t length;
    int advise_retry_cnt = 0;
};
```

Source: `mooncake-transfer-engine/include/transport/transport.h:58-67`.

For KV cache from host A to device B1:

```cpp
TransferRequest req;
req.opcode = TransferRequest::WRITE;
req.source = host_a_kv_addr;          // local host memory on A
req.target_id = segment_id_of_host_b; // opened from host B segment name
req.target_offset = device_b1_kv_va;  // remote NPU VA published by B
req.length = kv_bytes;
```

The example program follows this exact shape: the target registers buffers, the
initiator opens the target segment, reads `segment_desc->buffers[*].addr` as the
remote base address, and submits `WRITE` or `READ` requests using that address as
`target_offset` (`mooncake-transfer-engine/example/transfer_engine_ascend_direct_perf.cpp:129-251`,
`280-350`).

## Build-Time Transport Selection

`MultiTransport::installTransport("ascend", ...)` constructs different classes
depending on compile flags. With `USE_ASCEND_DIRECT`, `"ascend"` maps to
`AscendDirectTransport` (`mooncake-transfer-engine/src/multi_transport.cpp:272-301`).

At submission time, `MultiTransport::selectTransport()` looks up the remote
segment descriptor by `target_id`, uses `target_segment_desc->protocol`, and then
fetches that protocol from `transport_map_`
(`mooncake-transfer-engine/src/multi_transport.cpp:394-415`). Therefore the B
side must publish a segment with `protocol = "ascend"` for the direct Ascend
path.

The separate `USE_ASCEND_HETEROGENEOUS` block rewrites remote `rdma` segments to
local `"ascend"` on the initiator (`mooncake-transfer-engine/src/multi_transport.cpp:401-408`).
That is a different feature: it stages NPU device source memory through host
DRAM and then uses regular RDMA. It is not the direct ADXL RH2D path described
here.

## Host B Publishes Device B1

During `AscendDirectTransport::install()`, Mooncake:

1. Calls the base `Transport::install`.
2. Allocates and publishes the local segment descriptor.
3. Creates the transfer executor.
4. Starts either the default dispatcher or the per-engine RoCE dispatcher.

Implementation: `mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/ascend_direct_transport.cpp:80-127`.

The segment publication happens in `allocateLocalSegmentID()`:

- `desc->name = local_server_name_`
- `desc->protocol = "ascend"`
- ADXL endpoint names are pushed into `desc->rank_info.endpoints`
- the descriptor is inserted as `LOCAL_SEGMENT_ID`

Source: `mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/ascend_direct_transport.cpp:145-212`.

The ADXL endpoint name is `host_ip:port`, generated by `GenAdxlEngineName()`
(`mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/utils.cpp:68-72`).
Ports are chosen from a per-physical-device range:
`base_port + physical_dev_id * 100` through
`base_port + (physical_dev_id + 1) * 100`
(`mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/utils.cpp:75-87`).

There are two modes for B1 selection:

- Normal mode: the process current device determines the single published ADXL
  engine. `allocateLocalSegmentID()` calls `aclrtGetDevice()` and
  `aclrtGetCurrentContext()`, then publishes one endpoint for that device
  (`ascend_direct_transport.cpp:200-208`). In this mode, to target B1, the B
  process must have selected device 1 before `TransferEngine::init()`. The docs
  explicitly require setting the device before initialization
  (`docs/source/design/transfer-engine/ascend_direct_transport.md:72-79`).

- Dummy-real/agent mode: `globalConfig().ascend_agent_mode` is true, and
  `ContextManager` must already have initialized all device contexts. The
  transport publishes one endpoint per managed device
  (`ascend_direct_transport.cpp:151-199`). In RoCE mode, the executor resolves
  the target endpoint by the same engine index as the local slice
  (`transfer_executor_base.cpp:500-509`).

The `ContextManager` initializes all visible ACL devices, records logic to
physical mappings, and stores one context per logic device
(`mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/context_manager.cpp:35-111`).

## Memory Registration

Memory registration has two layers:

1. Mooncake metadata records the buffer address, length, and location string.
2. ADXL registers the memory as host or device memory and returns an internal
   ADXL memory handle retained by the executor.

`AscendDirectTransport::registerLocalMemory()` determines ADXL memory type:

- `location.starts_with("cpu")` -> `adxl::MEM_HOST`
- `location.starts_with("npu")` -> `adxl::MEM_DEVICE`
- `location == "*"` -> ask ACL via `aclrtPointerGetAttributes()` and infer host
  or device

It first adds the buffer to metadata, then calls
`transfer_executor_->registerMem(...)`; if ADXL registration fails, metadata is
rolled back (`mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/ascend_direct_transport.cpp:310-370`).

On host A, the source KV-cache host buffer must be registered as `cpu:*` or via
wildcard detection to become `adxl::MEM_HOST`. On host B, the destination B1
KV-cache buffer must be registered as `npu:1` or via wildcard detection to become
`adxl::MEM_DEVICE`.

`TransferExecutorBase::registerMem()` then calls `AdxlEngine::RegisterMem()` on
the chosen local ADXL engine context. If buffer-pool mode is enabled, host memory
registration is skipped because the ADXL buffer pool is used for host staging.
Otherwise, it registers the memory to either all engines or the current engine,
depending on RoCE/dummy-real/store-memory conditions
(`mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/transfer_executor_base.cpp:381-459`).

The important point is that Mooncake metadata does not carry RDMA rkeys or ADXL
handles for Ascend Direct. It publishes addresses, lengths, protocol, and ADXL
engine endpoints; ADXL owns the memory registration handles and transfer
execution.

## Submission Path

`AscendDirectTransport::submitTransfer()` validates batch capacity, resolves the
current local engine id, creates a `Slice` for each request, and enqueues slices
to the dispatcher (`ascend_direct_transport.cpp:215-250`).

`submitTransferTask()` does the same when called through `MultiTransport`
(`ascend_direct_transport.cpp:253-279`). The slice stores:

- `source_addr = request.source`
- `length = request.length`
- `opcode = request.opcode`
- `target_id = request.target_id`
- `ascend_direct.dest_addr = request.target_offset`
- `ascend_direct.engine_id = current_engine_id`

This is initialized in `InitializeSlice()`
(`ascend_direct_transport.cpp:36-49`).

The default dispatcher groups slices by target segment and runs each group in an
Ascend worker thread. Before processing, it sets the ACL context matching the
slice's `engine_id`, then calls `TransferExecutorBase::processSliceList()`
(`mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/slice_dispatcher.cpp:64-98`).

In dummy-real + RoCE mode, `RoceDummyRealSliceDispatcher` groups by
`(engine_idx, target_id)` and runs one worker thread per engine
(`slice_dispatcher.cpp:106-150`). This avoids switching all traffic through one
engine when the real client serves multiple device-specific dummy clients.

## Remote ADXL Transfer

`TransferExecutorBase::processSliceList()` is the core transfer decision point:

1. Pick `local_engine_idx`. In dummy-real mode this is the slice engine id;
   otherwise it is 0.
2. Resolve local ADXL engine name from local metadata.
3. Map Mooncake opcode to ADXL opcode: `WRITE` -> `adxl::WRITE`, `READ` ->
   `adxl::READ`.
4. Fetch the target segment descriptor by `target_id`.
5. Resolve the target ADXL engine name from the target segment endpoints.
6. If target endpoint equals local endpoint and fabric memory is not enabled,
   use the local ACL copy path.
7. Otherwise execute an ADXL transfer, retrying once with refreshed metadata on
   retryable failures.

Source: `mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/transfer_executor_base.cpp:516-601`.

For host A -> device B1, host A and B1 are on different hosts, so
`target_adxl_engine_name != local_engine_name`. The local-copy branch is not
taken. Execution goes to `execute(...)`.

The synchronous executor builds ADXL operation descriptors:

```cpp
op_desc.local_addr = reinterpret_cast<uintptr_t>(slice->source_addr);
op_desc.remote_addr = reinterpret_cast<uintptr_t>(slice->ascend_direct.dest_addr);
op_desc.len = slice->length;
engine->TransferSync(target_adxl_engine_name.c_str(), operation, op_descs,
                     params_.transfer_timeout);
```

Source: `mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/sync_transfer_executor.cpp:46-91`.

The asynchronous executor builds the same descriptors but calls
`TransferAsync(...)`, stores the returned handle into every slice, and lets a
query thread poll ADXL status (`mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/async_transfer_executor.cpp:69-143`).

Therefore RH2D is not represented by a distinct Mooncake opcode. It is the
combination:

- `WRITE`
- local registered memory type `MEM_HOST`
- remote registered memory type `MEM_DEVICE`
- `remote_addr` pointing at B1's KV-cache device VA

## Local Copy Is Only for Same Endpoint

If `target_adxl_engine_name == local_engine_name` and fabric memory is disabled,
Mooncake bypasses ADXL remote transfer and uses `LocalCopyEngine`
(`transfer_executor_base.cpp:567-577`).

`LocalCopyEngine` asks ACL for source and destination pointer attributes, derives
the ACL memcpy kind, and chooses:

- `aclrtMemcpy` for host-to-host or default copies
- `aclrtMemcpyAsync` for device-to-device copies
- `aclrtMemcpyBatch` first for host-device/device-host copies, with fallback to
  async copy if batch copy is unsupported

Source: `mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/local_copy_engine.cpp:60-230`.

This local branch is important for interpreting tests, but it is not the
cross-host host A -> device B1 path.

## Fabric Memory and Buffer Pool

The Ascend Direct docs list two knobs that affect host-memory behavior:

- `ASCEND_BUFFER_POOL`: enables ADXL intermediate buffer-pool mode. The executor
  parses it and sets `adxl.BufferPool`; async transfer is rejected in buffer-pool
  mode (`transfer_executor_base.cpp:105-115`, `179-190`).
- `ASCEND_ENABLE_USE_FABRIC_MEM`: enables ADXL fabric memory mode. The executor
  passes `EnableUseFabricMem=1` to ADXL (`transfer_executor_base.cpp:192-195`).

The documentation says fabric memory mode allows direct access to remote host
memory on supported A3 platforms
(`docs/source/design/transfer-engine/ascend_direct_transport.md:49-63`,
`97-103`). In code, fabric memory also disables the same-endpoint local-copy
bypass, allowing ADXL to handle even local endpoint transfers
(`transfer_executor_base.cpp:567-580`).

For the plain cross-host A-host to B1-device case, these knobs do not change the
Mooncake request shape. They change how ADXL handles host memory internally.

## What "B1" Means Operationally

Mooncake's request does not contain a separate "remote device id" field. It
contains only `target_id` and `target_offset`. Device selection is implicit in
the remote segment and registered destination pointer:

- In normal one-engine-per-process mode, the B process must select B1 before
  `init()`, register B1 memory, and publish that segment. The initiator opens
  that B process segment and uses the B1 buffer address as `target_offset`.

- In dummy-real/agent mode, the real client manages multiple contexts and
  publishes multiple endpoints. The current code maps target endpoint by engine
  index in dummy-real + RoCE mode. A dummy client carries the physical device id
  through IPC setup so the real client can set the matching context for shared
  memory mapping (`mooncake-store/src/dummy_client.cpp:395-405`,
  `mooncake-store/src/real_client.cpp:1885-1930`).

Because there is no explicit `target_device_id` in `TransferRequest`, correctness
depends on the B-side registration: `target_offset` must be the VA of the
registered B1 KV-cache device buffer, and the target segment endpoint(s) must
correspond to the process or agent that owns B1.

## End-to-End Sequence

For host A DRAM KV cache to host B device B1:

1. On B, set current device to B1, initialize Mooncake Transfer Engine with
   Ascend Direct, and install/publish protocol `ascend`.
2. On B, allocate KV-cache memory on B1 and register it as `npu:1` or `*`.
   `registerLocalMemory()` records the buffer in metadata and registers it with
   ADXL as `MEM_DEVICE`.
3. On A, set the current device/context required by Ascend Direct, initialize
   Mooncake Transfer Engine, and install/publish protocol `ascend`.
4. On A, register the host KV-cache source buffer as `cpu:0` or `*`.
   `registerLocalMemory()` records it locally and registers it with ADXL as
   `MEM_HOST`.
5. On A, open B's segment name to get `target_id`, fetch B's segment descriptor,
   and use B's published buffer address as `target_offset`.
6. On A, submit a `WRITE` request. `MultiTransport` selects
   `AscendDirectTransport` because B's segment protocol is `ascend`.
7. The dispatcher groups the request into a slice batch and calls
   `processSliceList()`.
8. The executor resolves B1's ADXL endpoint from B's segment descriptor and calls
   ADXL `TransferSync` or `TransferAsync` with local host address, remote B1
   device address, and length.
9. On ADXL success, Mooncake marks all slices successful; batch status becomes
   `COMPLETED`. On failure, the executor refreshes metadata once for retryable
   failures, then marks slices failed if the retry still fails.

## Important Caveats

- The destination buffer address is trusted. Mooncake does not validate from the
  request alone that `target_offset` belongs to B1; validation/registration is
  delegated to the B-side metadata entry and ADXL registered memory.
- In normal mode, one process publishes one Ascend endpoint. To target B1, run or
  initialize that endpoint on B1.
- Device memory alignment still matters for HCCS; the docs call out 2 MB page
  alignment for registered device memory
  (`docs/source/design/transfer-engine/ascend_direct_transport.md:72-79`).
- `ASCEND_USE_ASYNC_TRANSFER` changes completion mechanics but not the address
  mapping or RH2D semantics.
- `USE_ASCEND_HETEROGENEOUS` is not the same mechanism. That path handles
  Ascend NPU source memory by copying device to host and then delegating to RDMA;
  it is useful for Ascend-to-non-Ascend heterogeneous write scenarios, not the
  direct host-A to device-B1 ADXL RH2D path.

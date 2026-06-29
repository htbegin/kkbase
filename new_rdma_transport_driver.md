# What a New RDMA Transport Driver Must Implement to Support NVMe over RDMA

## Scope

This document analyzes the NVMe over RDMA **consumer** (initiator + target) to
derive the complete set of `ib_device_ops` operations, WR opcodes, MR types,
device capability flags, and other requirements that a **new RDMA HCA driver**
in `drivers/infiniband/` must implement.  The analysis covers the **kernel ULP
(Upper Layer Protocol)** path only; userspace uverbs support is out of scope.

Reference files:

| File | Role |
|------|------|
| `drivers/nvme/host/rdma.c` | NVMe/RDMA host (initiator) — 2392 lines |
| `drivers/nvme/target/rdma.c` | NVMe/RDMA target — 2100 lines |
| `include/rdma/ib_verbs.h` | `struct ib_device_ops` definition |

---

## 1. Core Data-Path Operations (mandatory, fast-path)

These are the operations that every NVMe I/O touches.  They must be correct and
performant.

### 1.1 `ib_device_ops` function pointers

| ops callback | Invoked via | NVMe consumer context |
|---|---|---|
| `post_send` | `ib_post_send()` → `qp->device->ops.post_send()` (inline in `ib_verbs.h:3863`) | Host: `nvme_rdma_post_send()`, `nvme_rdma_inv_rkey()`. Target: `nvmet_rdma_queue_response()`, `nvmet_rdma_write_data_done()` |
| `post_recv` | `ib_post_recv()` → `qp->device->ops.post_recv()` (inline in `ib_verbs.h:3880`) | Host: `nvme_rdma_post_recv()`. Target: `nvmet_rdma_post_recv()` |
| `poll_cq` | `ib_process_cq_direct()` → `__ib_process_cq()` → `ops.poll_cq()` | Host: `nvme_rdma_poll()` (poll queues). Also invoked by softirq framework for `IB_POLL_SOFTIRQ` CQs. |
| `req_notify_cq` | `ib_req_notify_cq()` | CQ arming for interrupt-driven queues. The IB core invokes this implicitly for `IB_POLL_SOFTIRQ` CQs. |
| `drain_sq` | `ib_drain_sq()` → falls back to `poll_cq` if not implemented | Host + Target: `ib_drain_qp()` drains both SQ and RQ during queue teardown. |
| `drain_rq` | `ib_drain_rq()` → falls back to `poll_cq` if not implemented | Host + Target: `ib_drain_qp()` drains both SQ and RQ. |

### 1.2 Work Request opcodes that `post_send` must handle

| Opcode | NVMe Host usage | NVMe Target usage | Required? |
|--------|----------------|-------------------|-----------|
| `IB_WR_SEND` | Transmit NVMe command (SQE) to target. Always signaled (`IB_SEND_SIGNALED`). | Return NVMe completion (CQE) to host. Always signaled. | **Yes** |
| `IB_WR_SEND_WITH_INV` | Not used. | SEND CQE + invalidate remote key. Used when the host sets `NVME_SGL_FMT_INVALIDATE` in the SGL descriptor — which it does for all FRWR-based I/O, regardless of READ vs WRITE direction. | **Yes** |
| `IB_WR_RDMA_READ` | Not used by host directly. | Pull data from host memory for host WRITE commands. | **Yes** |
| `IB_WR_RDMA_WRITE` | Not used by host directly. | Push data to host memory for host READ commands. | **Yes** |
| `IB_WR_REG_MR` | Fast-register an MR for data buffers, chained before SEND. | Not used by target directly (but used by `rdma_rw_ctx` infra). | **Yes** (requires `IB_DEVICE_MEM_MGT_EXTENSIONS`) |
| `IB_WR_REG_MR_INTEGRITY` | Register integrity MR for T10-PI. Optional (depends on PI config). | Used by `rdma_rw_ctx_signature_init` for PI. | Conditional (PI support) |
| `IB_WR_LOCAL_INV` | Fallback: invalidate rkey locally when the target did not use `SEND_WITH_INV` (e.g., global-rkey path or no INVALIDATE flag in SGL). Posted from `nvme_rdma_process_nvme_rsp()` when `!(wc->wc_flags & IB_WC_WITH_INVALIDATE)` but `req->mr` is present. | Not used. | **Yes** |

### 1.3 Rkey invalidation: who decides and when

The host sets the `NVME_SGL_FMT_INVALIDATE` bit in the NVMe command's keyed SGL
descriptor to request remote invalidation.  The decision is **not** about READ vs
WRITE direction — it is about the memory registration strategy:

| Host SGL method | Sets INVALIDATE? | Invalidation mechanism |
|-----------------|-----------------|----------------------|
| `map_sg_fr()` (multi-page FRWR) | **Yes, always** (`rdma.c:1334`, no direction check) | Target uses `SEND_WITH_INV`; host falls back to `LOCAL_INV` if target didn't |
| `map_sg_single()` (single seg + `unsafe_global_rkey`) | No | None — the global rkey is a permanent, device-wide constant |
| `map_sg_pi()` (T10-PI integrity) | No | None — the integrity MR is pool-managed and recycled differently |
| `map_sg_inline()` | N/A (data in SEND capsule, no SGL) | None — no MR was registered |

The host-side `nvme_rdma_process_nvme_rsp()` (`rdma.c:1695`) handles the result:

```c
if (wc->wc_flags & IB_WC_WITH_INVALIDATE)
    // SEND_WITH_INV was used — rkey already invalidated, verify it matches
else if (req->mr)
    nvme_rdma_inv_rkey(...);  // fallback LOCAL_INV
// else: no MR (inline or zero-data), nothing to invalidate
```

### 1.4 Work Request chain semantics

The NVMe host chains REG_MR and SEND WRs together into a single `ib_post_send`
call.  The driver must:

- Process linked WRs via `wr->next`.
- Stop at the first WR that fails and report it in `*bad_send_wr`.
- Not fail the entire chain if an earlier WR succeeded and only a later one
  fails (the IB spec guarantees earlier WRs in the chain are still posted).

### 1.4 Completion Queue creation flags

| Flag | NVMe Host usage | NVMe Target usage |
|------|----------------|-------------------|
| `IB_POLL_DIRECT` | `nvme_rdma_create_cq()` for poll queues (IO queues with `NVME_POLL` flag). `ib_process_cq_direct()` polls the CQ directly in the NVMe poll handler. | Not used by target. |
| `IB_POLL_SOFTIRQ` | `nvme_rdma_create_cq()` via `ib_cq_pool_get()` for non-poll (interrupt-driven) queues. The IB core polls in softirq context and invokes the CQ completion callback. | `ib_cq_pool_get()` with `IB_POLL_SOFTIRQ` for all target queues. |

The driver must support both CQ modes.

---

## 2. Resource Management Operations (mandatory)

### 2.1 `ib_device_ops` function pointers

| ops callback | Invoked via | NVMe consumer context |
|---|---|---|
| `alloc_pd` | `ib_alloc_pd()` | Host: `nvme_rdma_find_get_device()`. Target: `nvmet_rdma_find_get_device()` |
| `dealloc_pd` | `ib_dealloc_pd()` | Host: `nvme_rdma_free_dev()`. Target: `nvmet_rdma_free_dev()` |
| `create_qp` | `rdma_create_qp()` (rdma_cm path — see §7) | Both: create QP during queue setup |
| `destroy_qp` | `rdma_destroy_qp()` | Both: teardown each queue |
| `modify_qp` | `rdma_connect()` / `rdma_accept()` (rdma_cm drives QP state transitions: INIT→RTR→RTS) | Both: connection establishment and teardown |
| `create_cq` | `ib_alloc_cq()` / `ib_cq_pool_get()` | Both: one or two CQs per queue (send CQ + recv CQ) |
| `destroy_cq` | `ib_free_cq()` / `ib_cq_pool_put()` | Both: queue teardown |
| `create_srq` | `ib_create_srq()` | Target only: `nvmet_rdma_init_srq()` — one SRQ shared across all connections to a device |
| `destroy_srq` | `ib_destroy_srq()` | Target only: `nvmet_rdma_destroy_srqs()` |
| `post_srq_recv` | `ib_post_srq_recv()` (iff SRQ is used) | Target only: post recv WRs to shared SRQ |

### 2.2 QP Type and Attributes

The NVMe/RDMA consumer uses **only `IB_QPT_RC`** (Reliable Connection):

```
Host (rdma.c:272):  init_attr.qp_type = IB_QPT_RC
Target (rdma.c:1289): qp_attr.qp_type = IB_QPT_RC
```

Required QP attributes (minimums driven by NVMe limits):

| Attribute | Host value | Target value | Driver requirement |
|-----------|-----------|-------------|--------------------|
| `qp_type` | `IB_QPT_RC` | `IB_QPT_RC` | Must support Reliable Connection |
| `sq_sig_type` | `IB_SIGNAL_REQ_WR` | `IB_SIGNAL_REQ_WR` | Signal only WRs with `IB_SEND_SIGNALED` flag set |
| `send_cq` / `recv_cq` | Same CQ | Same CQ | Single CQ shared by both send and recv completions |
| `max_send_wr` | `3 * queue_size + 1` | `send_queue_size + 1` | Host needs 3× (REG_MR + SEND + LOCAL_INV per op). At minimum ~3073 for 1024-deep queue. |
| `max_recv_wr` | `queue_size + 1` | `recv_queue_size + 1` | One per queue slot plus spare |
| `max_send_sge` | `1 + num_inline_segments` | `max(attrs.max_sge_rd, attrs.max_send_sge)` | At least 2 (cmd + 1 inline SGE). Recommend 4+. |
| `max_recv_sge` | 1 | `1 + inline_page_count` | Host: 1. Target: at least 1 + number of inline data pages. |
| `max_rdma_ctxs` | Not set | `send_queue_size * rdma_rw_mr_factor()` | At least 1 per queue. Target uses `rdma_rw_mr_factor()` to compute; typically 4. |
| `srq` | `NULL` (not used) | `nsrq->srq` (optional) | Target can use SRQ for recv scalability. |
| `create_flags` | `IB_QP_CREATE_INTEGRITY_EN` (if PI) | `IB_QP_CREATE_INTEGRITY_EN` (if PI) | Only if PI is enabled. |
| `event_handler` | `nvme_rdma_qp_event` | `nvmet_rdma_qp_event` | Called for QP async events (`IB_EVENT_QP_LAST_WQE_REACHED`, `IB_EVENT_QP_FATAL`, etc.). |

---

## 3. Memory Registration Operations (mandatory)

### 3.1 `ib_device_ops` function pointers

| ops callback | Invoked via | NVMe consumer context |
|---|---|---|
| `alloc_mr` | `ib_alloc_mr()` (indirectly via `ib_mr_pool_init` → `ib_mr_pool_get` pool refill path) | Host: create MRs for fast registration of data buffers. |
| `alloc_mr_integrity` | `ib_mr_pool_init()` with `IB_MR_TYPE_INTEGRITY` | Conditional: only if PI is enabled. |
| `dereg_mr` | `ib_dereg_mr()` (via `ib_mr_pool_destroy`) | Both: MR pool teardown. |
| `map_mr_sg` | `ib_map_mr_sg()` | Host: `nvme_rdma_map_sg_fr()` — map scatterlist pages into an MR for fast registration. Must be aligned to `PAGE_SIZE`. |
| `map_mr_sg_pi` | `ib_map_mr_sg_pi()` | Host: `nvme_rdma_map_sg_pi()` — map data + metadata scatterlists into an integrity MR. |
| `check_mr_status` | `ib_check_mr_status()` | Both: check T10-PI signature status after I/O completion. |
| `get_dma_mr` | `ib_get_dma_mr()` | Not directly called by NVMe/RDMA, but required for a functional DMA MR (lkey). |

### 3.2 MR types required

| MR Type | Used by | Usage |
|---------|---------|-------|
| `IB_MR_TYPE_MEM_REG` | Host (rdma_mrs pool) + rdma_rw infra | Fast-registration MRs. The driver must support `IB_WR_REG_MR` against these. |
| `IB_MR_TYPE_INTEGRITY` | Host (sig_mrs pool) + rdma_rw infra | T10-PI integrity MRs. The driver must support `IB_WR_REG_MR_INTEGRITY` against these. |

### 3.3 MR access flags used

```
Host FRWR: IB_ACCESS_LOCAL_WRITE | IB_ACCESS_REMOTE_READ | IB_ACCESS_REMOTE_WRITE
  (rdma.c:1326-1328)

rdma_rw infra:
  REG_MR for RDMA_READ:  IB_ACCESS_LOCAL_WRITE | IB_ACCESS_REMOTE_WRITE
  REG_MR for RDMA_WRITE: IB_ACCESS_LOCAL_WRITE
```

---

## 4. DMA Operations (mandatory)

These are the standard Linux DMA API (`ib_dma_*` wrappers in `ib_verbs.h`).
They delegate to `struct ib_device.dma_device`'s DMA ops.  The driver must set
`ib_device.dma_device` to a valid `struct device` capable of DMA mapping.

| Operation | NVMe consumer context |
|-----------|----------------------|
| `ib_dma_map_single` / `ib_dma_unmap_single` | Map SQE buffer (host), NVMe cmd/receive buffer (target). |
| `ib_dma_map_sg` / `ib_dma_unmap_sg` | Map data scatter-gather lists (host). |
| `ib_dma_map_page` / `ib_dma_unmap_page` | Map inline data pages (target). |
| `ib_dma_mapping_error` | Check DMA mapping success after every map call. |
| `ib_dma_sync_single_for_cpu` / `ib_dma_sync_single_for_device` | Synchronise DMA buffers before/after CPU access (host SQE, target cmd/rsp buffers). |

### Required DMA directions

The NVMe consumer uses **all four** DMA directions:

- `DMA_TO_DEVICE`: host SQE send, target response send.
- `DMA_FROM_DEVICE`: host CQE receive, target command receive.
- `DMA_BIDIRECTIONAL`: used by target for command buffers (`nvmet_rdma_alloc_cmd`).

The driver's DMA device must support all of these.

---

## 5. Device Capability Flags (mandatory)

### 5.1 `device_cap_flags`

These flags must be set in `ib_device.attrs.device_cap_flags`:

| Flag | Why NVMe/RDMA needs it |
|------|------------------------|
| `IB_DEVICE_MEM_MGT_EXTENSIONS` | **Hard requirement.** The NVMe host checks this at `rdma.c:390-395`. Without it, NVMe/RDMA init fails: `pr_err("Memory registrations not supported.\n")`. Enables `IB_WR_REG_MR` (fast registration). |
| `IB_DEVICE_RC_RNR_NAK_GEN` | Reliable Connection's RNR NAK generation. Required for correct RC transport semantics. |

### 5.2 `kernel_cap_flags`

These flags go in `ib_device.attrs.kernel_cap_flags`:

| Flag | Required for | Why |
|------|-------------|-----|
| `IBK_LOCAL_DMA_LKEY` | Strongly recommended | Automatically provides `pd->local_dma_lkey`. Without it, the driver must supply a local DMA lkey via `ib_get_dma_mr()` or equivalent. Every NVMe SGE references this lkey. |
| `IBK_INTEGRITY_HANDOVER` | PI support only | Checked by host at `rdma.c:794` and target at `target/rdma.c:1229`. Enables `IB_WR_REG_MR_INTEGRITY` and `IB_QP_CREATE_INTEGRITY_EN`. |

### 5.3 Device attributes that NVMe queries

| Attribute | Used by | Purpose |
|-----------|---------|---------|
| `attrs.max_fast_reg_page_list_len` | Host: `rdma.c:457` | Determines how many pages can be registered in a single `IB_WR_REG_MR`. Limits max I/O size per request. |
| `attrs.max_pi_fast_reg_page_list_len` | Host: `rdma.c:455` | Same for PI MRs. Used when PI is configured. |
| `attrs.max_send_sge` | Both | Limits inline segment count. Host: `dev->num_inline_segments = max(attrs.max_send_sge, attrs.max_sge_rd) - 1`. Target: `qp_attr.cap.max_send_sge = max(attrs.max_sge_rd, attrs.max_send_sge)`. |
| `attrs.max_sge_rd` | Both | Max SGEs for RDMA READ/WRITE. |
| `attrs.max_recv_sge` | Both | Max SGEs per receive WR. |
| `attrs.max_qp_wr` | Both | Max WRs per QP (send + recv). |
| `attrs.max_cqe` | Both | Max CQEs per CQ. |
| `attrs.max_mr_size` | Both | Max MR size. |
| `attrs.page_size_cap` | Both | Supported MR page sizes. |
| `attrs.max_qp_rd_atom` | Host: `rdma.c:1834` | Max outstanding RDMA READ & atomic ops per QP (set as `responder_resources` in CM params). |
| `attrs.max_qp_init_rd_atom` | Target: `rdma.c:1558` | Max incoming RDMA READ & atomic ops (set as `initiator_depth` in CM params). |
| `attrs.max_srq_wr` / `attrs.max_srq` | Target: `rdma.c:1145` | SRQ size. If either is 0, SRQs are disabled. |
| `num_comp_vectors` | Both | Used to spread CQs across interrupt vectors (`ibdev->num_comp_vectors`). |
| `node_guid` | Both | Used for device identity and matching. |

---

## 6. Connection Management

The NVMe/RDMA consumer uses the **RDMA CM** (`rdma_cm`).  While the CM calls
do not directly invoke `ib_device_ops`, the driver must:

### 6.1 Support `rdma_cm` functionality

| rdma_cm call | NVMe Host | NVMe Target | Notes |
|---|---|---|---|
| `rdma_create_id(RDMA_PS_TCP, IB_QPT_RC)` | Yes | Yes | Must work with `RDMA_PS_TCP` (IP-based) and `IB_QPT_RC`. |
| `rdma_bind_addr()` | No | Yes (target listening port) | Target binds to an IP address. |
| `rdma_listen()` | No | Yes (backlog 128) | Target starts listening. |
| `rdma_resolve_addr()` | Yes | No | Host resolves target address. |
| `rdma_resolve_route()` | Yes | No | Host resolves route. |
| `rdma_connect()` | Yes | No | Host initiates connection. |
| `rdma_accept()` | No | Yes | Target accepts connection. |
| `rdma_reject()` | No | Yes | Target rejects connection. |
| `rdma_disconnect()` | Both | Both | Active-side disconnect. |
| `rdma_set_service_type()` | Yes (host sets TOS) | No | Set IP TOS. |
| `rdma_set_afonly()` | No | Yes (v4/v6 dual-stack) | Allow dual-stack binding. |
| `rdma_notify()` | No | Yes (notify CM of `IB_EVENT_COMM_EST`) | Target QP event handler. |
| `rdma_destroy_id()` | Both | Both | Teardown CM ID. |

### 6.2 What `rdma_cm` needs from the `ib_device`

`rdma_cm` uses these `ib_device_ops` internally:

| ops callback | rdma_cm usage |
|---|---|
| `create_qp` | `rdma_create_qp()` → `ib_create_qp()` |
| `modify_qp` | QP state transitions (INIT → RTR → RTS during connect/accept, RTS → ERROR → RESET during disconnect) |
| `destroy_qp` | `rdma_destroy_qp()` → `ib_destroy_qp()` |
| `query_gid` | GID resolution for IP-to-IB address mapping |
| `get_link_layer` | Determine IB vs RoCE link layer |
| `get_netdev` | RoCE: find netdev for IP resolution |
| `add_gid` / `del_gid` | RoCE only: GID table management |

### 6.3 RoCE vs InfiniBand

The NVMe/RDMA consumer works over both InfiniBand and RoCE.  For RoCE:

- `ib_device_ops.get_link_layer` must return `IB_LINK_LAYER_ETHERNET`.
- `ib_device_ops.get_netdev` must return the associated net device.
- GID add/del callbacks must be implemented if using the standard `roce_gid_table`.

---

## 7. `rdma_rw` (RDMA READ/WRITE) Support

The target-side NVMe/RDMA driver uses the kernel `rdma_rw` infrastructure
(`drivers/infiniband/core/rw.c`) to perform RDMA READ and RDMA WRITE operations.
This module has its own requirements:

### 7.1 MR pool infrastructure

`rdma_rw_init_mrs()` (`rw.c:690`) calls:

- `ib_mr_pool_init(qp, &qp->rdma_mrs, nr_mrs, IB_MR_TYPE_MEM_REG, max_num_sg)`
- `ib_mr_pool_init(qp, &qp->sig_mrs, nr_sig_mrs, IB_MR_TYPE_INTEGRITY, ...)` (PI)

So `alloc_mr` / `dereg_mr` for both `IB_MR_TYPE_MEM_REG` and `IB_MR_TYPE_INTEGRITY` are required.

### 7.2 opcodes generated by rdma_rw

The `rdma_rw` module generates these WR opcodes in `ib_post_send` chains:

| Opcode | When generated |
|--------|---------------|
| `IB_WR_REG_MR` (or `IB_WR_REG_MR_INTEGRITY`) | Before each RDMA READ/WRITE, to register the local data buffer MR. |
| `IB_WR_RDMA_READ` | `rdma_rw_ctx_post()` for data-in (host → target). |
| `IB_WR_RDMA_WRITE` | `rdma_rw_ctx_post()` for data-out (target → host). |
| `IB_WR_LOCAL_INV` | After RDMA READ, to invalidate the remotely-accessible MR. |

The `rdma_rw_ctx_wrs()` returns a chain that may contain:
```
REG_MR → RDMA_READ → LOCAL_INV     (for reads from remote)
REG_MR → RDMA_WRITE                 (for writes to remote)
```

The HCA driver's `post_send` must handle these chains correctly.

### 7.3 rdma_rw_mr_factor

`rdma_rw_mr_factor()` (`rw.c`) determines how many MRs (READ/WRITE contexts)
are needed per QP.  The NVMe target uses this to size `qp_attr.cap.max_rdma_ctxs`.
The driver must report `attrs.max_mr_size` accurately for this calculation.

---

## 8. Error Handling

### 8.1 Work Completion statuses that NVMe handles

| WC status | NVMe Host action | NVMe Target action |
|-----------|-----------------|-------------------|
| `IB_WC_SUCCESS` | Process CQE, complete request. | Process command, send response. |
| `IB_WC_WR_FLUSH_ERR` | Error recovery (controller reset). | Queue disconnect. |
| `IB_WC_LOC_QP_OP_ERR` | Error recovery. | Queue disconnect. |
| `IB_WC_LOC_PROT_ERR` | Error recovery. | Queue disconnect. |
| `IB_WC_LOC_LEN_ERR` | Error recovery. | Queue disconnect. |
| `IB_WC_RETRY_EXC_ERR` | Error recovery. | Queue disconnect. |
| `IB_WC_RNR_RETRY_EXC_ERR` | Error recovery. | Queue disconnect. |

The driver must report correct WC statuses for these conditions.

### 8.2 QP Drain

`ib_drain_qp()` is used by both host and target during queue teardown. It calls:

- `ib_drain_sq()` → `drain_sq` ops: block until all send WRs complete.
- `ib_drain_rq()` → `drain_rq` ops: block until all recv WRs complete (or post dummy recvs to drain).

The driver must implement both `drain_sq` and `drain_rq`.

---

## 9. Asynchronous Events

### 9.1 QP events that NVMe handles

| Event | NVMe action |
|-------|-------------|
| `IB_EVENT_QP_LAST_WQE_REACHED` | Target: `nvmet_rdma_qp_event()` calls `rdma_notify()` with `IB_EVENT_COMM_EST` for CM notification. |
| `IB_EVENT_QP_FATAL` | Logs error. |
| `IB_EVENT_QP_REQ_ERR` | Logs error. |
| `IB_EVENT_QP_ACCESS_ERR` | Logs error. |
| `IB_EVENT_COMM_EST` | Neither side subscribes directly; the target handles this via the QP event path. |

The driver must deliver QP events via `ib_dispatch_event()`.

### 9.2 Device events

| Event | NVMe action |
|-------|-------------|
| `IB_EVENT_DEVICE_FATAL` | The `ib_client.remove` callback is invoked, which unregisters all controllers using the device. |

---

## 10. Module Registration

The driver must work with:

- **`ib_register_device()`** — register the HCA with the IB core, making it visible
  to the NVMe/RDMA host and target `ib_client` instances.
- **`ib_unregister_device()`** — unregister on module exit.
- **`ib_register_client()` / `ib_unregister_client()`** — the NVMe/RDMA drivers
  register as IB clients to get device add/remove notifications.

---

## 11. Not Required (Out of Scope for NVMe/RDMA)

These `ib_device_ops` operations and features are **not used** by NVMe/RDMA:

- `create_ah` / `modify_ah` / `query_ah` / `destroy_ah` (Address Handles — UD only)
- `attach_mcast` / `detach_mcast` (Multicast)
- `alloc_xrcd` / `dealloc_xrcd` (XRC domains)
- `create_flow` / `destroy_flow` (Flow steering)
- `create_wq` / `destroy_wq` / `modify_wq` (Work Queues — userspace only)
- `create_rwq_ind_table` / `destroy_rwq_ind_table`
- `alloc_mw` / `dealloc_mw` (Memory Windows)
- `process_mad` (MAD — management datagrams)
- `alloc_dm` / `dealloc_dm` / `reg_dm_mr` (Device Memory)
- `create_counters` / `destroy_counters` / `read_counters`
- `counter_bind_qp` / `counter_unbind_qp` / `counter_dealloc`
- `reg_user_mr` / `reg_user_mr_dmabuf` / `rereg_user_mr` (userspace only)
- `alloc_ucontext` / `dealloc_ucontext` / `mmap` / `mmap_free` (userspace only)
- `alloc_rdma_netdev` / `rdma_netdev_get_params` (IPoIB only)
- iWARP CM callbacks (`iw_add_ref`, `iw_rem_ref`, `iw_get_qp`, `iw_connect`, etc.)
- `IB_DEVICE_UD_IP_CSUM`, `IB_DEVICE_RAW_IP_CSUM`, `IB_DEVICE_XRC`, etc.

---

## 12. Summary Checklist

### Mandatory `ib_device_ops` callbacks

```
  ✅ alloc_pd
  ✅ dealloc_pd
  ✅ create_qp          (IB_QPT_RC only)
  ✅ modify_qp          (INIT→RTR→RTS, ERROR→RESET)
  ✅ destroy_qp
  ✅ create_cq          (IB_POLL_DIRECT + IB_POLL_SOFTIRQ)
  ✅ destroy_cq
  ✅ post_send          (IB_WR_SEND, IB_WR_SEND_WITH_INV, IB_WR_RDMA_READ,
                         IB_WR_RDMA_WRITE, IB_WR_REG_MR,
                         IB_WR_REG_MR_INTEGRITY, IB_WR_LOCAL_INV)
  ✅ post_recv
  ✅ poll_cq
  ✅ req_notify_cq
  ✅ drain_sq
  ✅ drain_rq
  ✅ alloc_mr           (IB_MR_TYPE_MEM_REG)
  ✅ dereg_mr
  ✅ map_mr_sg          (PAGE_SIZE alignment)
  ✅ check_mr_status
  ✅ get_dma_mr
  ✅ query_device
  ✅ query_port
  ✅ get_port_immutable
  ✅ get_link_layer
  ✅ query_gid          (IB link layer)
  ✅ get_netdev          (RoCE link layer)
  ✅ add_gid / del_gid   (RoCE only)
```

### Conditionally required (T10-PI / Protection Information)

```
  ⬜ alloc_mr_integrity  (IB_MR_TYPE_INTEGRITY)
  ⬜ map_mr_sg_pi
```

### Required for target-side SRQ (recommended for scalability)

```
  ✅ create_srq
  ✅ destroy_srq
  ✅ post_srq_recv
```

### Mandatory device capability flags

```
  ✅ IB_DEVICE_MEM_MGT_EXTENSIONS
  ✅ IB_DEVICE_RC_RNR_NAK_GEN
```

### Required WR opcodes in post_send

```
  ✅ IB_WR_SEND             (always signaled: IB_SEND_SIGNALED)
  ✅ IB_WR_SEND_WITH_INV
  ✅ IB_WR_RDMA_READ
  ✅ IB_WR_RDMA_WRITE
  ✅ IB_WR_REG_MR
  ✅ IB_WR_LOCAL_INV
  ⬜  IB_WR_REG_MR_INTEGRITY (PI support, optional)
```

### Required MR types

```
  ✅ IB_MR_TYPE_MEM_REG
  ⬜  IB_MR_TYPE_INTEGRITY    (PI support, optional)
```

### Required QP type

```
  ✅ IB_QPT_RC              (Reliable Connection)
```

### CQ creation modes

```
  ✅ IB_POLL_DIRECT          (for NVMe poll queues)
  ✅ IB_POLL_SOFTIRQ         (for interrupt-driven queues)
```

### Required DMA directions

```
  ✅ DMA_TO_DEVICE
  ✅ DMA_FROM_DEVICE
  ✅ DMA_BIDIRECTIONAL
```

---

## 13. WR Chain Flow During NVMe I/O

### Host WRITE (host writes data to target)

```
Host post_send chain:
  REG_MR  →  SEND (NVMe cmd SQE)
                │
                v
          Target recv completion (the SEND)
                │
          Target rdma_rw_ctx_post:
                REG_MR  →  RDMA_READ (pull data from host)  →  LOCAL_INV
                                                                   │
                                                                   v
                                                          Target post_send:
                                                          SEND_WITH_INV (NVMe CQE)
                                                                │
                                                                v
                                                          Host recv completion
```

### Host READ (host reads data from target)

For FRWR-based READs (the common multi-page case), the host sets
`NVME_SGL_FMT_INVALIDATE` and the target responds with `SEND_WITH_INV`.  For the
single-segment global-rkey path, the target sends a plain `SEND`.

```
Host post_send chain:
  REG_MR  →  SEND (NVMe cmd SQE)
                │
                v
          Target recv completion (the SEND)
                │
          Target executes backend, then rdma_rw_ctx_post:
                REG_MR  →  RDMA_WRITE (push data to host)
                                │
                                v
                          Target post_send:
                          SEND or SEND_WITH_INV (NVMe CQE)
                                │
                                v
                          Host recv completion
```

---

## 14. Data Flow Between NVMe Consumer and HCA Driver

```
nvme_rdma_queue_rq() / nvmet_rdma_execute_command()
       │
       v
ib_post_send(qp, wr_chain, &bad_wr)        ──→  ops->post_send(qp, wr_chain, &bad_wr)
       │                                                  │
       v                                                  v
[completion callback via CQ]                    [HCA processes WRs, generates CQEs]
ib_process_cq_direct() / ib_poll_cq()          ──→  ops->poll_cq(cq, num, wc[])
       │
       v
nvme_rdma_send_done / nvme_rdma_recv_done / nvme_rdma_memreg_done / ...
```

# NPU HBM Allocation: `torch.zeros(size, dtype, device="npu:0")`

## Allocation Flow

```
torch.zeros(size, dtype, device="npu:0")
  |  internally calls torch.empty() + zero-fill
  v
NPUNativeFunctions::empty()                                  [torch_npu/csrc/aten/common/TensorFactories.cpp:182]
  |  computes size_bytes = nelements * dtype.itemsize()
  |  gets allocator = c10_npu::NPUCachingAllocator::get()
  v
NpuCachingAllocator::allocate(size_bytes)                    [torch_npu/csrc/core/npu/NPUCachingAllocator.cpp:3890]
  |  if PYTORCH_NO_NPU_MEMORY_CACHING=1:
  |    AclrtMallocAlign32(devPtr, size+AddPadSize, ACL_MEM_MALLOC_HUGE_FIRST)   -- direct driver alloc
  |  else (caching mode):
  v
DeviceCachingAllocator::malloc(device, size, stream)         [torch_npu/csrc/core/npu/NPUCachingAllocator.cpp:1203]
  |  round_size(orig_size)           -- round up request
  |  get_pool(size)                  -- small or large pool
  |  get_free_block()                -- best-fit search in cache
  |    if found -> reuse cached block
  |    if not found -> alloc_block()
  v
alloc_block()                                                [torch_npu/csrc/core/npu/NPUCachingAllocator.cpp:2810]
  |  expandable_segments=True:
  |    AclrtReserveMemAddress + AclrtMallocPhysical + AclrtMapMem
  |  expandable_segments=False (default):
  v
AclrtMallocAlign32(ptr, alloc_size, ACL_MEM_MALLOC_HUGE_FIRST)   [torch_npu/csrc/core/npu/interface/AclInterface.cpp:660]
  |  CANN driver allocates HBM with 32-byte alignment
  v
Block split + return allocated block
```

## Allocation Timing

**Immediate, not lazy.** When `torch.zeros()` is called, `NpuCachingAllocator::allocate()` runs immediately. If no cached block is available, `AclrtMallocAlign32` is called immediately. There is no deferred/lazy allocation mechanism.

The "caching" aspect means freed blocks are reused rather than returned to the driver, but the initial allocation is immediate.

## Granularity

### Request Size Rounding (`round_size`, NPUCachingAllocator.cpp:2193)

1. `AddPadSize()` is added first:
   - **32 bytes** on older CANN/Ascend
   - **0 bytes** on Ascend950+ with CANN >= 9.1.0
2. Minimum: **512 bytes** (`kMinBlockSize`)
3. Default: multiples of **512 bytes**: `512 * ceil(N / 512)`
4. Optional power-of-2 subdivision rounding via `roundup_power2_divisions` config

### Segment Allocation Size (`get_allocation_size`, NPUCachingAllocator.cpp:2650)

| Requested size range        | Segment size allocated from driver |
|-----------------------------|-------------------------------------|
| <= 1 MiB (small pool)      | **2 MiB** (`kSmallBuffer`)         |
| 1 MiB < size < 10 MiB      | **20 MiB** (`kLargeBuffer`, configurable via `large_segment_size_mb`) |
| >= 10 MiB (large pool)     | Rounded to **2 MiB** multiples     |
| 1G-page mode (`page_size:1g`) | Rounded to **1 GiB** multiples  |

### Pool Selection

| Requested size | Pool |
|---------------|------|
| <= 1 MiB | small_blocks |
| > 1 MiB | large_blocks |

### Block Splitting (`should_split`)

- Small pool / expandable segments: split if remainder >= 512 bytes
- Large pool: split if block < `max_split_size` and remainder > 1 MiB

### Key Constants

| Parameter                    | Value                         | Source                          |
|------------------------------|-------------------------------|---------------------------------|
| Minimum block size           | 512 bytes                     | `kMinBlockSize`                 |
| Padding size                 | 0 or 32 bytes                 | `AddPadSize()`                  |
| Small/large pool threshold   | 1 MiB                         | `kSmallSize`                    |
| Small pool segment size      | 2 MiB                         | `kSmallBuffer`                  |
| Large pool segment size      | 20 MiB (default)              | `kLargeBuffer`                  |
| Large alloc rounding         | 2 MiB                         | `kRoundLarge`                   |
| 1G-page segment size         | 1 GiB                         | `kExtraLargeBuffer`             |
| Address alignment            | 16 KB (configurable 0-16 KB)  | `kAlignRoundLarge`              |
| Driver-level alignment       | 32 bytes                      | `AclrtMallocAlign32`            |

## CANN Driver Allocation Policies

- `ACL_MEM_MALLOC_HUGE_FIRST` -- default, prefers 2 MiB huge pages
- `ACL_MEM_MALLOC_HUGE_ONLY` -- used for workspace allocations
- `ACL_MEM_MALLOC_HUGE1G_ONLY` -- when `page_size:1g` is configured

## Expandable Segments

**Default: `false`** (`AllocatorConfig.h:352`)

### How It Reduces Fragmentation

Without expandable segments, each allocation that can't fit in a cached block triggers a separate `AclrtMallocAlign32` -- a fixed-size, non-extendable segment. When sizes grow slightly, every segment gets partially filled, leaving unusable slivers at the end that can't be coalesced because they're in separate fixed segments.

With `expandable_segments:True`:

1. **One virtual segment per stream** instead of many fixed segments. Reserves huge virtual address space (~1.125x total HBM) via `AclrtReserveMemAddress`, but maps only needed physical pages via `AclrtMallocPhysical` + `AclrtMapMem`.
2. New allocations **append physical pages to the same virtual segment** -- no new fixed segment needed. Allocations tile contiguously into one large address range.
3. On OOM, **unmap physical pages from free blocks** (`AclrtUnmapMem` + `AclrtFreePhysical`), returning them to the driver. Freed pages can be remapped at any address in the segment, filling gaps.
4. Freed blocks can **coalesce across what would have been segment boundaries** because all blocks live in one contiguous address range per stream.

The fragmentation reduction is about coalescing: in fixed-segment mode, freed blocks can only be reused within their original segment. In expandable mode, all blocks share one address range, so freed blocks can merge across segment boundaries, and unmapped physical pages are fully returned to the driver.

### Pitfalls (Why Not Default)

| Pitfall | Detail |
|---------|--------|
| **Slower initial allocation** | Every map/unmap requires `AclrtMallocPhysical` + `AclrtMapMem`, which involves synchronous NPU operations. Cost scales with physical handle count: 10 separate 2 MiB pages ~ 10x slower than one 20 MiB allocation |
| **No IPC / cross-process sharing** | Tensors in expandable segments cannot be shared between processes (e.g. multiprocess DataLoader). Must temporarily disable for IPC tensors |
| **No standard peer access** | `aclrtDeviceEnablePeerAccess` doesn't work for `AclrtMapMem` memory; requires manual mapping via `HcclCommSetMemoryRangeFace` |
| **Incompatible with other configs** | Cannot coexist with `max_split_size_mb` or `garbage_collection_threshold` |
| **Platform/driver dependency** | Requires `AclrtReserveMemAddress` support; silently falls back to `False` on older CANN/driver |
| **Virtual address space pressure** | Each expandable segment reserves ~1.125x total HBM in VA space. HCCL zero-copy mode restricts this to 2G (small pool) / 10G (large pool per stream) |

For vllm-ascend (long-running, large tensors, single-process), `expandable_segments:True` is strongly recommended since fragmentation is the real enemy and allocation latency is negligible. PyTorch defaults to `False` because it must work for all use cases (short scripts, multiprocess DataLoaders, multi-device, older hardware).

## Configuration

All config via `PYTORCH_NPU_ALLOC_CONF` environment variable:

```
PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
PYTORCH_NPU_ALLOC_CONF="page_size:1g"
PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:50"
PYTORCH_NPU_ALLOC_CONF="large_segment_size_mb:20"
PYTORCH_NPU_ALLOC_CONF="roundup_power2_divisions:[64:8,256:4,1024:4,>:1]"
PYTORCH_NPU_ALLOC_CONF="per_process_memory_fraction:0.8,throw_on_npumalloc_oom:True"
```

Or bypass caching entirely: `PYTORCH_NO_NPU_MEMORY_CACHING=1`

## Key Source Files

| File | Path | Role |
|------|------|------|
| NPUCachingAllocator.cpp | `torch_npu/csrc/core/npu/NPUCachingAllocator.cpp` | Core allocator implementation (~4220 lines) |
| NPUCachingAllocator.h | `torch_npu/csrc/core/npu/NPUCachingAllocator.h` | Header: NPUAllocator, Block/BlockPool/ExpandableSegment |
| NPUAllocatorConfig.h | `torch_npu/csrc/core/npu/NPUAllocatorConfig.h` | Config constants |
| NPUAllocatorConfig.cpp | `torch_npu/csrc/core/npu/NPUAllocatorConfig.cpp` | PYTORCH_NPU_ALLOC_CONF parsing |
| AclInterface.cpp | `torch_npu/csrc/core/npu/interface/AclInterface.cpp` | CANN ACL wrappers (AclrtMallocAlign32, etc.) |
| TensorFactories.cpp | `torch_npu/csrc/aten/common/TensorFactories.cpp` | NPUNativeFunctions::empty() |
| NPUStorageImpl.cpp | `torch_npu/csrc/core/NPUStorageImpl.cpp` | make_npu_storage_impl |
| memory.py | `torch_npu/npu/memory.py` | Python-level API |

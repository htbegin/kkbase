# DeepSeek V4 Flash KV-cache file format for Atlas A3

Status: proposed v1, 2026-09-07. This is a format and execution design;
no codec, connector integration, or NPU validation is implemented here.

Use an immutable `.d4kv` file containing **aligned native-byte extents** for
large cache ranges and **packed fragment extents** for small or unaligned
ranges. Both are read through NDS. Native extents can land directly in their
final HBM pages; packed extents land in registered staging HBM and are then
scattered by D2D. Each fragment identifies a logical cache page and a byte
range, never a saved device address or physical allocator block ID.

“Ascend V3” is interpreted as Atlas A3, matching this directory's notes.
The initial profile is BF16 main/SWA cache, INT8 index keys, FP16 index scales,
FP32 compressor state, scheduler block size 32. Other dtypes/block sizes need
their own explicit layout profile; A5 must not be treated as this profile.

## 1. Source-backed constraints

Local sources inspected:

- vLLM `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`.
- vLLM-Ascend `55ebfc47cc62efee3d679e44dfaa8d338c38a003`.
- XDS main checkout `8bd8c1f`.
- [Cache registrations](deepseek_v4_registered_kv_cache_specs.md),
  [allocator configuration](kv_cache_config.md), and
  [attention execution](AscendDeepseekSparseAttention.md).

For block size 32, distinguish live bytes from physical HBM page stride:

| Component | Layers | Slots/page | Live bytes/full page | HBM page stride | Default disk treatment |
|---|---:|---:|---:|---:|---|
| C4 compressed MLA | 21 | 32 compressed entries | 32,768 | 32,768 | Native |
| C128 compressed MLA | 20 | 32 compressed entries | 32,768 | 32,768 | Native |
| SWA | 43 main + optional MTP | 32 raw-token entries | 32,768 | 32,768 | Native full pages; pack partial pages |
| C4 index key + scale | 21 | 32 compressed entries | 4,096 + 64 | 4,160 | Packed |
| C4 main compressor state | 21 | 2 state slots | 16,384 | 32,768 | Pack live bytes only |
| C4 indexer compressor state | 21 | 2 state slots | 4,096 | 4,160 | Pack live bytes only |
| C128 main compressor state | 20 | 8 state slots | 32,768 | 32,768 | Native full pages; pack partial pages |

These values follow [DSV4_BLOCK_SIZES](../vllm-ascend/vllm_ascend/models/layer/attention/layer.py#L32),
[cache constructors](../vllm-ascend/vllm_ascend/models/deepseek_v4.py#L108), and
[`_adjust_kv_layout`](../vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L4313).
On A3 the indexer's first 4,096 bytes are keys, followed by 64 scale bytes;
both tensor views advance by 4,160 bytes per physical page. The state layouts
have trailing allocation padding. Export only initialized, required bytes.

The inferred six cache groups and 45 allocation descriptors with one MTP
layer are allocation details, not 45 independent serialized cache streams.
Multiple component views share backing storage. Register each backing storage
once, but serialize only pages owned by this request in each component's
group. Do not dump the entire allocation or assume one universal block table.

The current [NDS API](../xds/file_p2p/nds_api.h) requires sector-aligned
addresses/lengths/offsets (512 bytes), uses one contiguous file interval per
IOCB, and requires all registered IOVs in that IOCB to fit one registered
region. Its kernel [write target check](../xds/dev.c#L1373) rejects regular-file
P2P writes. This design therefore specifies a working regular-file write
path using pinned host staging; NDS filesystem writes are a separate feature.

## 2. Object identity and resumability

One v1 file is one self-contained **prefix snapshot for one semantic shard**.
It includes all required compressed history through a checkpoint and the
SWA/compressor state needed to resume that exact checkpoint. Pack fragments
across layers and component kinds within this snapshot. An external cache
index maps the prefix identity and semantic shard to the immutable file.

The identity includes model/weights revision, tokenizer and input identity,
RoPE/position configuration, adapter identity, cache dtype and quantization,
layout profile, shard semantics, and the exact processed-token boundary `T`.
`T` means tokens `[0,T)` have been processed; the next model input is at `T`.
Do not hardcode a prompt-length-minus-one convention into the file format.

The exporter must capture one consistent boundary across all components:

1. Persistent C4/C128 history, including matching C4 index keys and scales.
2. Live SWA pages and any partial-page validity at `T`.
3. Main/indexer compressor state, including overlap and unfinished compression
   work that the next step requires.
4. Compression counters, logical positions, and state-window/ring mapping
   needed by the pinned backend adapter to reconstruct runtime metadata.
5. Optional MTP cache at its own recorded valid boundary. If omitted, the
   consumer must disable or explicitly reconstruct MTP before using it.

State is tied to `T`; a state snapshot at `T2` cannot be used to resume `T1`.
An earlier prefix hit needs its own state checkpoint or explicit recomputation.
Do not equate a C4 state slot with one raw token, or derive all cache validity
from `floor(T / compression_ratio)`. The backend exporter must report the
actual committed entries and live state based on its slot mappings/counters.

DP replica IDs are provenance, not distinct semantic cache shards. TP/PP/DCP
topology is recorded, but cross-topology reuse requires the adapter to prove
that byte content and shard coverage are compatible. The per-layer head count
of one alone is insufficient proof. All required shard files must be present
before publishing a distributed snapshot hit.

V1 deliberately materializes a complete snapshot. Repeated checkpoints can
rewrite historical bytes. Shared immutable history chunks and cross-request
pack files are later extensions, not implicit v1 dependencies.

## 3. Physical layout

All numbers below are design defaults, not measured optimal settings.

```text
offset 0           4 KiB header
offset 4 KiB        UTF-8 JSON manifest
                   zero padding to 64-byte boundary
                   extent table: 64 bytes/entry
                   span table:   64 bytes/entry
                   zero padding to A-byte boundary
payload_offset     native extent 0: raw bytes, no inline header
                   ...
                   packed extent N: fragments + zero padding
                   ...
footer_offset      4 KiB commit footer
EOF
```

`A` is the file's payload alignment, a power of two from 4,096 bytes to 1 MiB.
Writer chooses it to satisfy the verified storage alignment requirements.
Every extent starts at a multiple of `A` and has a stored length divisible by
`A`. Metadata is read by the CPU and retained in a metadata cache. It never
occupies bytes that a direct read copies to final cache HBM.

Suggested defaults: `A=4096`, native extent limit 1 MiB, packed extent limit
1 MiB, direct-read threshold 32 KiB, packed-fragment start alignment 64 bytes.
The 32 KiB threshold permits one full A3 main page to use the direct path.
Queue depth and maximum in-flight bytes are runtime policies, not disk ABI.

Organize history by 4,096-raw-token stripes, then by layer and component.
This is a locality policy: 4,096 raw tokens correspond nominally to 32 C4
pages and one C128 page. Actual valid entries still come from the exporter.
Keep checkpoint-only SWA/state packs separate from historical index packs,
and keep nearby layers together for layerwise prefetch. Never require a full
1 MiB pack: flush at snapshot completion or an earlier writer scheduling
deadline, and round only the used tail up to `A`.

### Header and footer encoding

All fixed-width integers are unsigned little-endian. Byte arrays are literal
bytes. Reserved fields and padding are zero. Serialize fields explicitly;
never dump a compiler-native structure. Version 1.0 header offsets:

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 8 | Magic `D4KVNDS\0` |
| 8 | 2 | Major = 1 |
| 10 | 2 | Minor = 0 |
| 12 | 4 | Header bytes = 4096 |
| 16 | 8 | Required feature flags = 0 |
| 24 | 16 | File UUID, opaque bytes |
| 40 | 8 | Exact file bytes |
| 48 | 8 | Manifest offset = 4096 |
| 56 | 8 | Manifest bytes, without alignment padding |
| 64 | 8 | Extent table offset |
| 72 | 8 | Extent count |
| 80 | 8 | Span table offset |
| 88 | 8 | Span count |
| 96 | 8 | Payload offset |
| 104 | 8 | Footer offset |
| 112 | 4 | `A`, payload alignment |
| 116 | 4 | Extent entry bytes = 64 |
| 120 | 4 | Span entry bytes = 64 |
| 124 | 4 | Header CRC32C, calculated with this field zero |
| 128 | 32 | Metadata SHA-256 |
| 160 | 3936 | Reserved zero |

Metadata SHA-256 covers the exact interval `[4096,payload_offset)`, including
table and alignment padding. The header CRC covers all 4,096 header bytes.
No canonical JSON re-encoding is involved in checking the metadata digest.

The 4,096-byte footer contains, in order: magic `D4KVDONE` (8 bytes), file
UUID (16), exact file bytes (u64), metadata SHA-256 (32), header CRC32C (u32),
footer CRC32C (u32, zero while calculating), then 4,024 reserved zero bytes.
Require `footer_offset + 4096 == file_bytes == actual EOF`. A footer is a
completeness check; storage synchronization is still required for durability.

CRC32C here means reflected Castagnoli polynomial `0x82f63b78`, initial value
`0xffffffff`, final XOR `0xffffffff`. Payload CRCs detect accidental corruption;
they do not authenticate an untrusted producer.

### Extent table: 64 bytes per entry

The table index is the extent ID. Fields in wire order:

```text
u64 file_offset
u64 stored_bytes         # complete aligned transfer length
u64 used_bytes           # through end of last span; excludes final padding
u64 first_span           # index in global span table
u32 span_count
u16 kind                 # 1 = NATIVE, 2 = PACKED
u16 flags                # zero in v1
u32 payload_crc32c       # all stored_bytes, including zero padding
u8  reserved[20]
```

Extent file ranges are ascending, contiguous from `payload_offset` to the
footer, nonoverlapping, and at most 1 MiB in this initial profile. The span
table is grouped by extent; each extent owns exactly the indicated span slice.
`used_bytes <= stored_bytes`; all holes/tail bytes are initialized to zero.

`NATIVE` requires spans to cover all `stored_bytes` consecutively, with no
packing holes or file padding. Each span describes an exact byte range in a
native cache page. `PACKED` permits alignment gaps and a final padded tail;
only span bytes are copied to final HBM. No payload compression, dtype
conversion, or tensor transpose is performed in v1.

### Span table: 64 bytes per entry

One span maps a contiguous file payload range to bytes of one logical cache
page. Use several spans for a strided tensor or partial key/scale planes.

```text
u32 component_id
u32 extent_id
u64 logical_page         # backend group's logical page coordinate
u32 page_byte_offset     # offset in native page, including plane position
u32 byte_count           # positive; span never crosses a logical page
u64 extent_byte_offset   # source offset relative to this extent
u32 flags                # zero in v1
u32 span_crc32c          # exactly byte_count bytes; supports selective reads
u8  reserved[24]
```

Sort spans within an extent by `extent_byte_offset`. Native spans are normally
full pages ordered by logical page. Packed spans begin at 64-byte boundaries;
their lengths need not be multiples of 64. The `page_byte_offset` is exact,
even for a two-byte partial scale. Addresses, handles, and allocator page IDs
exist only in the runtime transfer plan.

### Manifest: required schema

JSON must be UTF-8, use unique object keys, and contain integer values for
integer fields. Parsers must preserve unsigned 64-bit precision. Unknown
major/minor versions, feature bits, or required layout profiles are rejected
by a v1.0 reader. Required top-level fields:

| Field | Content |
|---|---|
| `profile` | `dsv4-flash-a3-b32-bf16-v1` |
| `identity` | `model_revision`, `weights_sha256`, `tokenizer_sha256`, `input_sha256`, `adapter_sha256`, `position_config_sha256`, `cache_config_sha256`; digests are 64 lowercase hex characters |
| `checkpoint` | `processed_tokens` (= T), `position_base`, `snapshot_epoch`, `mtp_mode` (`absent` or `included`) |
| `shard` | `semantic_id`, `tp_size`, `tp_rank`, `pp_size`, `pp_rank`, `dcp_size`, `dcp_rank`, `dp_replica_provenance` |
| `producer` | vLLM/Ascend commits, CANN version, device type, exporter ABI ID |
| `components` | Array of component descriptors below; IDs unique within file |

An absent adapter has a documented sentinel identity (SHA-256 of empty bytes).
The input identity hashes an explicitly versioned serialization of token IDs
and any non-token inputs affecting the prefix; hashing text alone is insufficient.
Configuration hashes cover the exporter-defined serialized settings, with that
serialization version included in `cache_config_sha256`'s input. A cache index
must compare these identities rather than trusting the filename.

Each component descriptor contains:

```text
id: u32
layer_name: exact registered cache-owner name
kind: MLA_C4 | MLA_C128 | SWA | INDEX_C4 | STATE_C4 | INDEX_STATE_C4 | STATE_C128
group_key: stable exporter name for the logical block-table family
compression_ratio: 1 | 4 | 128       # state component uses owner's ratio
slots_per_page: u32
page_stride_bytes: u32
planes: [{name, dtype, byte_offset, row_bytes, rows, row_stride_bytes}]
valid_entry_intervals: [[begin,end), ...]  # JSON encodes each pair as [begin,end]
required_pages: [{logical_page, ranges: [[byte_begin,byte_end], ...]}]
resume: {abi, valid_boundary, state_position, compression_phase, window_origin,
         backend_state}
```

`planes` uses dtype names `bf16`, `fp32`, `int8`, `fp16` for this profile.
For example, INDEX_C4 has a key plane `(offset=0,row_bytes=128,rows=32,
row_stride=128)` and scale plane `(offset=4096,row_bytes=2,rows=32,row_stride=2)`.
STATE_C4 has FP32 rows `(offset=0,row_bytes=8192,rows=2,row_stride=8192)` in a
32,768-byte page. INDEX_STATE_C4 uses two 2,048-byte FP32 rows in a 4,160-byte
page. State coordinates and `backend_state` are versioned by the exporter ABI;
they cannot be guessed from the attention compression ratio.

`required_pages` is the exporter's independently computed resume coverage.
Span destination ranges must cover it exactly, without gaps or overlaps.
The importer also checks it against the supported adapter's expected live
coverage at `T`, so a self-consistent but incomplete manifest is rejected.
Partial index pages require both valid keys and their scales. Native page
padding is excluded unless a future profile explicitly gives it semantics.
If the adapter cannot express/restore a component's state, export is unsupported;
writing an empty opaque state object is not a valid resumable snapshot.

## 4. Building the write layout

The exporter first freezes the checkpoint mapping and pins all source pages.
It walks components and their request-owned logical pages to produce byte
ranges, using actual tensor strides/offsets and per-group slot mappings.

For each range:

1. Emit complete, live, naturally contiguous page bytes into NATIVE extents
   when a useful direct restore is possible. A normal 32 KiB main page qualifies.
2. Emit short ranges, partial pages, index pages, and live state without its
   padding into PACKED extents, aligned to 64 bytes inside each extent.
3. Preserve logical page identity even when disk packing joins different
   layers or physical source allocations. Do not join byte intervals across
   unowned allocator pages merely to create a large source I/O.
4. Bound each extent by 1 MiB; flush a smaller final extent at `A` granularity.
   Compute span/extent checksums and finalize CPU metadata after payload capture.

HBM gathering and disk placement are separate decisions: NATIVE extents may
also need gathering on save if their source pages are physically fragmented.
Their disk bytes still match the eventual per-page native restore layout.

Current regular-file write pipeline:

```text
compute completion at checkpoint T
    -> D2D gather source spans into zeroed, aligned staging HBM
    -> wait for gather completion
    -> one D2H per completed extent into pinned host memory
    -> wait for D2H completion
    -> aligned file pwrite, handling short writes
    -> final metadata/footer write, fsync, publication
```

Contiguous native source ranges can use D2H directly and skip the gather.
Two or more bounded staging slots permit gather, D2H, and disk writes to
overlap. Writer code must use the installed CANN version's pinned allocation
and completion contracts. Ordinary file writes are permitted for the final
metadata; an O_DIRECT payload FD additionally needs its verified host-buffer,
offset, and length alignments. Keep metadata/payload writes disjoint and avoid
overlapping buffered and direct I/O to the same file ranges.

If a future filesystem-safe NDS write API is available, replace the D2H +
pwrite stage with an NDS write from staging HBM without changing file bytes.
The current raw-block NDS write capability could support a separately designed
extent allocator, but it does not authorize writing filesystem physical blocks
behind the filesystem. Raw-device allocation/crash recovery is outside v1.

Source reuse is allowed after its capture copy completes; the captured snapshot
must remain immutable until written. Source pages that cannot be frozen need
copy-on-write or a capture barrier before model execution mutates them.

## 5. Read planner and D2D scatter

Read/validate CPU metadata first, check identity and resume compatibility, then
allocate and reserve destination pages in each runtime cache group. Build:

```text
(component_id, logical_page)
    -> {backing allocation, new physical block ID, page_base, ownership lease}

destination(span) = page_base + span.page_byte_offset
```

Resolve page bases through the component's actual runtime views. Shared
backing storage does not mean equal physical block IDs across cache groups.
Reject any destination overlap between simultaneously live components unless
the backend proves an intentional alias; this profile expects distinct owned
byte ranges. Register backing allocations and staging pools once, deduplicated
by actual storage identity. Keep all leases alive through transfer completion.

### Direct path

For a NATIVE extent, or an aligned subrange of it, bypass staging only when:

- Disk offset/length and every destination IOV meet the **runtime** storage
  and NDS requirements; payload alignment alone does not prove this.
- Every byte is valid payload for the reserved destinations, with identical
  source/target layout and no conversion, padding overwrite, or missing scale.
- The contiguous file interval maps in order to the supplied IOVs, and every
  IOV fits the same NDS-registered region.
- Transfer size meets the current direct threshold and API limits.

Selective transfers include complete spans so their stored CRCs can be checked.
If an API limit forces one span into several requests, assemble all its bytes
in the reserved destination before checking that span and publishing it.

Build an NDS IOCB with `NDS_IO_OP_PREAD`, `NDS_IO_F_REGISTERED_MEM`,
`host_pid=0`, and exact destination VAs. The library resolves the private
handle. Split requests at registration boundaries and retain the corresponding
file offset; a submit batch can contain IOCBs for several different allocations.
Submitting many IOCBs does not itself merge them into one storage request.

After direct I/O completes, verify every loaded span's CRC on the NPU before
publishing readiness. The digest-checked metadata contains those expected CRCs;
no gather copy is required just to verify native payloads. The metadata digest
detects corruption, not producer authenticity.

Several nonadjacent destination pages in one registration can form an IOV
list for contiguous native file bytes. Physical HBM adjacency is therefore an
optimization, not a correctness requirement. Adjacent destinations can merge
into larger IOVs. Validate every IOV, not only the first.

### Packed path, and fallback for unsuitable native destinations

```text
NDS pread(aligned extent or selected aligned envelope)
    -> registered staging HBM
    -> NDS completion checked by host
    -> verify CRCs on NPU
    -> D2D scatter exact spans into reserved final HBM pages
    -> copy completion event
    -> publish cache-ready dependency
```

For an envelope beginning at file offset `R`, the staging source of a span is
`staging_base + extent.file_offset + span.extent_byte_offset - R`.
The copied length is `span.byte_count`; never copy extent padding to final HBM.
Each envelope must stay within the initialized extent and be rounded to the
verified read alignment. Sort/coalesce overlapping envelopes and read each
once. For full-extent reads verify the extent CRC and used span CRCs; for
selective reads verify every requested span CRC. Metadata integrity protects
the recorded offsets and CRCs. CRC checking is included in the intended
pipeline and needs a device implementation to retain the CPU-bypass read path.

Use `aclrtMemcpyAsync(..., ACL_MEMCPY_DEVICE_TO_DEVICE, stream)` where address
alignment satisfies the installed CANN contract. The published
[CANN 8.0.0.alpha001 API](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha001/apiref/appdevgapi/aclcppdevg_03_0106.html)
requires 64-byte-aligned source/destination addresses and distinguishes enqueue
success from completion. That is a versioned reference, not validation of the
target host's installed CANN. Byte-unaligned destinations, such as partial
FP16-scale positions, require a validated gather/scatter kernel with exact
byte-range handling. Rounding a D2D write into neighboring live bytes is invalid.

A device kernel consuming a batch of `{src,dst,len}` descriptors is the
preferred optimization for many tiny fragments. It must handle byte tails and
non-overlapping destinations safely; no generic arbitrary-alignment ACL DMA
support is assumed. Staging is on the same NPU as final HBM; peer-device copies
are not required by this design.

Native extents whose new destinations are unsuitable use this same staging
path. A file's NATIVE label is a layout capability, not a promise that every
future destination will satisfy direct-I/O constraints.

NDS completion is not an ACL stream event. Reap and check it before enqueuing
dependent copies, with a backend-validated external-DMA-to-NPU visibility
handoff. Final cache readiness requires both direct I/O and scatter/checksum
work to complete, and all required components of a layer to be ready. On
failure, invalidate the load and drain accepted work before releasing pages.

## 6. Concrete packing examples

**Historical index pages.** At a checkpoint with 4,096 raw tokens and 1,024
committed C4 entries, one C4 layer has 32 full index pages:

```text
native HBM page: [4,096 B keys | 64 B scales], stride 4,160 B
pack: 32 x 4,160 = 133,120 B used
stored at A=4096: 135,168 B = 132 KiB
tail padding: 2,048 B
```

Each full page is one 4,160-byte span. One 132 KiB NDS read into staging is
followed by 32 exact D2D page copies, possibly one batched kernel. Independently
padding each page to 8 KiB would store 262,144 bytes. The useful fraction of
the pack is **98.48%**, with 2,048 bytes of
padding, versus **50.78%** for independent 8 KiB records. Metadata is excluded.
The main C4 cache for the same layer is 32 x 32 KiB = 1 MiB in one native
extent, potentially one NDS IOCB with 32 page IOVs in one registration.

**Checkpoint state fragments.** One full C4 main-state page and its full
indexer-state page contribute 16,384 + 4,096 = 20,480 bytes. Across 21 C4 layers,
one such page-pair per layer uses 430,080 bytes = 420 KiB, exactly 105 x 4 KiB.
Gather these 42 live spans into a pack and restore to the separate state pages.
Their allocation strides would occupy 775,488 bytes; disk need not preserve
the 345,408 bytes of allocation padding. This illustrates one page-pair per
layer, not a claim that one page-pair is the complete state at every checkpoint.
The exporter supplies the actual live-page count.

**Partial index page.** With `n` valid entries beginning at slot zero, save
`128*n` key bytes at destination offset zero and `2*n` scale bytes at destination
offset 4096 as separate spans. Pack their sources at 64-byte boundaries. A
partial range starting at slot `s` instead uses destination offsets `128*s`
and `4096 + 2*s`. The latter may require the scatter kernel. Do not write the
unused key area, unused scales, or adjacent allocator pages.

**Why large size alone is insufficient.** An index page at physical block `b`
starts at `base + 4160*b`. Even with a 4 KiB-aligned base, only every 64th page
start is 4 KiB aligned (every eighth is 512-byte aligned). A run of 64 complete
adjacent index pages is 266,240 bytes and can be aligned, but arbitrary block
tables rarely guarantee that run. V1's default index packing avoids depending
on it; a future/tuned writer may emit such proven-compatible native runs.

## 7. Publication, failures, and bounded resources

Write a new temporary file under the destination directory. Initialize every
payload byte, finish all transfers, write final header/tables/footer, then
`fsync(file)`, atomically rename to its immutable name, and `fsync(directory)`.
Publish the external cache-index entry last. Readers never consume temporary
files, and published files must not be truncated, hole-punched, or modified
while NDS reads can use their extent mappings. Garbage collection waits for
open reader leases. Preallocation alone is not initialized payload data.

A truncated file, bad version/CRC/digest, invalid range, missing component,
unsupported state ABI, or incompatible layout is a cache miss/error before
cache readiness. Check all count multiplications and offset additions for
overflow, bounds against actual file size, table ownership, destination bounds,
and exact required coverage. Place deployment limits on metadata size, span
count, and total snapshot size before allocating parser buffers.

On `nds_io_submit()` partial acceptance, track and reap the accepted prefix;
only retry unaccepted IOCBs. An NDS completion has success `res == 0`, not a
POSIX byte count. Host file writes, in contrast, need short-write handling.
Errors after some final pages are written leave the entire unpublished load
invalid. Do not expose a partially restored state.

Staging lifetime: NDS completion -> verification -> scatter completion ->
reuse. Writer staging lifetime: gather completion -> D2H completion -> reuse;
host staging waits for its file write. Shutdown drains both NDS and device
work before unregistering/freeing any referenced allocation.

Start with separate bounded read/write pools of 4 x 1 MiB HBM slots each, plus
4 x 1 MiB pinned host write slots. These are tunable budgets, not allocation
requirements on an uninspected host. Enforce independent byte/IOCB budgets
for direct requests: the current NDS `max_io_cnt` is a hint, not a complete
application backpressure mechanism. Never hold scarce staging while waiting
indefinitely for another staging slot needed to complete the same load.

## 8. Implementation boundary and validation plan

Implement four interfaces in order:

1. `export_snapshot(T)`: backend-specific logical pages, validity, native byte
   spans, resume metadata, and source leases. This is the main semantic work.
2. `.d4kv` encoder/decoder: exact tables, CRC/digest validation, bounded parser,
   and immutable regular-file publication.
3. NDS planner: registered allocation map, direct IOV construction, packed
   staging reads, accepted-prefix tracking, and device completion handoff.
4. Gather/scatter + checksum kernels and connector readiness integration.

Correctness tests must include native/packed byte-exact round trips, shuffled
destination block tables, shared backing allocations, key/scale partial pages,
C4 overlap state, C128 unfinished state, SWA wrap/eviction, optional MTP,
checkpoint boundaries around 4/32/128/4096 tokens, truncation/corruption,
alignment mismatch, partial submission, and injected I/O/copy failures.
Verify resumed next-step outputs against an uninterrupted run using the
backend's determinism/tolerance contract. Byte equality alone does not prove
that compressor state was captured at the right logical boundary.

Measure disk bytes and request count, staging occupancy, NDS latency, D2D
latency/bandwidth, checksum cost, direct fraction, read amplification, write
amplification, and end-to-end restore-to-ready time. Sweep 32/64/128 KiB direct
thresholds and 128 KiB/256 KiB/1 MiB packs under realistic block fragmentation.
Benchmark against per-component small I/O and an all-staging restore baseline.

This proposal is source-checked and its sizing arithmetic is locally checked.
The target host's CANN alignment, NDS DMA visibility, filesystem behavior, state
export/restore ABI, and performance remain to be validated on A3 hardware.

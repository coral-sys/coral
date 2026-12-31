//! The layout: devices, buffers, views, arguments and names of the two-GPU deployment.
//!
//! Devices. Two GPUs, devices 0 and 1 (ranks 0 and 1). Each buffer lives on one device, at a fixed
//! stripe of `b1_stripe()` bytes. A buffer is either shared by every step (weights, the rounded
//! table, the paged KV pool) or private to a step (the token, activations, the page-table row, the
//! AllReduce buffer, the status word): a private buffer's base moves with the step, so the two
//! decode steps (2 and 3) touch disjoint bytes of every private buffer
//! (`lemma_b1_stripes_disjoint`).
//!
//! Buffer ids. Kind `k` (`b1_kinds()` kinds) on rank `r` is `BufferId(2 * k + r)`, so `b.0 % 2` is
//! the rank and `b.0 / 2` the kind; every kind lives on its rank's GPU except `kind_next_host()`,
//! the host copy of the emitted token, which lives on the host thread that reads it (device 3).
//! Device memory map: kind `k`, slot `s` starts at byte `b1_kind_bytes() * k + b1_stripe() * s`
//! (slot 0 for a shared buffer; slot = step for a private one; `s < b1_slots()`).
//!
//! Elements. A data element is one BF16 cell of two bytes (`b1_codec_bf16()` from model.rs; layout
//! never decodes), so element `e` of a dense buffer is bytes `2e, 2e + 1`. Index words are 4-byte
//! little-endian (`WordKind::U32`). The status word is one 4-byte cell; zero means the item did not
//! overflow.
//!
//! Steps (Core's load-step rule). Step 0 loads the weights and builds the table; step 1 is the
//! shared prefix at position 0; steps 2 and 3 are one decode token per request at position 1.
//! Weights and the table are read at the load key `(-1, 0)` (`b1_t_load`).
//!
//! Positions and names. A step processes one token at position `pos` (`b1_pos`). The current step's
//! values are item key `(0, pos)`, and KV member `j` (position `j` of the step's request) is item
//! key `(0, j)`. `b1_names(s)` maps each position of the request to its step: step 1 names 0 -> 1;
//! step 2 names 0 -> 1 and 1 -> 2; step 3 names 0 -> 1 and 1 -> 3; every step also names the load
//! key `(-1, 0)` -> 0. So a binding's `item_index` is the parameter `pos` (`b1_t_cur`), a physical
//! argument, never lineage.
//!
//! Paged KV. Each device's KV pool (shared) has 16-byte pages: page 0 holds the shared prefix
//! (written by the prefill step 1 only), page 1 request 0's decode position, page 2 request 1's. A
//! step's page-table row (private) lists the page of each position: step 1 `[0]`, step 2 `[0, 1]`,
//! step 3 `[0, 2]`. The KV read view reads member `j` at page `PT[j]` (one word load per member,
//! the paged-KV form of the spec); the KV write view writes position `pos` at page `PT[pos]`.
//!
//! View shape. Every port and output view has points `(item, member, element)` (the contract
//! convention). The miniature runs one request per step, so the item bound is 1 and every launch
//! has one item.
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use crate::terms::{aff, dim, lin};
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
pub use crate::layout_pages::*;
use vstd::prelude::*;

verus! {

/// A page of the KV pool, by number.
// verus-lint: allow(newtypes-at-home): a place in this test crate's miniature KV pool; nothing outside the crate names it
pub struct PageNo(
    /// Its place in the pool, as the page table stores it.
    pub int,
);

/// A stripe of one buffer kind, by number: step `k`'s private stripe is slot `k`, a shared buffer's
/// is slot 0.
// verus-lint: allow(newtypes-at-home): a stripe of this test crate's miniature layout; nothing outside the crate names it
pub struct SlotNo(
    /// Its place among the kind's stripes.
    pub nat,
);

// ---------------------------------------------------------------- Devices, parameters, codec
pub open spec fn b1_dev(r: nat) -> DeviceId {
    DeviceId(r)
}

/// The reading host thread, device 3: the readback copies the emitted token there and the host unit
/// reads it.
pub open spec fn b1_host_dev() -> DeviceId {
    DeviceId(3)
}

/// The token's position in its request (the item index of the current step's values).
pub open spec fn b1_p_pos() -> ParamId {
    ParamId(0)
}

/// Every data view decodes BF16 (model.rs's codec).
pub open spec fn b1_codec_byte() -> CodecId {
    b1_codec_bf16()
}

/// The token position of a step: the load step (0) and the prefill step (1) are position 0; the
/// decode steps (2 and 3) are position 1.
pub open spec fn b1_pos(step: nat) -> int {
    if step <= 1 {
        0
    } else {
        1
    }
}

pub open spec fn b1_load_key() -> ItemKey {
    ItemKey { group: -1, index: 0 }
}

// ---------------------------------------------------------------- Buffers
pub open spec fn b1_stripe() -> nat {
    256
}

pub open spec fn b1_slots() -> nat {
    16
}

pub open spec fn b1_kind_bytes() -> nat {
    4096
}

/// Where device `d`'s buffers start: the devices of one process share one address space, so each
/// gets its own range of address numbers (131072 bytes, above every kind's stripes).
pub open spec fn b1_dev_base(d: DeviceId) -> nat {
    131072 * d.0
}

/// `x`'s offset within its device's range.
pub open spec fn b1_dev_off(x: Addr) -> int {
    x.offset - b1_dev_base(x.device)
}

pub open spec fn b1_kinds() -> nat {
    18
}

pub open spec fn b1_nbuf() -> nat {
    35
}

/// Pages per KV pool: the shared prefix page and one page per request.
pub open spec fn b1_npage() -> nat {
    3
}

// Kinds. Shared: weights, table, KV pool. Private: everything a step writes, plus its token and
// page-table row.
pub open spec fn kind_tok() -> nat {
    0
}

pub open spec fn kind_w_norm() -> nat {
    1
}

pub open spec fn kind_w_attn() -> nat {
    2
}

pub open spec fn kind_w_mlp() -> nat {
    3
}

pub open spec fn kind_w_head() -> nat {
    4
}

pub open spec fn kind_table() -> nat {
    5
}

pub open spec fn kind_pt() -> nat {
    6
}

/// The KV pool sits above every page-table stripe: a KV write at `pool + 16 * PT[pos] + 2 * e`
/// never reaches an index word, whatever the unsigned page word holds (`words_stable` at any
/// memory).
pub open spec fn kind_kv() -> nat {
    7
}

pub open spec fn kind_x() -> nat {
    8
}

pub open spec fn kind_att() -> nat {
    9
}

pub open spec fn kind_scr() -> nat {
    10
}

pub open spec fn kind_ar() -> nat {
    11
}

pub open spec fn kind_act() -> nat {
    12
}

pub open spec fn kind_status() -> nat {
    13
}

pub open spec fn kind_log() -> nat {
    14
}

pub open spec fn kind_next() -> nat {
    15
}

pub open spec fn kind_q() -> nat {
    16
}

/// The host copy of the emitted token (one buffer, on the host: rank 0's slot only).
pub open spec fn kind_next_host() -> nat {
    17
}

pub open spec fn b1_buf(kind: nat, r: nat) -> BufferId {
    BufferId(2 * kind + r)
}

pub open spec fn b1_kind(b: BufferId) -> nat {
    b.0 / 2
}

pub open spec fn b1_rank(b: BufferId) -> nat {
    b.0 % 2
}

/// Client token of the step (uploaded by the host).
pub open spec fn b1_b_tok(r: nat) -> BufferId {
    b1_buf(kind_tok(), r)
}

pub open spec fn b1_b_w_norm(r: nat) -> BufferId {
    b1_buf(kind_w_norm(), r)
}

pub open spec fn b1_b_w_attn(r: nat) -> BufferId {
    b1_buf(kind_w_attn(), r)
}

/// The whole MLP down-projection on each rank (each partial reads its own reduction index of it).
pub open spec fn b1_b_w_mlp(r: nat) -> BufferId {
    b1_buf(kind_w_mlp(), r)
}

pub open spec fn b1_b_w_head(r: nat) -> BufferId {
    b1_buf(kind_w_head(), r)
}

/// The rounded table.
pub open spec fn b1_b_table(r: nat) -> BufferId {
    b1_buf(kind_table(), r)
}

/// The paged KV pool (shared; page 0 is the prefix page).
pub open spec fn b1_b_kv(r: nat) -> BufferId {
    b1_buf(kind_kv(), r)
}

/// The step's page-table row (one word per position).
pub open spec fn b1_b_pt(r: nat) -> BufferId {
    b1_buf(kind_pt(), r)
}

/// The normed activation.
pub open spec fn b1_b_x(r: nat) -> BufferId {
    b1_buf(kind_x(), r)
}

/// The attention output.
pub open spec fn b1_b_att(r: nat) -> BufferId {
    b1_buf(kind_att(), r)
}

/// The two-launch attention chain's private partials.
pub open spec fn b1_b_scr(r: nat) -> BufferId {
    b1_buf(kind_scr(), r)
}

/// The in-place AllReduce buffer: rank `r`'s partial sum, then the full sum.
pub open spec fn b1_b_ar(r: nat) -> BufferId {
    b1_buf(kind_ar(), r)
}

/// The register-fused unit's output.
pub open spec fn b1_b_act(r: nat) -> BufferId {
    b1_buf(kind_act(), r)
}

pub open spec fn b1_b_log(r: nat) -> BufferId {
    b1_buf(kind_log(), r)
}

pub open spec fn b1_b_next(r: nat) -> BufferId {
    b1_buf(kind_next(), r)
}

/// The attention query (computed on rank 1, copied to rank 0).
pub open spec fn b1_b_q(r: nat) -> BufferId {
    b1_buf(kind_q(), r)
}

/// The host buffer the readback unit copies the emitted token into.
pub open spec fn b1_b_next_host() -> BufferId {
    b1_buf(kind_next_host(), 0)
}

/// The host copy of the emitted token: one element.
pub open spec fn b1_v_next_host() -> View {
    b1_v_vec(b1_b_next_host(), 1)
}

pub open spec fn b1_shared_kind(k: nat) -> bool {
    (kind_w_norm() <= k <= kind_table()) || k == kind_kv()
}

/// One row of the buffer table: the argument frame is a projection of it.
pub struct B1Buffer {
    /// The buffer's id (`2 * kind + rank`).
    pub id: BufferId,
    /// The device it lives on (its rank's GPU).
    pub device: DeviceId,
    /// Its size in bytes: one stripe.
    pub size: nat,
    /// Shared by every step (same base), or private to a step (base moves with the step).
    pub shared: bool,
    /// Byte offset of slot 0 on its device.
    pub offset: nat,
}

pub open spec fn b1_buffer(b: BufferId) -> B1Buffer {
    let dev = if b1_kind(b) == kind_next_host() {
        b1_host_dev()
    } else {
        b1_dev(b1_rank(b))
    };
    B1Buffer {
        id: b,
        device: dev,
        size: b1_stripe(),
        shared: b1_shared_kind(b1_kind(b)),
        offset: b1_dev_base(dev) + b1_kind_bytes() * b1_kind(b),
    }
}

/// Every buffer of the deployment, indexed by its id.
pub open spec fn b1_buffers() -> Seq<B1Buffer> {
    Seq::new(b1_nbuf(), |n: int| b1_buffer(BufferId(n as nat)))
}

pub open spec fn b1_slot(b: BufferId, step: nat) -> nat {
    if b1_buffer(b).shared {
        0
    } else {
        step
    }
}

/// The base address of buffer `b` in step `step`.
pub open spec fn b1_base(b: BufferId, step: nat) -> Addr {
    Addr {
        device: b1_buffer(b).device,
        offset: (b1_buffer(b).offset + b1_stripe() * b1_slot(b, step)) as int,
    }
}

/// The bytes buffer `b` may occupy in step `step`.
pub open spec fn b1_region(b: BufferId, step: nat) -> ISet<Addr> {
    byte_range(b1_base(b, step), b1_stripe())
}

// ---------------------------------------------------------------- Arguments and names
#[verifier::opaque]
pub open spec fn b1_args(step: nat) -> Args {
    Args {
        ints: IMap::new(|p: ParamId| p == b1_p_pos(), |p: ParamId| b1_pos(step)),
        base: IMap::new(|b: BufferId| b.0 < b1_nbuf(), |b: BufferId| b1_base(b, step)),
    }
}

/// The load key `(-1, 0)` names the load step 0 (weights and the table) in every step. Position `j`
/// of the step's request names the step that computed it: the prefill step 1 below `pos`, the step
/// itself at `pos` (the load step has no position).
#[verifier::opaque]
pub open spec fn b1_names(step: nat) -> Names {
    IMap::new(
        |k: ItemKey|
            k == b1_load_key() || (step >= 1 && k.group == 0 && 0 <= k.index <= b1_pos(step)),
        |k: ItemKey|
            if k == b1_load_key() {
                StepId(0)
            } else if k.index == b1_pos(step) {
                StepId(step)
            } else {
                StepId(1)
            },
    )
}

// ---------------------------------------------------------------- Views
pub open spec fn b1_konst(c: int) -> Linear {
    lin(c, Seq::empty())
}

/// `pos`, as an index term.
pub open spec fn b1_pos_lin() -> Linear {
    lin(0, seq![(1int, Var::Param(b1_p_pos()))])
}

/// Element `pt[2]` of a dense buffer: two bytes at `2 * pt[2]`.
pub open spec fn b1_cell(b: BufferId) -> Cell {
    Cell {
        buffer: b,
        offset: aff(lin(0, seq![(2int, dim(2))]), Seq::empty()),
        dtype: DType { width: 2 },
    }
}

/// One item, one member of `len` elements, dense in buffer `b`.
#[verifier::opaque]
pub open spec fn b1_v_vec(b: BufferId, len: nat) -> View {
    View {
        lane: lin(0, Seq::empty()),
        rank: 3,
        bounds: seq![b1_konst(1), b1_konst(1), b1_konst(len as int)],
        guards: Seq::empty(),
        cells: seq![b1_cell(b)],
        write_units: seq![b1_cell(b)],
        codec: b1_codec_byte(),
    }
}

pub open spec fn b1_v_tok(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_tok(r), len)
}

pub open spec fn b1_v_w_norm(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_w_norm(r), len)
}

pub open spec fn b1_v_w_attn(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_w_attn(r), len)
}

pub open spec fn b1_v_w_mlp(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_w_mlp(r), len)
}

pub open spec fn b1_v_w_head(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_w_head(r), len)
}

pub open spec fn b1_v_table(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_table(r), len)
}

pub open spec fn b1_v_x(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_x(r), len)
}

pub open spec fn b1_v_att(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_att(r), len)
}

pub open spec fn b1_v_scr(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_scr(r), len)
}

pub open spec fn b1_v_ar(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_ar(r), len)
}

pub open spec fn b1_v_act(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_act(r), len)
}

pub open spec fn b1_v_q(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_q(r), len)
}

pub open spec fn b1_v_log(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_log(r), len)
}

pub open spec fn b1_v_next(r: nat, len: nat) -> View {
    b1_v_vec(b1_b_next(r), len)
}

/// Word `idx` of rank `r`'s page-table row.
pub open spec fn b1_pt_word(r: nat, idx: Linear) -> Word {
    Word { buffer: b1_b_pt(r), index: idx, kind: WordKind::U32 }
}

/// Element `pt[2]` of the page `PT[idx]` of rank `r`'s KV pool.
pub open spec fn b1_kv_cell(r: nat, idx: Linear) -> Cell {
    Cell {
        buffer: b1_b_kv(r),
        offset: aff(lin(0, seq![(2int, dim(2))]), seq![(16int, b1_pt_word(r, idx))]),
        dtype: DType { width: 2 },
    }
}

/// The KV window of the step's request: members `0..=pos` (oldest first), member `j` at page
/// `PT[j]`.
#[verifier::opaque]
pub open spec fn b1_v_kv_read(r: nat, len: nat) -> View {
    View {
        lane: lin(0, Seq::empty()),
        rank: 3,
        bounds: seq![
            b1_konst(1),
            lin(1, seq![(1int, Var::Param(b1_p_pos()))]),
            b1_konst(len as int),
        ],
        guards: Seq::empty(),
        cells: seq![b1_kv_cell(r, lin(0, seq![(1int, dim(1))]))],
        write_units: seq![b1_kv_cell(r, lin(0, seq![(1int, dim(1))]))],
        codec: b1_codec_byte(),
    }
}

/// The step's own KV position: one member at page `PT[pos]`.
#[verifier::opaque]
pub open spec fn b1_v_kv_write(r: nat, len: nat) -> View {
    View {
        lane: lin(0, Seq::empty()),
        rank: 3,
        bounds: seq![b1_konst(1), b1_konst(1), b1_konst(len as int)],
        guards: Seq::empty(),
        cells: seq![b1_kv_cell(r, b1_pos_lin())],
        write_units: seq![b1_kv_cell(r, b1_pos_lin())],
        codec: b1_codec_byte(),
    }
}

/// Element `pt[2]` of a fixed KV page `page` of rank `r`'s pool (no page-table word).
pub open spec fn b1_kv_page_cell(r: nat, page: PageNo) -> Cell {
    Cell {
        buffer: b1_b_kv(r),
        offset: aff(lin(16 * page.0, seq![(2int, dim(2))]), Seq::empty()),
        dtype: DType { width: 2 },
    }
}

/// One KV member at the fixed page `page`. The decode entry fact for the prefix page (`page = 0`)
/// reads through it: the fact is carried from the prefill step's exit and does not read the step's
/// own page-table row, which the step writes only in its first unit.
#[verifier::opaque]
pub open spec fn b1_v_kv_page(r: nat, len: nat, page: PageNo) -> View {
    View {
        rank: 3,
        bounds: seq![b1_konst(1), b1_konst(1), b1_konst(len as int)],
        guards: Seq::empty(),
        cells: seq![b1_kv_page_cell(r, page)],
        write_units: seq![b1_kv_page_cell(r, page)],
        codec: b1_codec_byte(),
        lane: lin(0, Seq::empty()),
    }
}

/// Word `j` of the step's page-table row, 4 bytes at `4 * j`.
pub open spec fn b1_pt_cell(r: nat) -> Cell {
    Cell {
        buffer: b1_b_pt(r),
        offset: aff(lin(0, seq![(4int, dim(0))]), Seq::empty()),
        dtype: DType { width: 4 },
    }
}

/// The step's page-table row on rank `r` as a write view: points `j` in `0..=pos`.
#[verifier::opaque]
pub open spec fn b1_v_pt(r: nat) -> View {
    View {
        rank: 1,
        bounds: seq![lin(1, seq![(1int, Var::Param(b1_p_pos()))])],
        guards: Seq::empty(),
        cells: seq![b1_pt_cell(r)],
        write_units: seq![b1_pt_cell(r)],
        codec: b1_codec_byte(),
        lane: lin(0, Seq::empty()),
    }
}

/// The member count of a KV read port: `pos + 1`.
pub open spec fn b1_kv_members() -> Affine {
    aff(lin(1, seq![(1int, Var::Param(b1_p_pos()))]), Seq::empty())
}

// ---------------------------------------------------------------- Targets
/// A value of the current step: item key `(0, pos)`, element `pt[2]`.
#[verifier::opaque]
pub open spec fn b1_t_cur(node: GraphNodeId) -> TargetName {
    TargetName {
        node,
        group: aff(b1_konst(0), Seq::empty()),
        index: aff(b1_pos_lin(), Seq::empty()),
        element: elem_affine(),
        pin: no_pin(),
    }
}

/// KV member `j` of the window: item key `(0, j)`, element `pt[2]`.
#[verifier::opaque]
pub open spec fn b1_t_window(node: GraphNodeId) -> TargetName {
    TargetName {
        node,
        group: aff(b1_konst(0), Seq::empty()),
        index: aff(lin(0, seq![(1int, dim(1))]), Seq::empty()),
        element: elem_affine(),
        pin: no_pin(),
    }
}

/// A value of the load step (a weight, the table): item key `(-1, 0)`, element `pt[2]`.
#[verifier::opaque]
pub open spec fn b1_t_load(node: GraphNodeId) -> TargetName {
    TargetName {
        node,
        group: aff(b1_konst(-1), Seq::empty()),
        index: aff(b1_konst(0), Seq::empty()),
        element: elem_affine(),
        pin: no_pin(),
    }
}

/// A value of the prefix step that a decode step reads (the prefix KV, as one member): item key
/// `(0, 0)`.
#[verifier::opaque]
pub open spec fn b1_t_prefix(node: GraphNodeId) -> TargetName {
    TargetName {
        node,
        group: aff(b1_konst(0), Seq::empty()),
        index: aff(b1_konst(0), Seq::empty()),
        element: elem_affine(),
        pin: no_pin(),
    }
}

/// Every page-table word of the step names a page of the pool: `0 <= PT[j] < b1_npage()` for
/// `j <= pos` (the lower bound is the word's unsigned decoding).
#[verifier::opaque]
pub open spec fn b1_pt_in_range(r: nat) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![lin(1, seq![(1int, Var::Param(b1_p_pos()))])],
        guards: Seq::empty(),
        conclusion: aff(
            b1_konst(b1_npage() as int - 1),
            seq![(-1int, b1_pt_word(r, lin(0, seq![(1int, dim(0))])))],
        ),
    }
}

/// Every decode position names a page other than the prefix page: `PT[1 + j] >= 1` for `j < pos`
/// (conclusion `PT[1 + j] - 1 >= 0`). Posted by the page-table unit, so the step's KV write (page
/// `PT[pos]`) cannot reach the prefix page that the attention's KV window reads at member 0.
/// Vacuous in the prefill step (`pos = 0`).
#[verifier::opaque]
pub open spec fn b1_pt_tail_nonzero(r: nat) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![lin(0, seq![(1int, Var::Param(b1_p_pos()))])],
        guards: Seq::empty(),
        conclusion: aff(b1_konst(-1), seq![(1int, b1_pt_word(r, lin(1, seq![(1int, dim(0))])))]),
    }
}

/// The prefix page is page 0: `PT[0] == 0` (conclusion `-PT[0] >= 0`; the unsigned load gives
/// `>= 0`). Posted by the page-table unit.
#[verifier::opaque]
pub open spec fn b1_pt_prefix_zero(r: nat) -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: aff(b1_konst(0), seq![(-1int, b1_pt_word(r, b1_konst(0)))]),
    }
}

/// The buffer of the prefix's page word: GPU 0's buffer of the table's kind. The table itself is
/// only on GPU 1 (`prefix_word`).
pub open spec fn b1_b_prefix() -> BufferId {
    b1_b_table(0)
}

/// The word, as a kernel reads it: its four bytes.
pub open spec fn b1_v_prefix() -> View {
    b1_v_vec(b1_b_prefix(), 2)
}

/// The word, as an integer fact reads it.
pub open spec fn b1_prefix_word() -> Word {
    Word { buffer: b1_b_prefix(), index: b1_konst(0), kind: WordKind::U32 }
}

/// The prefix page is page 0, by the word at its fixed address.
#[verifier::opaque]
pub open spec fn b1_prefix_zero() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: aff(b1_konst(0), seq![(-1int, b1_prefix_word())]),
    }
}

// ---------------------------------------------------------------- Facts
/// Field facts of the opaque views and targets (one per literal; callers reveal nothing else).
pub proof fn lemma_b1_v_vec(b: BufferId, len: nat)
    ensures
        b1_v_vec(b, len).rank == 3,
        b1_v_vec(b, len).bounds == seq![b1_konst(1), b1_konst(1), b1_konst(len as int)],
        b1_v_vec(b, len).guards == Seq::<Affine>::empty(),
        b1_v_vec(b, len).cells == seq![b1_cell(b)],
        b1_v_vec(b, len).write_units == seq![b1_cell(b)],
        b1_v_vec(b, len).codec == b1_codec_byte(),
        b1_v_vec(b, len).lane == b1_konst(0),
{
    reveal(b1_v_vec);
}

/// The dense view's shape as indexed facts (no sequence literal in the caller's context).
pub proof fn lemma_b1_v_vec_units(b: BufferId, len: nat)
    ensures
        b1_v_vec(b, len).rank == 3,
        b1_v_vec(b, len).guards.len() == 0,
        b1_v_vec(b, len).cells.len() == 1,
        b1_v_vec(b, len).cells[0] == b1_cell(b),
        b1_v_vec(b, len).write_units.len() == 1,
        b1_v_vec(b, len).write_units[0] == b1_cell(b),
        b1_v_vec(b, len).lane == b1_konst(0),
{
    lemma_b1_v_vec(b, len);
}

/// The KV write view's shape as indexed facts.
pub proof fn lemma_b1_v_kv_write_units(r: nat, len: nat)
    ensures
        b1_v_kv_write(r, len).rank == 3,
        b1_v_kv_write(r, len).guards.len() == 0,
        b1_v_kv_write(r, len).cells.len() == 1,
        b1_v_kv_write(r, len).cells[0] == b1_kv_cell(r, b1_pos_lin()),
        b1_v_kv_write(r, len).write_units.len() == 1,
        b1_v_kv_write(r, len).write_units[0] == b1_kv_cell(r, b1_pos_lin()),
        b1_v_kv_write(r, len).lane == b1_konst(0),
        b1_v_kv_write(r, len).codec == b1_codec_byte(),
{
    lemma_b1_v_kv_write(r, len);
}

pub proof fn lemma_b1_v_kv_read(r: nat, len: nat)
    ensures
        b1_v_kv_read(r, len).rank == 3,
        b1_v_kv_read(r, len).bounds == seq![
            b1_konst(1),
            lin(1, seq![(1int, Var::Param(b1_p_pos()))]),
            b1_konst(len as int),
        ],
        b1_v_kv_read(r, len).guards == Seq::<Affine>::empty(),
        b1_v_kv_read(r, len).cells == seq![b1_kv_cell(r, lin(0, seq![(1int, dim(1))]))],
        b1_v_kv_read(r, len).write_units == seq![b1_kv_cell(r, lin(0, seq![(1int, dim(1))]))],
        b1_v_kv_read(r, len).codec == b1_codec_byte(),
        b1_v_kv_read(r, len).lane == b1_konst(0),
{
    reveal(b1_v_kv_read);
}

pub proof fn lemma_b1_v_kv_write(r: nat, len: nat)
    ensures
        b1_v_kv_write(r, len).rank == 3,
        b1_v_kv_write(r, len).bounds == seq![b1_konst(1), b1_konst(1), b1_konst(len as int)],
        b1_v_kv_write(r, len).guards == Seq::<Affine>::empty(),
        b1_v_kv_write(r, len).cells == seq![b1_kv_cell(r, b1_pos_lin())],
        b1_v_kv_write(r, len).write_units == seq![b1_kv_cell(r, b1_pos_lin())],
        b1_v_kv_write(r, len).codec == b1_codec_byte(),
        b1_v_kv_write(r, len).lane == b1_konst(0),
{
    reveal(b1_v_kv_write);
}

pub proof fn lemma_b1_t_cur(node: GraphNodeId)
    ensures
        b1_t_cur(node).node == node,
        b1_t_cur(node).group == aff(b1_konst(0), Seq::empty()),
        b1_t_cur(node).index == aff(b1_pos_lin(), Seq::empty()),
        b1_t_cur(node).element == elem_affine(),
        b1_t_cur(node).pin.get() is None,
{
    lemma_no_pin();
    reveal(b1_t_cur);
}

pub proof fn lemma_b1_t_load(node: GraphNodeId)
    ensures
        b1_t_load(node).node == node,
        b1_t_load(node).group == aff(b1_konst(-1), Seq::empty()),
        b1_t_load(node).index == aff(b1_konst(0), Seq::empty()),
        b1_t_load(node).element == elem_affine(),
        b1_t_load(node).pin.get() is None,
{
    lemma_no_pin();
    reveal(b1_t_load);
}

pub proof fn lemma_b1_t_prefix(node: GraphNodeId)
    ensures
        b1_t_prefix(node).node == node,
        b1_t_prefix(node).group == aff(b1_konst(0), Seq::empty()),
        b1_t_prefix(node).index == aff(b1_konst(0), Seq::empty()),
        b1_t_prefix(node).element == elem_affine(),
{
    reveal(b1_t_prefix);
}

pub proof fn lemma_b1_t_window(node: GraphNodeId)
    ensures
        b1_t_window(node).node == node,
        b1_t_window(node).group == aff(b1_konst(0), Seq::empty()),
        b1_t_window(node).index == aff(lin(0, seq![(1int, dim(1))]), Seq::empty()),
        b1_t_window(node).element == elem_affine(),
        b1_t_window(node).pin.get() is None,
{
    lemma_no_pin();
    reveal(b1_t_window);
}

/// The buffer table lists every buffer at its own index.
pub proof fn lemma_b1_buffers(b: BufferId)
    requires
        b.0 < b1_nbuf(),
    ensures
        b1_buffers()[b.0 as int] == b1_buffer(b),
        b1_buffers()[b.0 as int].id == b,
        b1_args(0).base.contains_key(b) && b1_args(1).base.contains_key(b) && b1_args(
            2,
        ).base.contains_key(b),
{
    reveal(b1_args);
}

/// Each step's arguments: its position, and every buffer's base.
pub proof fn lemma_b1_args(step: nat)
    ensures
        b1_args(step).ints.contains_key(b1_p_pos()),
        b1_args(step).ints[b1_p_pos()] == b1_pos(step),
        forall|b: BufferId|
            b.0 < b1_nbuf() ==> #[trigger] b1_args(step).base.contains_key(b) && b1_args(
                step,
            ).base[b] == b1_base(b, step),
{
    reveal(b1_args);
}

/// What each step names: the step itself at its position, the prefix step below it.
pub proof fn lemma_b1_names(step: nat)
    ensures
        b1_names(step).contains_key(b1_load_key()) && b1_names(step)[b1_load_key()] == StepId(0),
        step >= 1 ==> b1_names(step).contains_key(ItemKey { group: 0, index: b1_pos(step) })
            && b1_names(step)[(ItemKey { group: 0, index: b1_pos(step) })] == StepId(step),
        step >= 2 ==> b1_names(step).contains_key(ItemKey { group: 0, index: 0 }) && b1_names(
            step,
        )[(ItemKey { group: 0, index: 0 })] == StepId(1),
        forall|k: ItemKey| #[trigger]
            b1_names(step).contains_key(k) ==> b1_names(step)[k].0 <= step,
{
    reveal(b1_names);
}

/// Two buffer stripes are disjoint unless they are the same buffer in the same slot: distinct
/// buffers never overlap, and a private buffer in two different steps never overlaps itself.
pub proof fn lemma_b1_stripes_disjoint(b1: BufferId, s1: nat, b2: BufferId, s2: nat)
    requires
        b1.0 < b1_nbuf(),
        b2.0 < b1_nbuf(),
        s1 < b1_slots(),
        s2 < b1_slots(),
        b1 != b2 || b1_slot(b1, s1) != b1_slot(b2, s2),
    ensures
        b1_region(b1, s1).disjoint(b1_region(b2, s2)),
{
    let a1 = b1_base(b1, s1);
    let a2 = b1_base(b2, s2);
    assert forall|x: Addr| b1_region(b1, s1).contains(x) implies !b1_region(b2, s2).contains(x) by {
        if b1_region(b2, s2).contains(x) {
            assert(a1.device == a2.device);
            assert(b1_rank(b1) == b1_rank(b2));
            if b1_kind(b1) == b1_kind(b2) {
                assert(b1 == b2);
            }
        }
    }
}

/// A dense view's points: one item, one member, `len` elements.
pub proof fn lemma_b1_vec_point(m: Mem, args: Args, b: BufferId, len: nat, pt: Point)
    ensures
        point_ok(m, args, b1_v_vec(b, len), pt) <==> (pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0
            <= pt[2] < len),
        in_box(args, pt, 3, b1_v_vec(b, len).bounds) <==> point_ok(m, args, b1_v_vec(b, len), pt),
{
    reveal(b1_v_vec);
    let v = b1_v_vec(b, len);
    assert(v.bounds[0] == b1_konst(1) && v.bounds[1] == b1_konst(1) && v.bounds[2] == b1_konst(
        len as int,
    ));
    assert(eval_linear(args, pt, b1_konst(1)) == Some(1int));
    assert(eval_linear(args, pt, b1_konst(len as int)) == Some(len as int));
    assert(guards_hold(m, args, pt, v.guards));
    if pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < len {
        assert(in_box(args, pt, 3, v.bounds));
    }
    if in_box(args, pt, 3, v.bounds) {
        assert(eval_linear(args, pt, v.bounds[0]) is Some);
        assert(eval_linear(args, pt, v.bounds[1]) is Some);
        assert(eval_linear(args, pt, v.bounds[2]) is Some);
    }
}

/// The coordinates of a dense view's point.
pub proof fn lemma_b1_vec_point_coords(m: Mem, args: Args, b: BufferId, len: nat, pt: Point)
    requires
        point_ok(m, args, b1_v_vec(b, len), pt),
    ensures
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < len,
{
    lemma_b1_vec_point(m, args, b, len, pt);
}

/// Two 3-coordinate points with equal coordinates are equal.
pub proof fn lemma_b1_pt3_eq(p1: Point, p2: Point)
    requires
        p1.len() == 3 && p2.len() == 3,
        p1[0] == p2[0] && p1[1] == p2[1] && p1[2] == p2[2],
    ensures
        p1 == p2,
{
    assert(p1 =~= p2);
}

/// A box point of a dense view is a point of it, with its coordinates.
pub proof fn lemma_b1_vec_box(m: Mem, args: Args, b: BufferId, len: nat, pt: Point)
    requires
        in_box(args, pt, 3, b1_v_vec(b, len).bounds),
    ensures
        point_ok(m, args, b1_v_vec(b, len), pt),
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < len,
{
    lemma_b1_vec_point(m, args, b, len, pt);
}

/// The two bytes a dense cell reads at a point.
pub proof fn lemma_b1_cell_at(m: Mem, args: Args, b: BufferId, pt: Point)
    requires
        pt.len() == 3,
        args.base.contains_key(b),
    ensures
        cell_addr(m, args, pt, b1_cell(b)) == Some(addr_plus(args.base[b], 2 * pt[2])),
        cell_bytes(m, args, pt, b1_cell(b)) == byte_range(addr_plus(args.base[b], 2 * pt[2]), 2),
{
    reveal_with_fuel(sum_terms, 2);
    let c = b1_cell(b);
    assert(c.offset.linear.terms[0] == (2int, dim(2)));
    assert(eval_linear(args, pt, c.offset.linear) == Some(2 * pt[2]));
    assert(eval_affine(m, args, pt, c.offset) == Some(2 * pt[2]));
}

/// The dense cell's bytes at a 3-coordinate point.
pub proof fn lemma_b1_vec_at(m: Mem, args: Args, b: BufferId, pt: Point)
    requires
        pt.len() == 3,
        args.base.contains_key(b),
    ensures
        cell_bytes(m, args, pt, b1_cell(b)) == byte_range(addr_plus(args.base[b], 2 * pt[2]), 2),
{
    lemma_b1_cell_at(m, args, b, pt);
}

/// The KV write view's points: one item, one member, `len` elements.
pub proof fn lemma_b1_kv_write_point(m: Mem, args: Args, r: nat, len: nat, pt: Point)
    ensures
        point_ok(m, args, b1_v_kv_write(r, len), pt) <==> (pt.len() == 3 && pt[0] == 0 && pt[1] == 0
            && 0 <= pt[2] < len),
{
    reveal(b1_v_kv_write);
    let v = b1_v_kv_write(r, len);
    assert(v.bounds[0] == b1_konst(1) && v.bounds[1] == b1_konst(1) && v.bounds[2] == b1_konst(
        len as int,
    ));
    assert(eval_linear(args, pt, b1_konst(1)) == Some(1int));
    assert(eval_linear(args, pt, b1_konst(len as int)) == Some(len as int));
    assert(guards_hold(m, args, pt, v.guards));
    if pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < len {
        assert(in_box(args, pt, 3, v.bounds));
    }
    if in_box(args, pt, 3, v.bounds) {
        assert(eval_linear(args, pt, v.bounds[0]) is Some);
        assert(eval_linear(args, pt, v.bounds[1]) is Some);
        assert(eval_linear(args, pt, v.bounds[2]) is Some);
    }
}

/// The KV write cell at a point: bytes `16 * PT[pos] + 2 * pt[2]` of the pool, when `PT[pos]` is
/// initialized.
pub proof fn lemma_b1_kv_write_cell(m: Mem, args: Args, r: nat, pt: Point, page: PageNo)
    requires
        pt.len() == 3,
        args.base.contains_key(b1_b_kv(r)),
        word_value(m, args, pt, b1_pt_word(r, b1_pos_lin())) == Some(page.0),
    ensures
        cell_addr(m, args, pt, b1_kv_cell(r, b1_pos_lin())) == Some(
            addr_plus(args.base[b1_b_kv(r)], 16int * page.0 + 2 * pt[2]),
        ),
        cell_bytes(m, args, pt, b1_kv_cell(r, b1_pos_lin())) == byte_range(
            addr_plus(args.base[b1_b_kv(r)], 16int * page.0 + 2 * pt[2]),
            2,
        ),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_words, 2);
    let c = b1_kv_cell(r, b1_pos_lin());
    assert(c.offset.linear.terms[0] == (2int, dim(2)));
    assert(c.offset.words[0] == (16int, b1_pt_word(r, b1_pos_lin())));
    assert(eval_linear(args, pt, c.offset.linear) == Some(2 * pt[2]));
    assert(sum_words(m, args, pt, c.offset.words, 1) == Some(16int * page.0));
    assert(eval_affine(m, args, pt, c.offset) == Some(2 * pt[2] + 16int * page.0));
}

/// The page word `PT[pos]` loads the same bytes at every point (its index reads no coordinate).
pub proof fn lemma_b1_pos_word_const(m: Mem, args: Args, r: nat, p1: Point, p2: Point)
    ensures
        word_value(m, args, p1, b1_pt_word(r, b1_pos_lin())) == word_value(
            m,
            args,
            p2,
            b1_pt_word(r, b1_pos_lin()),
        ),
        word_bytes(args, p1, b1_pt_word(r, b1_pos_lin())) == word_bytes(
            args,
            p2,
            b1_pt_word(r, b1_pos_lin()),
        ),
{
    reveal_with_fuel(sum_terms, 2);
    let l = b1_pos_lin();
    assert(l.terms[0] == (1int, Var::Param(b1_p_pos())));
    assert(eval_linear(args, p1, l) == eval_linear(args, p2, l));
}

/// The coordinates of a KV write view's point.
pub proof fn lemma_b1_kv_write_point_coords(m: Mem, args: Args, r: nat, len: nat, pt: Point)
    requires
        point_ok(m, args, b1_v_kv_write(r, len), pt),
    ensures
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < len,
{
    lemma_b1_kv_write_point(m, args, r, len, pt);
}

/// A box point of the KV write view is a point of it, with its coordinates.
pub proof fn lemma_b1_kv_write_box(m: Mem, args: Args, r: nat, len: nat, pt: Point)
    requires
        in_box(args, pt, 3, b1_v_kv_write(r, len).bounds),
    ensures
        point_ok(m, args, b1_v_kv_write(r, len), pt),
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < len,
{
    lemma_b1_v_kv_write_units(r, len);
    lemma_b1_kv_write_point(m, args, r, len, pt);
}

/// The KV write cell at any 3-coordinate point, from the word read at the origin.
pub proof fn lemma_b1_kv_write_at(m: Mem, args: Args, r: nat, pt: Point)
    requires
        pt.len() == 3,
        args.base.contains_key(b1_b_kv(r)),
        word_value(m, args, seq![0int, 0int, 0int], b1_pt_word(r, b1_pos_lin())) is Some,
    ensures
        cell_bytes(m, args, pt, b1_kv_cell(r, b1_pos_lin())) == byte_range(
            addr_plus(
                args.base[b1_b_kv(r)],
                16int * word_value(
                    m,
                    args,
                    seq![0int, 0int, 0int],
                    b1_pt_word(r, b1_pos_lin()),
                ).unwrap() + 2 * pt[2],
            ),
            2,
        ),
        cell_addr(m, args, pt, b1_kv_cell(r, b1_pos_lin())) is Some,
{
    let page = word_value(m, args, seq![0int, 0int, 0int], b1_pt_word(r, b1_pos_lin())).unwrap();
    lemma_b1_pos_word_const(m, args, r, pt, seq![0int, 0int, 0int]);
    lemma_b1_kv_write_cell(m, args, r, pt, PageNo(page));
}

/// An element of a dense buffer of at most 128 elements lies in the buffer's stripe.
pub proof fn lemma_b1_elem_in_stripe(b: BufferId, step: nat, e: int)
    requires
        0 <= e < 128,
    ensures
        forall|x: Addr| #[trigger]
            byte_range(addr_plus(b1_base(b, step), 2 * e), 2).contains(x) ==> b1_region(
                b,
                step,
            ).contains(x),
{
}

} // verus!

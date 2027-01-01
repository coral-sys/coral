//! Copy and upload contracts. No kernel declaration covers a copy: the builder writes its contract,
//! and the only trusted fact is the vendor copy promise (the destination bytes equal the source
//! bytes), or for a host copy the host's own copy code. So every contract with a launch that names
//! a peer (uploads and readbacks included), and every host unit with no body that writes
//! (`host_copy`: the host's fill), must have the copy form (`copy_form`), checked here beside the
//! functions that build it. One flat byte range is read and one written, the leaves as ports and
//! outputs at one constant distance:
//!
//! - one event of one launch, no predecessor, no body;
//! - the event reads exactly one view, in one source buffer, and writes exactly one: the read moved
//!   into one destination buffer at one constant byte shift, everything else equal, its write units
//!   exactly its own cells; no guard or offset loads a word;
//! - port `j` is plain (no zero guard, mirror or pin), word-free and in the source buffer, and each
//!   of its elements is one point of its view (`port_counts`, or `port_in_blocks` for elements that
//!   share a cell, as codes share a scale); output `j` copies port `j`, its view port `j`'s moved
//!   by the same buffer and shift;
//! - per plan (`ports_inside`), each port lies inside the bytes the copy moves: the read is one
//!   block (one cell at `first + w * coordinate 0`) and every port cell lies in bytes `first` to
//!   `first + w * count` at every argument in the plan's parameter ranges (`span::within`). A leaf
//!   outside would claim a value nobody moved;
//! - an integer fact after the copy (`int_post`) only where the contract is an upload in the plan
//!   that runs it (`upload_in`, the core's `is_upload` over plan data): the engine evaluates the
//!   facts of every unit it stages. A copy to a host states only that a word arrives of which a
//!   fact before it says that it is there (`arrives`), which its bytes give. A copy between devices
//!   states none. A fact of an upload that loads a word of its source is a word pair
//!   (`host::src_pairs`).
//!
//! A host copy is judged per plan by `host::host_copy_ok`: its two ends on its host and apart, and
//! after it only word pairs (`slot[x] = inbox[x]`) and its count's lower bound, which its own
//! kernel proof shows. Any other host unit (a body, or no write: a slice, a host read) is not
//! judged here; its own kernel proof vouches for its whole contract. Every copy that breaks the
//! form is refused (`Rule::Contract`). `core_clauses::lemma_peers_copy_only` gives the core's
//! `peers_copy_only`. The rule here takes a copy between two GPUs; `host_static` refuses it,
//! because the ownership proof does not cover one (`copy_peers_host`).
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{BufferIx, ContractIx, UnitIx};
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::blocks::blocked;
use coral_plan_analysis::blocks::find_block_splits;
use arrives::*;
use ends::*;
use host::*;
use coral_plan_analysis::span::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

pub mod arrives;
pub mod core_clauses;
pub mod ends;
pub mod holds;
pub mod host;
pub mod meets;
pub mod peer_writes;

verus! {

// ---------------------------------------------------------------- The rule
/// A copy's shift: a constant plus parameter terms, never a coordinate or the item, so at each
/// argument it is one distance for every cell and item.
pub closed spec fn param_shift(sh: Linear) -> bool {
    &&& sh.stride_terms.len() == 0
    &&& forall|t: int| 0 <= t < sh.terms.len() ==> (#[trigger] sh.terms[t]).1 is Param
}

/// Cell `c` moved into buffer `buf` by shift `sh`: its offset gains the shift's constant and terms.
pub closed spec fn moved_cell(c: Cell, buf: BufferId, sh: Linear) -> Cell {
    Cell {
        buffer: buf,
        offset: Affine {
            linear: Linear {
                constant: c.offset.linear.constant + sh.constant,
                terms: c.offset.linear.terms + sh.terms,
                ..c.offset.linear
            },
            words: c.offset.words,
        },
        dtype: c.dtype,
    }
}

/// Cells `cs`, each moved.
pub closed spec fn moved_cells(cs: Seq<Cell>, buf: BufferId, sh: Linear) -> Seq<Cell> {
    Seq::new(cs.len(), |i: int| moved_cell(cs[i], buf, sh))
}

/// View `v` moved: every cell and write unit into `buf` at `shift`, everything else as it was.
pub closed spec fn moved_view(v: View, buf: BufferId, sh: Linear) -> View {
    View {
        cells: moved_cells(v.cells, buf, sh),
        write_units: moved_cells(v.write_units, buf, sh),
        ..v
    }
}

/// What a copy of read `r` writes: `r` moved, its write units exactly its own (moved) cells, the
/// bytes it stores.
pub closed spec fn write_of(r: View, buf: BufferId, sh: Linear) -> View {
    let m = moved_view(r, buf, sh);
    View { write_units: m.cells, ..m }
}

/// No guard and no cell or write-unit offset of `v` loads a word.
pub closed spec fn view_word_free(v: View) -> bool {
    &&& forall|g: int| 0 <= g < v.guards.len() ==> (#[trigger] v.guards[g]).words.len() == 0
    &&& forall|c: int| 0 <= c < v.cells.len() ==> (#[trigger] v.cells[c]).offset.words.len() == 0
    &&& forall|c: int|
        0 <= c < v.write_units.len() ==> (#[trigger] v.write_units[c]).offset.words.len() == 0
}

/// One event of one launch, with no predecessor, and no body.
pub closed spec fn one_copy_launch(k: ContractData) -> bool {
    &&& k.events@.len() == 1
    &&& k.events@[0].launches@.len() == 1
    &&& k.events@[0].preds@.len() == 0
    &&& k.body@.len() == 0
}

/// Every cell and write unit of `v` lies in buffer `b`.
pub closed spec fn view_in(v: View, b: BufferId) -> bool {
    &&& forall|c: int| 0 <= c < v.cells.len() ==> (#[trigger] v.cells[c]).buffer == b
    &&& forall|c: int| 0 <= c < v.write_units.len() ==> (#[trigger] v.write_units[c]).buffer == b
}

/// Port `p` is plain: no zero guard, no mirror, no pin.
pub closed spec fn plain_port(p: PortData) -> bool {
    p.zero@.len() == 0 && p.mirror is None && p.pin is None
}

/// Output `o` copies port `i`, for every item, with no pin.
pub closed spec fn copies_port(o: OutputData, i: u64) -> bool {
    o.source == OperandData::Input(i) && o.live@.len() == 0 && o.pin is None
}

/// The event's read `i` lies in `src` and its write `i` is that read moved into `buf` at `shift`,
/// for every `i`: one source range to one target range.
pub closed spec fn moves_at(e: EventData, src: BufferId, buf: BufferId, sh: Linear) -> bool {
    forall|i: int|
        0 <= i < e.reads@.len() ==> view_word_free((#[trigger] e.reads@[i]).den()) && view_in(
            e.reads@[i].den(),
            src,
        ) && e.writes@[i].den() == write_of(e.reads@[i].den(), buf, sh)
}

/// Every port's view lies in `src` and the matching output's view is it moved into `buf` at
/// `shift`: a leaf is a part of the moved range, moved with it.
pub closed spec fn ports_move(k: ContractData, src: BufferId, buf: BufferId, sh: Linear) -> bool {
    forall|j: int|
        0 <= j < k.inputs@.len() ==> view_word_free((#[trigger] k.inputs@[j]).view.den())
            && view_in(k.inputs@[j].view.den(), src) && k.outputs@[j].view.den() == moved_view(
            k.inputs@[j].view.den(),
            buf,
            sh,
        )
}

/// `l` names parameters only: no coordinate, no item, no stride.
pub closed spec fn params_only(l: LinearData) -> bool {
    &&& l.stride_terms@.len() == 0
    &&& forall|t: int| 0 <= t < l.terms@.len() ==> (#[trigger] l.terms@[t]).1 is Param
}

/// Port `p` counts its members and elements by its bounds: rank 3 (item, member, element), bounds 1
/// and 2 name no coordinate, and its member count is bound 1. So every point of the view is a
/// member element, and each member element is one point at any memory and arguments
/// (`meets::plan::lemma_form_single`): a fourth coordinate would need guards that fix it.
pub closed spec fn port_counts(p: PortData) -> bool {
    let v = p.view;
    &&& v.rank == 3 && v.bounds@.len() == v.rank
    &&& params_only(v.bounds@[1]) && params_only(v.bounds@[2])
    &&& p.members.words@.len() == 0 && p.members.linear.den() == v.bounds@[1].den()
}

/// Port `p` lies in blocks (`coral_plan_analysis::blocks`): after the element, pairs of guards
/// split it into its block and its place there, so each element is still one point, and bounds 1
/// and 2 count as in `port_counts`.
///
/// **One point an element is not one element a byte**: the elements of a block share a cell, their
/// scale. That their bytes are the right ones is the rest of the copy form: the write is the read,
/// from one buffer by one shift, output `j`'s view is port `j`'s moved with it, and every cell of
/// the port, a shared one too, lies inside the moved bytes (`ports_inside`).
pub closed spec fn port_in_blocks(items: AffineData, p: PortData) -> bool {
    params_only(p.view.bounds@[1]) && blocked(
        p.view.den(),
        items.den(),
        p.members.den(),
        p.view.bounds@[2].constant as int,
    )
}

/// **The copy form** (every peer contract, uploads and readbacks included: the launch is a byte
/// copy whatever it is called): one launch, no body; the event reads one block of one buffer and
/// writes it moved by one shift into one buffer, at exactly its cells, and the launch names exactly
/// that range (`args_name`); port `j` is plain, lies in the source buffer and counts by its bounds,
/// its elements in blocks or not, and output `j` copies port `j` with its view moved by the same
/// shift (the leaves). That each port lies inside the moved bytes is checked per plan
/// (`ports_inside`).
pub closed spec fn copy_form(k: ContractData) -> bool {
    let e = k.events@[0];
    &&& one_copy_launch(k)
    &&& e.reads@.len() == 1 && e.writes@.len() == 1 && block_read(e.reads@[0])
    &&& k.inputs@.len() == k.outputs@.len()
    &&& forall|j: int|
        0 <= j < k.inputs@.len() ==> plain_port(#[trigger] k.inputs@[j]) && (port_counts(
            k.inputs@[j],
        ) || port_in_blocks(k.items, k.inputs@[j]))
    &&& forall|j: int| 0 <= j < k.outputs@.len() ==> copies_port(#[trigger] k.outputs@[j], j as u64)
    &&& exists|src: BufferId, buf: BufferId, sh: Linear|
        param_shift(sh) && moves_at(e, src, buf, sh) && ports_move(k, src, buf, sh) && args_name(
            e.launches@[0],
            e.reads@[0],
            src,
            buf,
            sh,
        )
}

/// View `v` is one flat block: rank 1, no guard, one cell at `first + w * coordinate 0`, `w` bytes
/// wide, its count `bounds[0]`; `first` and the count name parameters only. It reads bytes `first`
/// to `first + w * bounds[0]`.
pub closed spec fn block_read(v: ViewData) -> bool {
    &&& v.rank == 1 && v.bounds@.len() == 1 && v.guards@.len() == 0 && v.cells@.len() == 1
        && params_only(v.bounds@[0])
    &&& v.cells@[0].offset.words@.len() == 0 && v.cells@[0].offset.linear.stride_terms@.len() == 0
    &&& v.cells@[0].offset.linear.terms@.len() >= 1 && v.cells@[0].width <= i64::MAX
    &&& v.cells@[0].offset.linear.terms@[0].0 == v.cells@[0].width as i64
    &&& v.cells@[0].offset.linear.terms@[0].1 is Dim && v.cells@[0].offset.linear.terms@[0].1->Dim_0
        == 0
    &&& forall|t: int|
        1 <= t < v.cells@[0].offset.linear.terms@.len() ==> (
        #[trigger] v.cells@[0].offset.linear.terms@[t]).1 is Param
}

/// The block's first byte: its cell's offset without the coordinate term.
pub closed spec fn block_first(v: ViewData) -> Linear {
    let l = v.cells@[0].offset.linear.den();
    Linear {
        constant: l.constant,
        terms: l.terms.subrange(1, l.terms.len() as int),
        stride_terms: Seq::empty(),
    }
}

/// `k * l`.
pub closed spec fn scaled(l: Linear, k: int) -> Linear {
    Linear {
        constant: k * l.constant,
        terms: l.terms.map_values(|t: (int, Var)| (k * t.0, t.1)),
        stride_terms: l.stride_terms,
    }
}

/// The block's length in bytes: `w * bounds[0]`.
pub closed spec fn block_len(v: ViewData) -> Linear {
    scaled(v.bounds@[0].den(), v.cells@[0].width as int)
}

/// The block's first byte moved by `sh`.
pub closed spec fn moved_first(v: ViewData, sh: Linear) -> Linear {
    let f = block_first(v);
    Linear {
        constant: f.constant + sh.constant,
        terms: f.terms + sh.terms,
        stride_terms: Seq::empty(),
    }
}

/// Argument `a` is a pointer into buffer `b` at byte offset `o`.
pub closed spec fn ptr_at(a: ArgData, b: BufferId, o: Linear) -> bool {
    a matches ArgData::Ptr { buffer, offset } && buffer.0 as nat == b.0 && offset.words@.len() == 0
        && offset.linear.den() == o
}

/// Argument `a` is an 8-byte scalar of value `o`.
pub closed spec fn scalar_of(a: ArgData, o: Linear) -> bool {
    a matches ArgData::Scalar { value, width } && width == 8 && value.words@.len() == 0
        && value.linear.den() == o
}

/// **The launch names exactly the moved range**: the source pointer at the block's first byte, the
/// destination pointer there moved by the shift, and the block's length in bytes as an 8-byte
/// scalar; no other argument, no grid, no block.
pub closed spec fn args_name(
    l: LaunchData,
    r: ViewData,
    src: BufferId,
    buf: BufferId,
    sh: Linear,
) -> bool {
    &&& l.grid@.len() == 0 && l.block@.len() == 0 && l.args@.len() == 3
    &&& ptr_at(l.args@[0], src, block_first(r))
    &&& ptr_at(l.args@[1], buf, moved_first(r, sh))
    &&& scalar_of(l.args@[2], block_len(r))
}

/// **Every port lies inside the bytes the copy moves**, in frame `f`: the read is a block, and
/// every cell of every port lies in the block's bytes over the port's box at every argument in
/// `f`'s parameter ranges.
pub closed spec fn ports_inside(f: FrameData, k: ContractData) -> bool {
    let r = k.events@[0].reads@[0];
    &&& block_read(r)
    &&& forall|j: int, c: int|
        0 <= j < k.inputs@.len() && 0 <= c < k.inputs@[j].view.cells@.len() ==> within(
            f.params@,
            block_first(r),
            r.bounds@[0].den(),
            r.cells@[0].width as int,
            (#[trigger] k.inputs@[j].view.cells@[c]).offset.linear.den(),
            linears_den(k.inputs@[j].view.bounds@),
            k.inputs@[j].view.cells@[c].width as int,
        )
}

/// Fact `a` says that read `r`'s count is not negative: an `AllHold` of rank 0, no guard, whose
/// conclusion is the count less some `c >= 0` (the count's terms, a constant no larger than the
/// count's), so the count is at least `c`.
pub closed spec fn counts_fact(a: AssertData, r: ViewData) -> bool {
    a matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank == 0 && bounds@.len()
        == 0 && guards@.len() == 0 && conclusion.words@.len() == 0 && conclusion.linear.den().terms
        == r.bounds@[0].den().terms && conclusion.linear.den().stride_terms
        == r.bounds@[0].den().stride_terms && conclusion.linear.constant <= r.bounds@[0].constant
}

/// **The copy's length is never negative** (its width is unsigned, so its count is what may be): at
/// every argument in the plan's ranges, or by a fact it states after it, which only a staged upload
/// may state and the engine evaluates before it submits.
pub closed spec fn length_ok(f: FrameData, k: ContractData) -> bool {
    let (e, r) = (k.events@[0], k.events@[0].reads@[0]);
    ||| never_negative(f.params@, r.bounds@[0].den())
    ||| exists|i: int| 0 <= i < e.int_post@.len() && counts_fact(#[trigger] e.int_post@[i], r)
}

/// **What a copy asks of the plan that runs it**, in its frame `f`: its ports inside the bytes it
/// moves, its two ends on its two devices, and a length that is never negative.
#[verifier::opaque]
pub closed spec fn unit_copy_ok(f: FrameData, k: ContractData) -> bool {
    ports_inside(f, k) && ends_apart(f, k) && length_ok(f, k)
}

/// A launch from a host to a device: it runs on a listed device that is not a host, and its peer is
/// a listed host.
pub closed spec fn host_to_device(ds: Seq<DeviceData>, l: LaunchData) -> bool {
    &&& l.device < ds.len() && !(ds[l.device as int].kind is Host)
    &&& l.peer matches Some(p) && p < ds.len() && ds[p as int].kind is Host
}

/// Device `x` is listed and is no host.
pub closed spec fn off_host(ds: Seq<DeviceData>, x: u64) -> bool {
    x < ds.len() && !(ds[x as int].kind is Host)
}

/// Cell `c`'s buffer is in frame `f`, on a listed device that is no host.
pub closed spec fn cell_off_host(ds: Seq<DeviceData>, f: FrameData, c: CellData) -> bool {
    let b = c.buffer.0;
    b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len() && off_host(
        ds,
        f.allocs@[f.buffers@[b as int].alloc as int].device,
    )
}

/// **An upload** (the core's `is_upload`, over plan data): one launch on a device whose peer is a
/// host, and some write unit of the event lies in a buffer of frame `f` that is not on a host. A
/// copy with a host peer that writes host buffers only is a readback.
pub closed spec fn upload_in(ds: Seq<DeviceData>, f: FrameData, k: ContractData) -> bool {
    let e = k.events@[0];
    &&& host_to_device(ds, e.launches@[0])
    &&& exists|w: int, c: int|
        0 <= w < e.writes@.len() && 0 <= c < e.writes@[w].write_units@.len() && cell_off_host(
            ds,
            f,
            #[trigger] e.writes@[w].write_units@[c],
        )
}

/// A copy is one launch.
pub proof fn lemma_copy_one_launch(k: ContractData)
    requires
        copy_form(k),
    ensures
        k.den().events[0].launches.len() == 1,
{
    crate::devices::lemma_contract_den(k);
    coral_plan_ir::facts::lemma_event_den(k.events@[0]);
}

/// **An upload over plan data is one in the core's terms** (`is_upload`'s parts): a launch on a
/// device that is no host, whose peer is a host, and a write unit in a buffer that is not on a
/// host.
pub proof fn lemma_upload_den(d: DeploymentData, f: FrameData, k: ContractData)
    requires
        upload_in(d.devices@, f, k),
        k.events@.len() > 0 && k.events@[0].launches@.len() > 0,
    ensures
        ({
            let e = k.den().events[0];
            &&& e.launches[0].peer matches Some(h) && coral_spec::execution::plan_verifier::is_host(
                d.den().devices,
                h,
            )
            &&& !coral_spec::execution::plan_verifier::is_host(
                d.den().devices,
                e.launches[0].device,
            )
            &&& exists|w: int, b: BufferId|
                0 <= w < e.writes.len()
                    && #[trigger] coral_spec::execution::plan_verifier::cells_in(
                    e.writes[w].write_units,
                    b,
                ) && !coral_spec::execution::plan_verifier::is_host(
                    d.den().devices,
                    coral_spec::execution::plan_verifier::buffer_device(f.den(), b),
                )
        }),
{
    let (ds, e) = (d.devices@, k.events@[0]);
    crate::devices::lemma_contract_den(k);
    coral_plan_ir::facts::lemma_event_den(e);
    coral_plan_ir::facts::lemma_launch_den(e.launches@[0]);
    let den = k.den().events[0];
    assert(den == e.den() && den.launches[0] == e.launches@[0].den());
    let (w, c) = choose|w: int, c: int|
        0 <= w < e.writes@.len() && 0 <= c < e.writes@[w].write_units@.len() && cell_off_host(
            ds,
            f,
            #[trigger] e.writes@[w].write_units@[c],
        );
    let cell = e.writes@[w].write_units@[c];
    let b = BufferId(cell.buffer.0 as nat);
    let x = f.buffers@[cell.buffer.0 as int];
    crate::devices::lemma_view_den(e.writes@[w]);
    assert(den.writes[w] == e.writes@[w].den());
    assert(den.writes[w].write_units[c] == cell.den() && cell.den().buffer == b);
    assert(coral_spec::execution::plan_verifier::cells_in(den.writes[w].write_units, b));
    assert(coral_spec::execution::plan_verifier::buffer_device(f.den(), b) == DeviceId(
        f.allocs@[x.alloc as int].device as nat,
    )) by {
        reveal(FrameData::den);
    }
}

/// **What an upload writes off the host rows, in plain words**: some write unit of its one event
/// lies in a buffer of `f` whose allocation is on a listed device that is no host.
pub proof fn lemma_upload_off_host(ds: Seq<DeviceData>, f: FrameData, k: ContractData) -> (wc: (
    int,
    int,
))
    requires
        upload_in(ds, f, k),
    ensures
        ({
            let e = k.events@[0];
            let b = e.writes@[wc.0].write_units@[wc.1].buffer.0;
            &&& 0 <= wc.0 < e.writes@.len() && 0 <= wc.1 < e.writes@[wc.0].write_units@.len()
            &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len()
            &&& f.allocs@[f.buffers@[b as int].alloc as int].device < ds.len()
            &&& !(ds[f.allocs@[f.buffers@[b as int].alloc as int].device as int].kind is Host)
        }),
{
    let e = k.events@[0];
    choose|w: int, c: int|
        0 <= w < e.writes@.len() && 0 <= c < e.writes@[w].write_units@.len() && cell_off_host(
            ds,
            f,
            #[trigger] e.writes@[w].write_units@[c],
        )
}

/// An integer fact after the copy only on an upload: the engine evaluates the facts of every unit
/// it stages. A copy between devices states none.
pub closed spec fn fact_on_upload(ds: Seq<DeviceData>, f: FrameData, k: ContractData) -> bool {
    k.events@[0].int_post@.len() == 0 || upload_in(ds, f, k)
}

/// A fact after the copy only on an upload, and one that loads a word of its source only as a word
/// pair; or on a copy to a host, each of a word that arrives (`arrives::copies_words_to_host`).
pub closed spec fn facts_ok(ds: Seq<DeviceData>, f: FrameData, k: ContractData) -> bool {
    fact_on_upload(ds, f, k) && src_pairs(f, k) || copies_words_to_host(ds, f, k)
}

/// A contract names a peer when some launch of it does.
pub closed spec fn names_peer(k: ContractData) -> bool {
    exists|e: int, l: int|
        0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() && (
        #[trigger] k.events@[e].launches@[l]).peer is Some
}

/// **A host copy**: no body, no launch naming a peer, a launch on a host, and it writes. A slice (a
/// body) and a host read (no write, no output) are none.
pub closed spec fn host_copy(ds: Seq<DeviceData>, k: ContractData) -> bool {
    k.body@.len() == 0 && !names_peer(k) && on_host(ds, k) && writes_some(k)
}

/// A copy: a contract that names a peer, or a host copy.
pub closed spec fn is_copy(ds: Seq<DeviceData>, k: ContractData) -> bool {
    names_peer(k) || host_copy(ds, k)
}

/// A contract that names a peer, or has no body, runs on a host and writes, is a copy.
pub(crate) proof fn lemma_is_copy(ds: Seq<DeviceData>, k: ContractData)
    requires
        names_peer(k) || (k.body@.len() == 0 && on_host(ds, k) && writes_some(k)),
    ensures
        is_copy(ds, k),
{
}

/// Some output names no byte that it stores in: a leaf, whose bytes one write of the unit carries.
pub closed spec fn has_leaf(k: ContractData) -> bool {
    exists|o: int|
        0 <= o < k.outputs@.len() && (#[trigger] k.outputs@[o]).view.write_units@.len() == 0
}

/// Plan `p`'s unit `u`, when it runs a copy, meets what the copy asks in `p`'s frame: a peer copy
/// `unit_copy_ok` and `facts_ok`, a host copy `host_copy_ok`.
pub closed spec fn unit_judged(d: DeploymentData, p: int, u: int) -> bool {
    let ci = d.plans@[p].units@[u].contract.0;
    let k = d.contracts@[ci as int];
    let f = d.plans@[p].frame;
    ci < d.contracts@.len() ==> {
        &&& names_peer(k) ==> unit_copy_ok(f, k) && facts_ok(d.devices@, f, k)
        &&& host_copy(d.devices@, k) ==> host_copy_ok(d.devices@, f, k)
    }
}

/// Every unit of plan `p` meets what its copy asks.
pub closed spec fn plan_copies_ok(d: DeploymentData, p: int) -> bool {
    forall|u: int| 0 <= u < d.plans@[p].units@.len() ==> #[trigger] unit_judged(d, p, u)
}

/// **Every copy has the copy form; in every plan that runs it, a peer copy meets `unit_copy_ok` and
/// `facts_ok`, and a host copy meets `host_copy_ok`; and a contract with an output that names no
/// byte it stores in is a copy.** Without the last a kernel's two outputs could lie in one place,
/// and nothing would see it. Any other host unit is not judged here: its own kernel proof vouches
/// for its contract.
pub closed spec fn copies_ok(d: DeploymentData) -> bool {
    &&& forall|c: int|
        0 <= c < d.contracts@.len() && is_copy(d.devices@, #[trigger] d.contracts@[c])
            ==> copy_form(d.contracts@[c])
    &&& forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] plan_copies_ok(d, p)
    &&& forall|c: int|
        0 <= c < d.contracts@.len() && has_leaf(#[trigger] d.contracts@[c]) ==> is_copy(
            d.devices@,
            d.contracts@[c],
        )
}

// ---------------------------------------------------------------- Causes
/// A copy is not one launch in one event with no predecessor and no body, or its ports and
/// outputs are not plain ports each copied by its own output (`site.contract`).
pub fn copy_shape() -> &'static str {
    "a copy (a contract that names a peer, or a host unit with no body that writes) is not one launch reading one block and moving its ports to its outputs"
}

/// An output of a kernel names no byte that it stores in (`site.contract`).
pub fn leaf_of_a_kernel() -> &'static str {
    "an output names no byte that it stores in, and its contract is no copy: another output could store there unseen"
}

/// A copy's output view is not its port's view moved (a shift that differs between cells, another
/// buffer, a row missing or a field that differs), or a view loads a word.
pub fn copy_moves() -> &'static str {
    "a copy's writes are not its reads, from one buffer, moved by one shift into one buffer"
}

/// A copy's launch does not name exactly its moved range: a pointer at another buffer or offset, a
/// byte count other than the block's length, another argument, a grid or a block (`site.contract`).
pub fn copy_args() -> &'static str {
    "a copy's launch arguments are not its source and destination pointers and its length in bytes"
}

/// A copy's length may be negative at some argument in the plan's ranges, and it states no fact
/// that it is not (`site.plan`, `site.unit`, `site.contract`).
pub fn copy_length() -> &'static str {
    "a copy's length may be negative at an argument in the plan's ranges, and it does not state that it is not"
}

/// A copy's port does not count its members and elements by its bounds (bound 1 or 2 naming a
/// coordinate, a member count other than bound 1, or a rank other than 3 whose further coordinates
/// do not split the element in blocks) (`site.contract`).
pub fn copy_counts() -> &'static str {
    "a copy's port does not count its members and elements by its bounds"
}

/// A copy's shift (its write offset's terms past its read's) names a coordinate or the item, so it
/// is no one distance (`site.contract`).
pub fn copy_shift() -> &'static str {
    "a copy's shift names a coordinate or the item: it moves its read by more than one distance"
}

/// A copy's port does not lie inside the bytes it moves: the read is no flat block (`block_read`),
/// or a cell of the port is not shown to lie in it at some argument in the plan's ranges
/// (`site.plan`, `site.unit`, `site.contract`).
pub fn copy_outside() -> &'static str {
    "a copy's leaf does not lie inside the bytes the copy moves"
}

/// A peer contract states an integer fact after the copy, but in this plan it is no upload (a
/// launch on a device with a host peer that writes a buffer off the host), nor a copy to a host
/// that says of a word that it arrives (`site.plan`, `site.unit`, `site.contract`).
pub fn copy_new_fact() -> &'static str {
    "a copy states an integer fact, but in this plan it is no upload from a host to a device, nor a copy to a host of a word that a fact before it says is there"
}

// ---------------------------------------------------------------- What den gives
proof fn lemma_view_den_all(v: ViewData)
    ensures
        v.den().rank == v.rank as nat,
        v.den().bounds == linears_den(v.bounds@),
        v.den().guards == affines_den(v.guards@),
        v.den().cells == cells_den(v.cells@),
        v.den().write_units == cells_den(v.write_units@),
        v.den().codec == CodecId(v.codec as nat),
        v.den().lane == v.lane.den(),
{
    reveal(ViewData::den);
}

proof fn lemma_event_den_all(e: EventData)
    ensures
        e.den().reads == views_den(e.reads@),
        e.den().writes == views_den(e.writes@),
{
    reveal(EventData::den);
}

// ---------------------------------------------------------------- Equal and moved, value by value
fn same_var(a: &VarData, b: &VarData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    match (a, b) {
        (VarData::Dim(x), VarData::Dim(y)) => *x == *y,
        (VarData::Param(x), VarData::Param(y)) => x.0 == y.0,
        (VarData::ItemDiv(x), VarData::ItemDiv(y)) => *x == *y,
        (VarData::ItemMod(x), VarData::ItemMod(y)) => *x == *y,
        _ => false,
    }
}

/// Equal terms and stride terms (the constants are the caller's).
fn same_linear_terms(a: &LinearData, b: &LinearData) -> (r: bool)
    ensures
        r ==> a.den().terms == b.den().terms && a.den().stride_terms == b.den().stride_terms,
{
    if a.terms.len() != b.terms.len() || a.stride_terms.len() != b.stride_terms.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.terms.len()
        invariant
            a.terms@.len() == b.terms@.len(),
            i <= a.terms@.len(),
            forall|x: int|
                0 <= x < i ==> (#[trigger] a.terms@[x]).0 == b.terms@[x].0 && a.terms@[x].1.den()
                    == b.terms@[x].1.den(),
        decreases a.terms@.len() - i,
    {
        if a.terms[i].0 != b.terms[i].0 || !same_var(&a.terms[i].1, &b.terms[i].1) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < a.stride_terms.len()
        invariant
            a.stride_terms@.len() == b.stride_terms@.len(),
            i <= a.stride_terms@.len(),
            forall|x: int| 0 <= x < i ==> #[trigger] a.stride_terms@[x] == b.stride_terms@[x],
        decreases a.stride_terms@.len() - i,
    {
        if a.stride_terms[i].0 != b.stride_terms[i].0 || a.stride_terms[i].1
            != b.stride_terms[i].1 {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a.den().terms =~= b.den().terms);
        assert(a.den().stride_terms =~= b.den().stride_terms);
    }
    true
}

fn same_linear(a: &LinearData, b: &LinearData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    a.constant == b.constant && same_linear_terms(a, b)
}

fn same_linears(a: &[LinearData], b: &[LinearData]) -> (r: bool)
    ensures
        r ==> linears_den(a@) == linears_den(b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] a@[x]).den() == b@[x].den(),
        decreases a@.len() - i,
    {
        if !same_linear(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(linears_den(a@) =~= linears_den(b@));
    }
    true
}

/// Two word-free terms, equal.
fn same_wordless_affine(a: &AffineData, b: &AffineData) -> (r: bool)
    ensures
        r ==> a.den() == b.den() && a.den().words.len() == 0,
{
    if !a.words.is_empty() || !b.words.is_empty() || !same_linear(&a.linear, &b.linear) {
        return false;
    }
    proof {
        assert(a.den().words =~= b.den().words);
    }
    true
}

fn same_wordless_affines(a: &[AffineData], b: &[AffineData]) -> (r: bool)
    ensures
        r ==> affines_den(a@) == affines_den(b@) && forall|g: int|
            0 <= g < a@.len() ==> (#[trigger] affines_den(a@)[g]).words.len() == 0,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|x: int|
                0 <= x < i ==> (#[trigger] a@[x]).den() == b@[x].den() && a@[x].den().words.len()
                    == 0,
        decreases a@.len() - i,
    {
        if !same_wordless_affine(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(affines_den(a@) =~= affines_den(b@));
    }
    true
}

/// The shift `c` plus the terms of `r` from `from` on (a write offset's terms past its read's), as
/// the spec reads it.
pub closed spec fn shift_of(c: int, r: LinearData, from: int) -> Linear {
    Linear {
        constant: c,
        terms: r.den().terms.subrange(from, r.terms@.len() as int),
        stride_terms: Seq::empty(),
    }
}

/// The terms of `r` from `from` on read parameters only: the shift names no coordinate and not the
/// item.
fn check_param_shift(r: &LinearData, from: usize) -> (ok: bool)
    requires
        from <= r.terms@.len(),
    ensures
        ok ==> forall|c: int| #[trigger] param_shift(shift_of(c, *r, from as int)),
{
    let mut t = from;
    while t < r.terms.len()
        invariant
            from <= t <= r.terms@.len(),
            forall|x: int| from <= x < t ==> (#[trigger] r.terms@[x]).1 is Param,
        decreases r.terms@.len() - t,
    {
        match r.terms[t].1 {
            VarData::Param(_) => {},
            _ => return false,
        }
        t += 1;
    }
    proof {
        assert forall|c: int| #[trigger] param_shift(shift_of(c, *r, from as int)) by {
            let sh = shift_of(c, *r, from as int);
            assert forall|x: int| 0 <= x < sh.terms.len() implies (
            #[trigger] sh.terms[x]).1 is Param by {
                assert(sh.terms[x] == r.den().terms[from + x]);
                assert(r.terms@[from + x].1 is Param);
            }
        }
    }
    true
}

/// Equal stride terms.
fn same_stride_terms(a: &LinearData, b: &LinearData) -> (r: bool)
    ensures
        r ==> a.den().stride_terms == b.den().stride_terms,
{
    if a.stride_terms.len() != b.stride_terms.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.stride_terms.len()
        invariant
            a.stride_terms@.len() == b.stride_terms@.len(),
            i <= a.stride_terms@.len(),
            forall|x: int| 0 <= x < i ==> #[trigger] a.stride_terms@[x] == b.stride_terms@[x],
        decreases a.stride_terms@.len() - i,
    {
        if a.stride_terms[i].0 != b.stride_terms[i].0 || a.stride_terms[i].1
            != b.stride_terms[i].1 {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a.den().stride_terms =~= b.den().stride_terms);
    }
    true
}

/// Cell `d` is word-free cell `s` moved into `buf` by the shift `c` plus `r`'s terms from `from`
/// on: `d`'s offset terms are `s`'s followed by the shift's, its constant `s`'s plus `c`.
fn check_cell_moved(
    s: &CellData,
    d: &CellData,
    buf: u64,
    c: i128,
    r: &LinearData,
    from: usize,
) -> (ok: bool)
    requires
        from <= r.terms@.len(),
    ensures
        ok ==> d.den() == moved_cell(
            s.den(),
            BufferId(buf as nat),
            shift_of(c as int, *r, from as int),
        ) && s.den().offset.words.len() == 0,
{
    if d.buffer.0 != buf || d.width != s.width || !s.offset.words.is_empty()
        || !d.offset.words.is_empty() {
        return false;
    }
    if (d.offset.linear.constant as i128) - (s.offset.linear.constant as i128) != c
        || !same_stride_terms(&s.offset.linear, &d.offset.linear) {
        return false;
    }
    let (st, dt) = (&s.offset.linear.terms, &d.offset.linear.terms);
    let n = st.len();
    let m = r.terms.len() - from;
    if dt.len() < n || dt.len() - n != m {
        return false;
    }
    if !same_terms_in_range(dt, 0, st, 0, n) || !same_terms_in_range(dt, n, &r.terms, from, m) {
        return false;
    }
    proof {
        let sh = shift_of(c as int, *r, from as int);
        let (sl, dl) = (s.den().offset.linear, d.den().offset.linear);
        assert(dl.terms =~= sl.terms + sh.terms);
        assert(d.den().offset.words =~= s.den().offset.words);
        assert(dl == Linear {
            constant: sl.constant + sh.constant,
            terms: sl.terms + sh.terms,
            ..sl
        });
    }
    true
}

fn check_cells_moved(
    s: &[CellData],
    d: &[CellData],
    buf: u64,
    c: i128,
    r: &LinearData,
    from: usize,
) -> (ok: bool)
    requires
        from <= r.terms@.len(),
    ensures
        ok ==> cells_den(d@) == moved_cells(
            cells_den(s@),
            BufferId(buf as nat),
            shift_of(c as int, *r, from as int),
        ) && forall|x: int|
            0 <= x < s@.len() ==> (#[trigger] cells_den(s@)[x]).offset.words.len() == 0,
{
    let ghost sh = shift_of(c as int, *r, from as int);
    if s.len() != d.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < s.len()
        invariant
            from <= r.terms@.len(),
            sh == shift_of(c as int, *r, from as int),
            s@.len() == d@.len(),
            i <= s@.len(),
            forall|x: int|
                0 <= x < i ==> #[trigger] cells_den(d@)[x] == moved_cell(
                    cells_den(s@)[x],
                    BufferId(buf as nat),
                    sh,
                ),
            forall|x: int| 0 <= x < i ==> (#[trigger] cells_den(s@)[x]).offset.words.len() == 0,
        decreases s@.len() - i,
    {
        if !check_cell_moved(&s[i], &d[i], buf, c, r, from) {
            return false;
        }
        proof {
            assert(cells_den(d@)[i as int] == d@[i as int].den());
            assert(cells_den(s@)[i as int] == s@[i as int].den());
        }
        i += 1;
    }
    proof {
        assert(cells_den(d@) =~= moved_cells(cells_den(s@), BufferId(buf as nat), sh));
    }
    true
}

/// View `d` is word-free view `s` moved into `buf` by the shift (`moved_view`).
fn check_view_moved(
    s: &ViewData,
    d: &ViewData,
    buf: u64,
    c: i128,
    r: &LinearData,
    from: usize,
) -> (ok: bool)
    requires
        from <= r.terms@.len(),
    ensures
        ok ==> d.den() == moved_view(
            s.den(),
            BufferId(buf as nat),
            shift_of(c as int, *r, from as int),
        ) && view_word_free(s.den()),
{
    if s.rank != d.rank || s.codec != d.codec || !same_linear(&s.lane, &d.lane) || !same_linears(
        &s.bounds,
        &d.bounds,
    ) || !same_wordless_affines(&s.guards, &d.guards) || !check_cells_moved(
        &s.cells,
        &d.cells,
        buf,
        c,
        r,
        from,
    ) || !check_cells_moved(&s.write_units, &d.write_units, buf, c, r, from) {
        return false;
    }
    proof {
        lemma_view_den_all(*s);
        lemma_view_den_all(*d);
        assert(d.den() == moved_view(
            s.den(),
            BufferId(buf as nat),
            shift_of(c as int, *r, from as int),
        ));
    }
    true
}

/// No cell offset of `cs` loads a word.
fn check_cells_word_free(cs: &[CellData]) -> (r: bool)
    ensures
        r ==> forall|c: int|
            0 <= c < cs@.len() ==> (#[trigger] cells_den(cs@)[c]).offset.words.len() == 0,
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|c: int| 0 <= c < i ==> (#[trigger] cells_den(cs@)[c]).offset.words.len() == 0,
        decreases cs@.len() - i,
    {
        if !cs[i].offset.words.is_empty() {
            return false;
        }
        proof {
            assert(cells_den(cs@)[i as int] == cs@[i as int].den());
        }
        i += 1;
    }
    true
}

/// `d` is what a copy of read `s` writes (`write_of`: `s` moved, its write units its cells), and
/// `s` loads no word.
fn check_write_moved(
    s: &ViewData,
    d: &ViewData,
    buf: u64,
    c: i128,
    r: &LinearData,
    from: usize,
) -> (ok: bool)
    requires
        from <= r.terms@.len(),
    ensures
        ok ==> d.den() == write_of(
            s.den(),
            BufferId(buf as nat),
            shift_of(c as int, *r, from as int),
        ) && view_word_free(s.den()),
{
    if s.rank != d.rank || s.codec != d.codec || !same_linear(&s.lane, &d.lane) || !same_linears(
        &s.bounds,
        &d.bounds,
    ) || !same_wordless_affines(&s.guards, &d.guards) || !check_cells_moved(
        &s.cells,
        &d.cells,
        buf,
        c,
        r,
        from,
    ) || !check_cells_moved(&s.cells, &d.write_units, buf, c, r, from) || !check_cells_word_free(
        &s.write_units,
    ) {
        return false;
    }
    proof {
        lemma_view_den_all(*s);
        lemma_view_den_all(*d);
        assert(d.den() == write_of(
            s.den(),
            BufferId(buf as nat),
            shift_of(c as int, *r, from as int),
        ));
    }
    true
}

/// Two word-free views, equal.
fn same_wordless_view(a: &ViewData, b: &ViewData) -> (r: bool)
    ensures
        r ==> a.den() == b.den() && view_word_free(a.den()),
{
    if a.rank != b.rank || a.codec != b.codec || !same_linear(&a.lane, &b.lane) || !same_linears(
        &a.bounds,
        &b.bounds,
    ) || !same_wordless_affines(&a.guards, &b.guards) || !same_wordless_cells(&a.cells, &b.cells)
        || !same_wordless_cells(&a.write_units, &b.write_units) {
        return false;
    }
    proof {
        lemma_view_den_all(*a);
        lemma_view_den_all(*b);
    }
    true
}

fn same_wordless_cells(a: &[CellData], b: &[CellData]) -> (r: bool)
    ensures
        r ==> cells_den(a@) == cells_den(b@) && forall|c: int|
            0 <= c < a@.len() ==> (#[trigger] cells_den(a@)[c]).offset.words.len() == 0,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|x: int|
                0 <= x < i ==> (#[trigger] a@[x]).den() == b@[x].den()
                    && a@[x].den().offset.words.len() == 0,
        decreases a@.len() - i,
    {
        let (x, y) = (&a[i], &b[i]);
        if x.buffer.0 != y.buffer.0 || x.width != y.width || !same_wordless_affine(
            &x.offset,
            &y.offset,
        ) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(cells_den(a@) =~= cells_den(b@));
    }
    true
}

// ---------------------------------------------------------------- The checks
fn check_plain_port(p: &PortData) -> (r: bool)
    ensures
        r == plain_port(*p),
{
    p.zero.is_empty() && p.mirror.is_none() && p.pin.is_none()
}

fn check_copies_port(o: &OutputData, i: u64) -> (r: bool)
    ensures
        r ==> copies_port(*o, i),
{
    let src = match o.source {
        OperandData::Input(p) => p == i,
        OperandData::Body(_) | OperandData::Carry { .. } | OperandData::Extended { .. } => false,
    };
    src && o.live.is_empty() && o.pin.is_none()
}

fn check_one_copy_launch(k: &ContractData) -> (r: bool)
    ensures
        r == one_copy_launch(*k),
{
    k.events.len() == 1 && k.events[0].launches.len() == 1 && k.events[0].preds.is_empty()
        && k.body.is_empty()
}

fn check_cells_in_buffer(cs: &[CellData], b: u64) -> (r: bool)
    ensures
        r ==> forall|c: int|
            0 <= c < cs@.len() ==> (#[trigger] cells_den(cs@)[c]).buffer == BufferId(b as nat),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|c: int| 0 <= c < i ==> (#[trigger] cs@[c]).buffer.0 == b,
        decreases cs@.len() - i,
    {
        if cs[i].buffer.0 != b {
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|c: int| 0 <= c < cs@.len() implies (#[trigger] cells_den(cs@)[c]).buffer
            == BufferId(b as nat) by {
            assert(cells_den(cs@)[c] == cs@[c].den());
        }
    }
    true
}

fn check_view_in_buffer(v: &ViewData, b: u64) -> (r: bool)
    ensures
        r ==> view_in(v.den(), BufferId(b as nat)),
{
    proof {
        lemma_view_den_all(*v);
    }
    check_cells_in_buffer(&v.cells, b) && check_cells_in_buffer(&v.write_units, b)
}

/// The source buffer, the target buffer and the shift of the read and write's first cells: the
/// constant between their offsets, and the write offset's terms past the read's (with no cell, the
/// write's lane and no terms).
fn first_move(e: &EventData) -> (m: (u64, u64, i128, &LinearData, usize))
    requires
        e.reads@.len() == 1 && e.writes@.len() == 1,
    ensures
        m.4 <= m.3.terms@.len(),
{
    let (rd, wr) = (&e.reads[0], &e.writes[0]);
    if rd.cells.is_empty() || wr.cells.is_empty() {
        return (0, 0, 0, &wr.lane, wr.lane.terms.len());
    }
    let (s, d) = (&rd.cells[0], &wr.cells[0]);
    let dl = &d.offset.linear;
    let n = s.offset.linear.terms.len();
    let from = if n <= dl.terms.len() {
        n
    } else {
        dl.terms.len()
    };
    (s.buffer.0, d.buffer.0, (dl.constant as i128) - (s.offset.linear.constant as i128), dl, from)
}

/// The copy form; `Err(cause)` otherwise.
pub fn check_copy_form(k: &ContractData) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> copy_form(*k),
{
    if !check_one_copy_launch(k) {
        return Err(copy_shape());
    }
    let e = &k.events[0];
    if e.reads.len() != 1 || e.writes.len() != 1 || k.inputs.len() != k.outputs.len()
        || !check_block_read(&e.reads[0]) {
        return Err(copy_shape());
    }
    let mut j: usize = 0;
    while j < k.inputs.len()
        invariant
            k.inputs@.len() == k.outputs@.len(),
            j <= k.inputs@.len(),
            forall|x: int|
                0 <= x < j ==> plain_port(#[trigger] k.inputs@[x]) && (port_counts(k.inputs@[x])
                    || port_in_blocks(k.items, k.inputs@[x])),
            forall|x: int| 0 <= x < j ==> copies_port(#[trigger] k.outputs@[x], x as u64),
        decreases k.inputs@.len() - j,
    {
        if !check_plain_port(&k.inputs[j]) || !check_copies_port(&k.outputs[j], j as u64) {
            return Err(copy_shape());
        }
        if !check_port_counts(&k.inputs[j]) && !check_port_in_blocks(&k.items, &k.inputs[j]) {
            return Err(copy_counts());
        }
        j += 1;
    }
    let (src, buf, c, sr, from) = first_move(e);
    if !check_param_shift(sr, from) {
        return Err(copy_shift());
    }
    let ghost (gs, gb, sh) = (
        BufferId(src as nat),
        BufferId(buf as nat),
        shift_of(c as int, *sr, from as int),
    );
    if !check_write_moved(&e.reads[0], &e.writes[0], buf, c, sr, from) || !check_view_in_buffer(
        &e.reads[0],
        src,
    ) {
        return Err(copy_moves());
    }
    proof {
        assert(moves_at(*e, gs, gb, sh));
    }
    if !check_args_name_range(&e.launches[0], &e.reads[0], src, buf, c, sr, from) {
        return Err(copy_args());
    }
    let mut j: usize = 0;
    while j < k.inputs.len()
        invariant
            from <= sr.terms@.len(),
            gs == BufferId(src as nat),
            gb == BufferId(buf as nat),
            sh == shift_of(c as int, *sr, from as int),
            k.inputs@.len() == k.outputs@.len(),
            j <= k.inputs@.len(),
            forall|x: int|
                0 <= x < j ==> view_word_free((#[trigger] k.inputs@[x]).view.den()) && view_in(
                    k.inputs@[x].view.den(),
                    gs,
                ) && k.outputs@[x].view.den() == moved_view(k.inputs@[x].view.den(), gb, sh),
        decreases k.inputs@.len() - j,
    {
        if !check_view_moved(&k.inputs[j].view, &k.outputs[j].view, buf, c, sr, from)
            || !check_view_in_buffer(&k.inputs[j].view, src) {
            return Err(copy_moves());
        }
        j += 1;
    }
    proof {
        assert(param_shift(sh));
        assert(ports_move(*k, gs, gb, sh));
        assert(args_name(e.launches@[0], e.reads@[0], gs, gb, sh));
    }
    Ok(())
}

/// `params_only`, decided.
fn check_params_only(l: &LinearData) -> (r: bool)
    ensures
        r ==> params_only(*l),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|x: int| 0 <= x < t ==> (#[trigger] l.terms@[x]).1 is Param,
        decreases l.terms@.len() - t,
    {
        match l.terms[t].1 {
            VarData::Param(_) => {},
            _ => return false,
        }
        t += 1;
    }
    true
}

/// `port_counts`, decided.
fn check_port_counts(p: &PortData) -> (ok: bool)
    ensures
        ok ==> port_counts(*p),
{
    let v = &p.view;
    if v.rank != 3 || v.bounds.len() != 3 {
        return false;
    }
    p.members.words.is_empty() && check_params_only(&v.bounds[1]) && check_params_only(&v.bounds[2])
        && same_linear(&p.members.linear, &v.bounds[1])
}

/// `port_in_blocks`, decided.
fn check_port_in_blocks(items: &AffineData, p: &PortData) -> (ok: bool)
    ensures
        ok ==> port_in_blocks(*items, *p),
{
    let v = &p.view;
    if v.bounds.len() < 5 || v.bounds[2].constant < 0 || !check_params_only(&v.bounds[1]) {
        return false;
    }
    let mut steps: u64 = 0;
    find_block_splits(v, items, &p.members, v.bounds[2].constant as u64, &mut steps).is_ok()
}

/// `block_read`, decided.
fn check_block_read(v: &ViewData) -> (r: bool)
    ensures
        r ==> block_read(*v),
{
    if v.rank != 1 || v.bounds.len() != 1 || !v.guards.is_empty() || v.cells.len() != 1
        || !check_params_only(&v.bounds[0]) {
        return false;
    }
    let c = &v.cells[0];
    let l = &c.offset.linear;
    if !c.offset.words.is_empty() || !l.stride_terms.is_empty() || l.terms.is_empty() || c.width
        > i64::MAX as u64 {
        return false;
    }
    if l.terms[0].0 != c.width as i64 {
        return false;
    }
    match l.terms[0].1 {
        VarData::Dim(x) => {
            if x != 0 {
                return false;
            }
        },
        _ => return false,
    }
    let mut t: usize = 1;
    while t < l.terms.len()
        invariant
            1 <= t <= l.terms@.len(),
            forall|x: int| 1 <= x < t ==> (#[trigger] l.terms@[x]).1 is Param,
        decreases l.terms@.len() - t,
    {
        match l.terms[t].1 {
            VarData::Param(_) => {},
            _ => return false,
        }
        t += 1;
    }
    true
}

/// A copy of `v`.
fn copy_var(v: &VarData) -> (r: VarData)
    ensures
        r.den() == v.den(),
{
    match v {
        VarData::Dim(x) => VarData::Dim(*x),
        VarData::Param(p) => VarData::Param(*p),
        VarData::ItemDiv(x) => VarData::ItemDiv(*x),
        VarData::ItemMod(x) => VarData::ItemMod(*x),
    }
}

/// The block's first byte, as data.
fn first_block_byte(v: &ViewData) -> (r: LinearData)
    requires
        block_read(*v),
    ensures
        r.den() == block_first(*v),
{
    let l = &v.cells[0].offset.linear;
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut t: usize = 1;
    while t < l.terms.len()
        invariant
            1 <= t <= l.terms@.len(),
            terms@.len() == t - 1,
            forall|x: int|
                0 <= x < t - 1 ==> (#[trigger] terms@[x]).0 == l.terms@[x + 1].0
                    && terms@[x].1.den() == l.terms@[x + 1].1.den(),
        decreases l.terms@.len() - t,
    {
        terms.push((l.terms[t].0, copy_var(&l.terms[t].1)));
        t += 1;
    }
    let r = LinearData { constant: l.constant, terms, stride_terms: Vec::new() };
    proof {
        let ld = l.den();
        assert(r.den().terms =~= ld.terms.subrange(1, ld.terms.len() as int));
        assert(r.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    }
    r
}

/// `l`'s constant plus `c`, and `l`'s terms from `from` on followed by `sr`'s from `sf` on, with no
/// stride.
pub closed spec fn joined(l: LinearData, from: int, c: int, sr: LinearData, sf: int) -> Linear {
    Linear {
        constant: l.den().constant + c,
        terms: l.den().terms.subrange(from, l.terms@.len() as int) + sr.den().terms.subrange(
            sf,
            sr.terms@.len() as int,
        ),
        stride_terms: Seq::empty(),
    }
}

/// Terms `a[ai..ai + n]` are terms `b[bi..bi + n]`, coefficient for coefficient and variable for
/// variable.
fn same_terms_in_range(
    a: &[(i64, VarData)],
    ai: usize,
    b: &[(i64, VarData)],
    bi: usize,
    n: usize,
) -> (ok: bool)
    requires
        ai + n <= a@.len(),
        bi + n <= b@.len(),
    ensures
        ok ==> forall|x: int|
            ai <= x < ai + n ==> (#[trigger] a@[x]).0 == b@[bi + (x - ai)].0 && a@[x].1.den()
                == b@[bi + (x - ai)].1.den(),
{
    let (alen, blen) = (a.len(), b.len());
    let mut i: usize = 0;
    while i < n
        invariant
            alen == a@.len(),
            blen == b@.len(),
            ai + n <= a@.len(),
            bi + n <= b@.len(),
            i <= n,
            forall|x: int|
                ai <= x < ai + i ==> (#[trigger] a@[x]).0 == b@[bi + (x - ai)].0 && a@[x].1.den()
                    == b@[bi + (x - ai)].1.den(),
        decreases n - i,
    {
        if a[ai + i].0 != b[bi + i].0 || !same_var(&a[ai + i].1, &b[bi + i].1) {
            return false;
        }
        i += 1;
    }
    true
}

/// `a` is `joined(l, from, c, sr, sf)`.
fn check_is_joined(
    a: &LinearData,
    l: &LinearData,
    from: usize,
    c: i128,
    sr: &LinearData,
    sf: usize,
) -> (ok: bool)
    requires
        from <= l.terms@.len(),
        sf <= sr.terms@.len(),
    ensures
        ok ==> a.den() == joined(*l, from as int, c as int, *sr, sf as int),
{
    if !a.stride_terms.is_empty() || (a.constant as i128) - (l.constant as i128) != c {
        return false;
    }
    let (n1, n2) = (l.terms.len() - from, sr.terms.len() - sf);
    if a.terms.len() < n1 || a.terms.len() - n1 != n2 {
        return false;
    }
    if !same_terms_in_range(&a.terms, 0, &l.terms, from, n1) || !same_terms_in_range(
        &a.terms,
        n1,
        &sr.terms,
        sf,
        n2,
    ) {
        return false;
    }
    proof {
        let g = joined(*l, from as int, c as int, *sr, sf as int);
        assert(a.den().terms =~= g.terms);
        assert(a.den().stride_terms =~= g.stride_terms);
    }
    true
}

/// `a` is `k * b`.
fn check_is_scaled(a: &LinearData, b: &LinearData, k: i64) -> (ok: bool)
    ensures
        ok ==> a.den() == scaled(b.den(), k as int),
{
    if !same_stride_terms(a, b) || a.terms.len() != b.terms.len() {
        return false;
    }
    match k.checked_mul(b.constant) {
        Some(x) => {
            if x != a.constant {
                return false;
            }
        },
        None => return false,
    }
    let mut i: usize = 0;
    while i < a.terms.len()
        invariant
            a.terms@.len() == b.terms@.len(),
            i <= a.terms@.len(),
            forall|x: int|
                0 <= x < i ==> (#[trigger] a.terms@[x]).0 as int == k * b.terms@[x].0
                    && a.terms@[x].1.den() == b.terms@[x].1.den(),
        decreases a.terms@.len() - i,
    {
        match k.checked_mul(b.terms[i].0) {
            Some(x) => {
                if x != a.terms[i].0 || !same_var(&a.terms[i].1, &b.terms[i].1) {
                    return false;
                }
            },
            None => return false,
        }
        i += 1;
    }
    proof {
        assert(a.den().terms =~= scaled(b.den(), k as int).terms);
    }
    true
}

/// `args_name`, decided.
fn check_args_name_range(
    l: &LaunchData,
    r: &ViewData,
    src: u64,
    buf: u64,
    c: i128,
    sr: &LinearData,
    from: usize,
) -> (ok: bool)
    requires
        block_read(*r),
        from <= sr.terms@.len(),
    ensures
        ok ==> args_name(
            *l,
            *r,
            BufferId(src as nat),
            BufferId(buf as nat),
            shift_of(c as int, *sr, from as int),
        ),
{
    if !l.grid.is_empty() || !l.block.is_empty() || l.args.len() != 3 {
        return false;
    }
    let cl = &r.cells[0].offset.linear;
    let n = cl.terms.len();
    match &l.args[0] {
        ArgData::Ptr { buffer, offset } => {
            if buffer.0 != src || !offset.words.is_empty() || !check_is_joined(
                &offset.linear,
                cl,
                1,
                0,
                cl,
                n,
            ) {
                return false;
            }
        },
        _ => return false,
    }
    match &l.args[1] {
        ArgData::Ptr { buffer, offset } => {
            if buffer.0 != buf || !offset.words.is_empty() || !check_is_joined(
                &offset.linear,
                cl,
                1,
                c,
                sr,
                from,
            ) {
                return false;
            }
        },
        _ => return false,
    }
    match &l.args[2] {
        ArgData::Scalar { value, width } => {
            if *width != 8 || !value.words.is_empty() || !check_is_scaled(
                &value.linear,
                &r.bounds[0],
                r.cells[0].width as i64,
            ) {
                return false;
            }
        },
        _ => return false,
    }
    proof {
        let ld = cl.den();
        assert(joined(*cl, 1, 0, *cl, n as int) == block_first(*r)) by {
            assert(ld.terms.subrange(1, n as int) + ld.terms.subrange(n as int, n as int)
                =~= ld.terms.subrange(1, n as int));
        }
        assert(joined(*cl, 1, c as int, *sr, from as int) == moved_first(
            *r,
            shift_of(c as int, *sr, from as int),
        ));
    }
    true
}

/// `ports_inside`, decided: the read is a block and every port cell lies inside it.
fn check_ports_inside(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> k.events@.len() >= 1 && k.events@[0].reads@.len() >= 1 && ports_inside(*f, *k),
{
    if k.events.is_empty() || k.events[0].reads.is_empty() {
        return false;
    }
    let r = &k.events[0].reads[0];
    if !check_block_read(r) {
        return false;
    }
    let first = first_block_byte(r);
    let (top, w) = (&r.bounds[0], r.cells[0].width as i64);
    let mut j: usize = 0;
    while j < k.inputs.len()
        invariant
            *r == k.events@[0].reads@[0],
            block_read(*r),
            first.den() == block_first(*r),
            *top == r.bounds@[0],
            w as int == r.cells@[0].width as int,
            j <= k.inputs@.len(),
            forall|x: int, y: int|
                0 <= x < j && 0 <= y < k.inputs@[x].view.cells@.len() ==> within(
                    f.params@,
                    block_first(*r),
                    r.bounds@[0].den(),
                    r.cells@[0].width as int,
                    (#[trigger] k.inputs@[x].view.cells@[y]).offset.linear.den(),
                    linears_den(k.inputs@[x].view.bounds@),
                    k.inputs@[x].view.cells@[y].width as int,
                ),
        decreases k.inputs@.len() - j,
    {
        let p = &k.inputs[j].view;
        let mut c: usize = 0;
        while c < p.cells.len()
            invariant
                *r == k.events@[0].reads@[0],
                block_read(*r),
                first.den() == block_first(*r),
                *top == r.bounds@[0],
                w as int == r.cells@[0].width as int,
                *p == k.inputs@[j as int].view,
                j < k.inputs@.len(),
                c <= p.cells@.len(),
                forall|x: int, y: int|
                    0 <= x < j && 0 <= y < k.inputs@[x].view.cells@.len() ==> within(
                        f.params@,
                        block_first(*r),
                        r.bounds@[0].den(),
                        r.cells@[0].width as int,
                        (#[trigger] k.inputs@[x].view.cells@[y]).offset.linear.den(),
                        linears_den(k.inputs@[x].view.bounds@),
                        k.inputs@[x].view.cells@[y].width as int,
                    ),
                forall|y: int|
                    0 <= y < c ==> within(
                        f.params@,
                        block_first(*r),
                        r.bounds@[0].den(),
                        r.cells@[0].width as int,
                        (#[trigger] p.cells@[y]).offset.linear.den(),
                        linears_den(p.bounds@),
                        p.cells@[y].width as int,
                    ),
            decreases p.cells@.len() - c,
        {
            *steps = steps.saturating_add(1);
            if !check_cell_within_span(
                &f.params,
                &first,
                top,
                w,
                &p.cells[c].offset.linear,
                &p.bounds,
                p.cells[c].width,
            ) {
                return false;
            }
            c += 1;
        }
        j += 1;
    }
    true
}

/// `counts_fact`, decided.
pub fn check_counts_fact(a: &AssertData, r: &ViewData) -> (ok: bool)
    requires
        r.bounds@.len() >= 1,
    ensures
        ok ==> counts_fact(*a, *r),
{
    if let AssertData::AllHold { rank, bounds, guards, conclusion } = a {
        *rank == 0 && bounds.is_empty() && guards.is_empty() && conclusion.words.is_empty()
            && conclusion.linear.constant <= r.bounds[0].constant && same_linear_terms(
            &conclusion.linear,
            &r.bounds[0],
        )
    } else {
        false
    }
}

/// `length_ok`, decided.
fn check_length_not_negative(f: &FrameData, k: &ContractData) -> (ok: bool)
    ensures
        ok ==> length_ok(*f, *k),
{
    if k.events.is_empty() || k.events[0].reads.is_empty()
        || k.events[0].reads[0].bounds.is_empty() {
        return false;
    }
    let (e, r) = (&k.events[0], &k.events[0].reads[0]);
    if check_never_negative(&f.params, &r.bounds[0]) {
        return true;
    }
    let mut i: usize = 0;
    while i < e.int_post.len()
        invariant
            *e == k.events@[0],
            *r == k.events@[0].reads@[0],
            r.bounds@.len() >= 1,
            i <= e.int_post@.len(),
        decreases e.int_post@.len() - i,
    {
        if check_counts_fact(&e.int_post[i], r) {
            proof {
                let (ke, kr) = (k.events@[0], k.events@[0].reads@[0]);
                assert(counts_fact(ke.int_post@[i as int], kr));
                assert(exists|j: int|
                    0 <= j < ke.int_post@.len() && counts_fact(#[trigger] ke.int_post@[j], kr));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// `unit_copy_ok`, decided; `Err(cause)` otherwise.
fn check_unit_copy(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> unit_copy_ok(*f, *k),
{
    if !check_ports_inside(f, k, steps) {
        return Err(copy_outside());
    }
    if !check_ends_apart(f, k) {
        return Err(copy_ends());
    }
    if !check_length_not_negative(f, k) {
        return Err(copy_length());
    }
    proof {
        reveal(unit_copy_ok);
    }
    Ok(())
}

/// Device `dev` is listed and is a host.
pub fn check_is_host(ds: &[DeviceData], dev: u64) -> (r: bool)
    ensures
        r == (dev < ds@.len() && ds@[dev as int].kind is Host),
{
    dev < ds.len() as u64 && matches!(ds[dev as usize].kind, DeviceKindData::Host)
}

fn check_cell_off_host(ds: &[DeviceData], f: &FrameData, c: &CellData) -> (r: bool)
    ensures
        r == cell_off_host(ds@, *f, *c),
{
    let b = c.buffer.0;
    if b >= f.buffers.len() as u64 {
        return false;
    }
    let al = f.buffers[b as usize].alloc;
    if al >= f.allocs.len() as u64 {
        return false;
    }
    let x = f.allocs[al as usize].device;
    x < ds.len() as u64 && !check_is_host(ds, x)
}

/// A fact after the copy only on an upload in frame `f`.
fn check_fact_on_upload(ds: &[DeviceData], f: &FrameData, k: &ContractData) -> (r: bool)
    ensures
        r ==> k.events@.len() > 0 && fact_on_upload(ds@, *f, *k),
{
    if k.events.is_empty() || k.events[0].launches.is_empty() {
        return false;
    }
    if k.events[0].int_post.is_empty() {
        return true;
    }
    check_upload(ds, f, k)
}

/// Whether contract `k` is an upload in frame `f` (`upload_in`), computed.
pub fn check_upload(ds: &[DeviceData], f: &FrameData, k: &ContractData) -> (r: bool)
    ensures
        r ==> k.events@.len() > 0 && upload_in(ds@, *f, *k),
{
    if k.events.is_empty() || k.events[0].launches.is_empty() {
        return false;
    }
    let e = &k.events[0];
    let l = &e.launches[0];
    let to_device = match l.peer {
        Some(p) => l.device < ds.len() as u64 && !check_is_host(ds, l.device) && check_is_host(
            ds,
            p,
        ),
        None => false,
    };
    if !to_device {
        return false;
    }
    assert(host_to_device(ds@, k.events@[0].launches@[0]));
    let mut w: usize = 0;
    while w < e.writes.len()
        invariant
            k.events@.len() > 0,
            *e == k.events@[0],
            host_to_device(ds@, k.events@[0].launches@[0]),
            w <= e.writes@.len(),
        decreases e.writes@.len() - w,
    {
        let us = &e.writes[w].write_units;
        let mut c: usize = 0;
        while c < us.len()
            invariant
                k.events@.len() > 0,
                *e == k.events@[0],
                host_to_device(ds@, k.events@[0].launches@[0]),
                w < e.writes@.len(),
                *us == e.writes@[w as int].write_units,
                c <= us@.len(),
            decreases us@.len() - c,
        {
            if check_cell_off_host(ds, f, &us[c]) {
                proof {
                    let (ww, cc) = (w as int, c as int);
                    let ev = k.events@[0];
                    assert(0 <= cc < ev.writes@[ww].write_units@.len());
                    assert(cell_off_host(ds@, *f, ev.writes@[ww].write_units@[cc]));
                    assert(upload_in(ds@, *f, *k));
                }
                return true;
            }
            c += 1;
        }
        w += 1;
    }
    false
}

/// Some launch of `k` names a peer.
pub(crate) fn check_names_peer(k: &ContractData) -> (r: bool)
    ensures
        r == names_peer(*k),
{
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|x: int, l: int|
                0 <= x < e && 0 <= l < k.events@[x].launches@.len() ==> (
                #[trigger] k.events@[x].launches@[l]).peer is None,
        decreases k.events@.len() - e,
    {
        let ls = &k.events[e].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                e < k.events@.len(),
                *ls == k.events@[e as int].launches,
                l <= ls@.len(),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> (
                    #[trigger] k.events@[x].launches@[y]).peer is None,
                forall|y: int| 0 <= y < l ==> (#[trigger] ls@[y]).peer is None,
            decreases ls@.len() - l,
        {
            if ls[l].peer.is_some() {
                proof {
                    let (x, y) = (e as int, l as int);
                    assert(k.events@[x].launches@[y].peer is Some);
                }
                return true;
            }
            l += 1;
        }
        e += 1;
    }
    false
}

/// The refusal of plan `p`'s unit `u`, which runs contract `ci`, for `cause`.
fn unit_refusal(cause: &'static str, p: usize, u: usize, ci: u64) -> Refusal {
    let site = Site {
        plan: Some(p as u64),
        unit: Some(UnitIx(u as u64)),
        contract: Some(ContractIx(ci)),
        ..Site::none()
    };
    Refusal::Failed { rule: Rule::Contract, cause, site, values: Vec::new() }
}

/// `unit_judged`, decided: a peer copy by `unit_copy_ok`, its facts only on an upload and its
/// source facts only as pairs, or of words that arrive at a host; a host copy by `host_copy_ok`.
fn judge_unit(d: &DeploymentData, p: usize, u: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        p < d.plans@.len(),
        u < d.plans@[p as int].units@.len(),
    ensures
        r is Ok ==> unit_judged(*d, p as int, u as int),
{
    let pl = &d.plans[p];
    let ci = pl.units[u].contract.0;
    if ci >= d.contracts.len() as u64 {
        return Ok(());
    }
    let k = &d.contracts[ci as usize];
    if check_names_peer(k) {
        if let Err(cause) = check_unit_copy(&pl.frame, k, steps) {
            return Err(unit_refusal(cause, p, u, ci));
        }
        if check_copies_to_host(&d.devices, &pl.frame, k, steps) {
            return Ok(());
        }
        if !check_fact_on_upload(&d.devices, &pl.frame, k) {
            return Err(unit_refusal(copy_new_fact(), p, u, ci));
        }
        if !check_source_word_pairs(&pl.frame, k, steps) {
            return Err(unit_refusal(copy_pair(), p, u, ci));
        }
    } else if check_host_writer(&d.devices, k) {
        if let Err(cause) = check_host_copy(&d.devices, &pl.frame, k, steps) {
            return Err(unit_refusal(cause, p, u, ci));
        }
    }
    Ok(())
}

/// `has_leaf`, decided.
fn check_has_leaf(k: &ContractData) -> (r: bool)
    ensures
        r == has_leaf(*k),
{
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|x: int| 0 <= x < o ==> (#[trigger] k.outputs@[x]).view.write_units@.len() != 0,
        decreases k.outputs@.len() - o,
    {
        if k.outputs[o].view.write_units.is_empty() {
            return true;
        }
        o += 1;
    }
    false
}

/// Every copy has the copy form, contract by contract, and a contract with a leaf is a copy.
fn check_forms(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> forall|x: int|
            0 <= x < d.contracts@.len() && is_copy(d.devices@, #[trigger] d.contracts@[x])
                ==> copy_form(d.contracts@[x]),
        r is Ok ==> forall|x: int|
            0 <= x < d.contracts@.len() && has_leaf(#[trigger] d.contracts@[x]) ==> is_copy(
                d.devices@,
                d.contracts@[x],
            ),
{
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            forall|x: int|
                0 <= x < c && is_copy(d.devices@, #[trigger] d.contracts@[x]) ==> copy_form(
                    d.contracts@[x],
                ),
            forall|x: int|
                0 <= x < c && has_leaf(#[trigger] d.contracts@[x]) ==> is_copy(
                    d.devices@,
                    d.contracts@[x],
                ),
        decreases d.contracts@.len() - c,
    {
        *steps = steps.saturating_add(1);
        let k = &d.contracts[c];
        if check_names_peer(k) || check_host_writer(&d.devices, k) {
            if let Err(cause) = check_copy_form(k) {
                let site = Site { contract: Some(ContractIx(c as u64)), ..Site::none() };
                return Err(
                    Refusal::Failed { rule: Rule::Contract, cause, site, values: Vec::new() },
                );
            }
            proof {
                lemma_form_no_body(*k);
                lemma_is_copy(d.devices@, *k);
            }
        } else if check_has_leaf(k) {
            let site = Site { contract: Some(ContractIx(c as u64)), ..Site::none() };
            return Err(
                Refusal::Failed {
                    rule: Rule::Contract,
                    cause: leaf_of_a_kernel(),
                    site,
                    values: Vec::new(),
                },
            );
        }
        c += 1;
    }
    Ok(())
}

/// Every unit of every plan meets what its copy asks, plan by plan.
fn check_plans(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] plan_copies_ok(*d, p),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
            forall|x: int| 0 <= x < p ==> #[trigger] plan_copies_ok(*d, x),
        decreases d.plans@.len() - p,
    {
        let mut u: usize = 0;
        while u < d.plans[p].units.len()
            invariant
                p < d.plans@.len(),
                u <= d.plans@[p as int].units@.len(),
                forall|x: int| 0 <= x < u ==> #[trigger] unit_judged(*d, p as int, x),
            decreases d.plans@[p as int].units@.len() - u,
        {
            *steps = steps.saturating_add(1);
            judge_unit(d, p, u, steps)?;
            u += 1;
        }
        assert(plan_copies_ok(*d, p as int));
        p += 1;
    }
    Ok(())
}

/// **The copy check** (`Rule::Contract`): every copy (a contract that names a peer, or a host copy)
/// has the copy form; in each plan, a peer copy meets `unit_copy_ok` and states only the integer
/// facts that `facts_ok` allows, and a host copy meets `host_copy_ok`. One pass over the contracts,
/// one over the plan units.
pub fn check_copies(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> copies_ok(*d),
{
    check_forms(d, steps)?;
    check_plans(d, steps)?;
    Ok(())
}

/// A contract of the copy form computes nothing.
pub proof fn lemma_form_no_body(k: ContractData)
    requires
        copy_form(k),
    ensures
        k.body@.len() == 0,
{
}

/// A launch names a peer only when its contract has no body (`copies_ok`: a peer contract is a
/// copy); the core's `peers_copy_only` follows (`core_clauses`).
pub proof fn lemma_peer_no_body(d: DeploymentData, c: int, j: int, l: int)
    requires
        copies_ok(d),
        0 <= c < d.contracts@.len(),
        0 <= j < d.contracts@[c].events@.len(),
        0 <= l < d.contracts@[c].events@[j].launches@.len(),
        d.contracts@[c].events@[j].launches@[l].peer is Some,
    ensures
        d.contracts@[c].body@.len() == 0,
{
    let k = d.contracts@[c];
    assert(names_peer(k));
    assert(is_copy(d.devices@, k));
    assert(copy_form(k));
}

/// **Contract `k` is a copy as plan `p` runs it**: its launch names a peer, so the runner performs
/// it as a vendor copy; the copy form; its ports inside the bytes it moves, its two ends on two
/// devices, a length that is never negative (`unit_copy_ok` in `p`'s frame); and an integer fact
/// after it only on an upload, one that loads a word of its source only as a word pair, or on a
/// copy to a host, of a word that arrives (`facts_ok`). The device rows speak of such a contract
/// without a declaration (`declared::declared_by`).
pub closed spec fn copy_in(d: DeploymentData, p: int, k: ContractData) -> bool {
    &&& names_peer(k)
    &&& copy_form(k)
    &&& unit_copy_ok(d.plans@[p].frame, k)
    &&& facts_ok(d.devices@, d.plans@[p].frame, k)
}

/// A unit whose contract has a launch that names a peer runs a copy (`copies_ok`).
pub proof fn lemma_peer_copy_in(d: DeploymentData, p: int, u: int, j: int, l: int)
    requires
        copies_ok(d),
        0 <= p < d.plans@.len(),
        0 <= u < d.plans@[p].units@.len(),
        d.plans@[p].units@[u].contract.0 < d.contracts@.len(),
        0 <= j < d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@.len(),
        0 <= l < d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[j].launches@.len(),
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[j].launches@[l].peer is Some,
    ensures
        copy_in(d, p, d.contracts@[d.plans@[p].units@[u].contract.0 as int]),
{
    let k = d.contracts@[d.plans@[p].units@[u].contract.0 as int];
    assert(names_peer(k));
    assert(is_copy(d.devices@, k));
    assert(plan_copies_ok(d, p));
    assert(unit_judged(d, p, u));
}

} // verus!
#[cfg(test)]
mod tests;

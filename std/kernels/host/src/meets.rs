//! **A run of the host slice kernel meets its contract** (core's `meets`), so the unit is the
//! engine's proved duty (`host_built_ok`), never a trusted row.
//!
//! `host_slice_spec` is the contract: one host launch; the input port is the whole weight (one
//! item, one member, `rows * columns` elements of `width` bytes from `src_at` in buffer `src`); the
//! body is the op that cuts the row by its sections (coral/section-slice, or coral/slice for a row
//! that is one section); the output is the part, contiguous from `dst_at` in buffer `dst`.
//! `lemma_host_slice_meets` proves that a run whose memory is what `slice_into` leaves
//! (`host_slice_run`) meets it, given that the plan's op row means that cut (`op_is_slice`).
//!
//! A unit with no op is a copy: the part keeps all of one row (`is_copy`), the body is empty and
//! the output is the input, as for any copy contract.
use crate::slice::HostSlice;
use coral_spec::execution::kernel_contract::{KernelId, RankId};
use coral_spec::model::eval::CodecId;
use coral_spec::model::graph::OpId;
use coral_spec::execution::memory::{BufferId, DeviceId};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::slice::{lemma_cuts_inside, lemma_part_byte, slice_byte, slice_elem},
    coral_math::index::lemma_index_digits,
    coral_op_dense::places::lemma_by_row_lens,
    coral_op_dense::sections::entries::{entry_of, lemma_runs_of_rows},
    coral_op_dense::sections::{runs_of_rows, section_start, section_taken, SectionRun},
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::{Scalar, Sem, Tensor},
    coral_spec::execution::plan_verifier::cells_in,
    coral_spec::execution::memory::{*, View},
    coral_spec::execution::run::event_writes_buffer,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;

verus! {

/// **One host slice unit, as its contract names it**: the part, the plan's op row, the weight's
/// codec, the launch's kernel, rank, host device and digest, and where the whole weight and the
/// part lie.
pub ghost struct HostSliceSpec {
    /// The part kept.
    pub slice: HostSlice,
    /// The op row of the cut; `None` for a copy.
    pub op: Option<OpId>,
    /// The weight's codec.
    pub codec: CodecId,
    /// The codec of what is written: a slice has the weight's own (`op_is_slice`).
    pub out_codec: CodecId,
    /// The host kernel's catalog entry.
    pub kernel: KernelId,
    /// The rank whose part it cuts.
    pub rank: RankId,
    /// The host device.
    pub host: DeviceId,
    /// The launch digest: the kernel's code digest, as the plan names it.
    pub digest: Seq<u8>,
    /// The whole weight's buffer.
    pub src: BufferId,
    /// The whole weight's first byte in it.
    pub src_at: nat,
    /// The part's buffer.
    pub dst: BufferId,
    /// The part's first byte in it.
    pub dst_at: nat,
    /// More numbers of the launch, behind the slice's, where the kernel does more than cut
    /// ([`scaled`], [`crate::made`]).
    pub more: Seq<nat>,
}

/// The constant `c`.
spec fn constant_linear(c: int) -> Linear {
    Linear { constant: c, terms: seq![], stride_terms: seq![] }
}

/// The constant `c`, reading no memory.
spec fn constant_affine(c: int) -> Affine {
    Affine { linear: constant_linear(c), words: seq![] }
}

/// The cell of element `pt[2]`: `width` bytes at `base + width * pt[2]` of buffer `b`.
spec fn elem_cell(b: BufferId, base: nat, width: nat) -> Cell {
    Cell {
        buffer: b,
        offset: Affine {
            linear: Linear {
                constant: base as int,
                terms: seq![(width as int, Var::Dim(DimId(2)))],
                stride_terms: seq![],
            },
            words: seq![],
        },
        dtype: DType { width },
    }
}

/// One item of one member of `n` elements of `width` bytes, element `e` in the cell at
/// `base + width * e` of `buffer`, decoded by `codec`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only spec functions build it"))]
ghost struct Flat {
    buffer: BufferId,
    base: nat,
    width: nat,
    n: nat,
    codec: CodecId,
}

/// The view of a flat layout.
spec fn flat_view(f: Flat) -> View {
    View {
        rank: 3,
        bounds: seq![constant_linear(1), constant_linear(1), constant_linear(f.n as int)],
        guards: seq![],
        cells: seq![elem_cell(f.buffer, f.base, f.width)],
        write_units: seq![elem_cell(f.buffer, f.base, f.width)],
        codec: f.codec,
        lane: constant_linear(0),
    }
}

/// The whole weight's layout.
spec fn src_flat(u: HostSliceSpec) -> Flat {
    Flat {
        buffer: u.src,
        base: u.src_at,
        width: u.slice.width as nat,
        n: u.slice.whole(),
        codec: u.codec,
    }
}

/// The part's layout.
spec fn dst_flat(u: HostSliceSpec) -> Flat {
    Flat {
        buffer: u.dst,
        base: u.dst_at,
        width: u.slice.width as nat,
        n: u.slice.part(),
        codec: u.out_codec,
    }
}

/// The point of element `e`: item 0, member 0.
spec fn element_point(e: int) -> Point {
    seq![0int, 0int, e]
}

/// The whole weight's view.
spec fn src_view(u: HostSliceSpec) -> View {
    flat_view(src_flat(u))
}

/// The part's view.
spec fn dst_view(u: HostSliceSpec) -> View {
    flat_view(dst_flat(u))
}

/// The value of the cut for the weight `t`: its runs of each row, as `coral/section-slice` says.
#[verifier::opaque]
pub open spec fn part_of(s: HostSlice, t: Tensor) -> Tensor {
    runs_of_rows(s.cuts(), s.rows as nat, s.columns as nat, t)
}

/// **The numbers that a slice's launch says.** A row that is one section: rows, columns, first,
/// count, width. Any other: rows, columns, width, then the size, the first and the count of each
/// section. So two slices never have the same launch ([`launch::lemma_launch_words_differ`]).
#[verifier::opaque]
pub open spec fn launch_words(s: HostSlice) -> Seq<nat> {
    let z = s.cuts();
    if z.len() == 1 {
        seq![s.rows as nat, s.columns as nat, z[0].first, z[0].count, s.width as nat]
    } else {
        seq![s.rows as nat, s.columns as nat, s.width as nat] + run_words(z)
    }
}

/// Three numbers for each section: its size, and the first and the count of its run.
#[verifier::opaque]
pub open spec fn run_words(z: Seq<SectionRun>) -> Seq<nat> {
    Seq::new(
        3 * z.len(),
        |i: int|
            if i % 3 == 0 {
                z[i / 3].width
            } else if i % 3 == 1 {
                z[i / 3].first
            } else {
                z[i / 3].count
            },
    )
}

/// The numbers behind the two first bytes: a slice's words and the unit's own, or a copy's byte
/// count (the one form of every copy's arguments).
spec fn unit_words(u: HostSliceSpec) -> Seq<nat> {
    if u.op is Some {
        launch_words(u.slice) + u.more
    } else {
        seq![u.slice.len()]
    }
}

/// The launch's arguments: source, then destination, then the unit's numbers as 8-byte scalars.
spec fn host_slots(u: HostSliceSpec) -> Seq<ArgSlot> {
    let src = ArgSlot::Ptr { buffer: u.src, offset: constant_affine(u.src_at as int) };
    let dst = ArgSlot::Ptr { buffer: u.dst, offset: constant_affine(u.dst_at as int) };
    seq![src, dst] + unit_words(u).map_values(
        |w: nat| ArgSlot::Scalar { value: constant_affine(w as int), width: 8 },
    )
}

/// **The contract of host slice unit `u`.**
#[verifier::opaque]
pub closed spec fn host_slice_spec(u: HostSliceSpec) -> KernelContract {
    let launch = Launch {
        kernel: u.kernel,
        rank: u.rank,
        device: u.host,
        digest: u.digest,
        grid: seq![],
        block: seq![],
        peer: None,
        slots: host_slots(u),
        comm: None,
    };
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![launch],
                preds: seq![],
                reads: seq![src_view(u)],
                writes: seq![dst_view(u)],
                int_pre: seq![],
                int_post: seq![],
            },
        ],
        items: constant_affine(1),
        inputs: seq![port(src_view(u), constant_affine(1))],
        body: match u.op {
            Some(op) => seq![
                BodyNode {
                    op,
                    args: seq![Operand::Input(0)],
                    len: constant_affine(u.slice.part() as int),
                },
            ],
            None => seq![],
        },
        outputs: seq![
            Output { view: dst_view(u), source: out_source(u), live: seq![], pin: no_pin() },
        ],
    }
}

/// The output's source: the body's value, or for a copy the input.
spec fn out_source(u: HostSliceSpec) -> Operand {
    if u.op is Some {
        Operand::Body(0)
    } else {
        Operand::Input(0)
    }
}

/// **The plan's op row `u.op` means the cut of the part**: for every weight of the whole array's
/// size the cut's value is an acceptable result. The check at open establishes it from the op table
/// (`HostKernelIn::means_by`).
#[verifier::opaque]
pub open spec fn op_is_slice(sem: Sem, u: HostSliceSpec) -> bool {
    &&& u.out_codec == u.codec
    &&& match u.op {
        Some(op) => u.slice.wf() ==> forall|t: Tensor|
            t.len() == u.slice.whole() ==> (sem.policy.rel)(
                op,
                seq![seq![t]],
                #[trigger] part_of(u.slice, t),
            ),
        None => true,
    }
}

/// A slice writes the numbers of the format that it reads.
pub proof fn lemma_one_format(sem: Sem, u: HostSliceSpec)
    requires
        op_is_slice(sem, u),
    ensures
        u.out_codec == u.codec,
{
    reveal(op_is_slice);
}

/// Byte `i` of the whole weight.
pub closed spec fn src_addr(u: HostSliceSpec, args: Args, i: int) -> Addr {
    addr_plus(args.base[u.src], u.src_at + i)
}

/// Byte `y` of the part.
pub closed spec fn dst_addr(u: HostSliceSpec, args: Args, y: int) -> Addr {
    addr_plus(args.base[u.dst], u.dst_at + y)
}

/// The bytes `lo .. lo + n` after `a`.
pub closed spec fn span(a: Addr, lo: int, n: int) -> ISet<Addr> {
    ISet::new(|x: Addr| x.device == a.device && a.offset + lo <= x.offset < a.offset + lo + n)
}

/// The body value a run of `u` has, from its entry memory `m0` under arguments `args`: the slice of
/// the decoded weight (none when it does not decode, and none for a copy).
pub closed spec fn host_slice_body(sem: Sem, u: HostSliceSpec, m0: Mem, args: Args) -> IMap<
    (int, int),
    Tensor,
> {
    match (u.op, item_inputs(sem.codecs, m0, args, host_slice_spec(u), 0)) {
        (Some(_), Some(ins)) => IMap::empty().insert((0int, 0int), part_of(u.slice, ins[0][0])),
        _ => IMap::empty(),
    }
}

/// **What unit `u` touched**: one event; at entry the whole weight's bytes are there; it loaded
/// only the weight, stored only the part, and changed nothing else.
#[verifier::opaque]
pub open spec fn host_touched(u: HostSliceSpec, ev: UnitEvent) -> bool {
    let (s, args) = (u.slice, ev.args);
    let (m0, m1) = (ev.events[0].m0, ev.events[0].m1);
    &&& ev.events.len() == 1
    &&& args.base.contains_key(u.src) && args.base.contains_key(u.dst)
    &&& forall|i: int|
        0 <= i < s.src_len() ==> #[trigger] m0.bytes.contains_key(src_addr(u, args, i))
    &&& ev.events[0].loads.subset_of(span(args.base[u.src], u.src_at as int, s.src_len() as int))
    &&& ev.events[0].stores.subset_of(span(args.base[u.dst], u.dst_at as int, s.len() as int))
    &&& same_outside(m0, m1, ev.events[0].stores)
}

/// **A run of host slice unit `u`**, as `slice_into` leaves memory: it touched the weight and the
/// part alone (`host_touched`); at exit part byte `y` is weight byte `slice_byte(y)`; its body
/// value is the slice of the decoded weight.
#[verifier::opaque]
pub open spec fn host_slice_run(sem: Sem, u: HostSliceSpec, ev: UnitEvent) -> bool {
    let (s, args) = (u.slice, ev.args);
    let (m0, m1) = (ev.events[0].m0, ev.events[0].m1);
    &&& host_touched(u, ev)
    &&& forall|y: int|
        0 <= y < s.len() ==> #[trigger] m1.bytes.contains_key(dst_addr(u, args, y))
            && m1.bytes[dst_addr(u, args, y)] == m0.bytes[src_addr(u, args, slice_byte(s, y))]
    &&& ev.body_values == host_slice_body(sem, u, ev.events[0].m0, ev.args)
}

/// **What a unit touched, from plain addresses**: `host_touched` stated with the whole weight at
/// `addr_plus(base[src], src_at)` and the part at `addr_plus(base[dst], dst_at)`, for a caller that
/// knows the two first bytes and not this file's names.
pub proof fn lemma_touched_intro(u: HostSliceSpec, ev: UnitEvent)
    requires
        ev.events.len() == 1,
        ev.args.base.contains_key(u.src) && ev.args.base.contains_key(u.dst),
        forall|i: int|
            0 <= i < u.slice.src_len() ==> #[trigger] ev.events[0].m0.bytes.contains_key(
                addr_plus(addr_plus(ev.args.base[u.src], u.src_at as int), i),
            ),
        ev.events[0].loads.subset_of(
            byte_range(addr_plus(ev.args.base[u.src], u.src_at as int), u.slice.src_len()),
        ),
        ev.events[0].stores.subset_of(
            byte_range(addr_plus(ev.args.base[u.dst], u.dst_at as int), u.slice.len()),
        ),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
    ensures
        host_touched(u, ev),
{
    reveal(host_touched);
    let (s, args) = (u.slice, ev.args);
    let (bs, bd) = (
        addr_plus(args.base[u.src], u.src_at as int),
        addr_plus(args.base[u.dst], u.dst_at as int),
    );
    assert forall|i: int|
        0 <= i < s.src_len() implies #[trigger] ev.events[0].m0.bytes.contains_key(
        src_addr(u, args, i),
    ) by {
        assert(src_addr(u, args, i) == addr_plus(bs, i));
    }
    assert(byte_range(bs, s.src_len()) =~= span(
        args.base[u.src],
        u.src_at as int,
        s.src_len() as int,
    ));
    assert(byte_range(bd, s.len()) =~= span(args.base[u.dst], u.dst_at as int, s.len() as int));
    assert(ev.events[0].loads.subset_of(
        span(args.base[u.src], u.src_at as int, s.src_len() as int),
    ));
    assert(ev.events[0].stores.subset_of(span(args.base[u.dst], u.dst_at as int, s.len() as int)));
}

/// **A run, from plain addresses**: `host_slice_run` stated with the whole weight at
/// `addr_plus(base[src], src_at)` and the part at `addr_plus(base[dst], dst_at)`, for a caller that
/// knows the two first bytes and not this file's names.
pub proof fn lemma_run_intro(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        ev.events.len() == 1,
        ev.args.base.contains_key(u.src) && ev.args.base.contains_key(u.dst),
        forall|i: int|
            0 <= i < u.slice.src_len() ==> #[trigger] ev.events[0].m0.bytes.contains_key(
                addr_plus(addr_plus(ev.args.base[u.src], u.src_at as int), i),
            ),
        forall|y: int|
            0 <= y < u.slice.len() ==> #[trigger] ev.events[0].m1.bytes.contains_key(
                addr_plus(addr_plus(ev.args.base[u.dst], u.dst_at as int), y),
            ) && ev.events[0].m1.bytes[addr_plus(
                addr_plus(ev.args.base[u.dst], u.dst_at as int),
                y,
            )] == ev.events[0].m0.bytes[addr_plus(
                addr_plus(ev.args.base[u.src], u.src_at as int),
                slice_byte(u.slice, y),
            )],
        ev.events[0].loads.subset_of(
            byte_range(addr_plus(ev.args.base[u.src], u.src_at as int), u.slice.src_len()),
        ),
        ev.events[0].stores.subset_of(
            byte_range(addr_plus(ev.args.base[u.dst], u.dst_at as int), u.slice.len()),
        ),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
        ev.body_values == host_slice_body(sem, u, ev.events[0].m0, ev.args),
    ensures
        host_slice_run(sem, u, ev),
{
    reveal(host_slice_run);
    lemma_touched_intro(u, ev);
    let (s, args) = (u.slice, ev.args);
    let (bs, bd) = (
        addr_plus(args.base[u.src], u.src_at as int),
        addr_plus(args.base[u.dst], u.dst_at as int),
    );
    assert forall|y: int| 0 <= y < s.len() implies #[trigger] ev.events[0].m1.bytes.contains_key(
        dst_addr(u, args, y),
    ) && ev.events[0].m1.bytes[dst_addr(u, args, y)] == ev.events[0].m0.bytes[src_addr(
        u,
        args,
        slice_byte(s, y),
    )] by {
        assert(dst_addr(u, args, y) == addr_plus(bd, y));
        assert(src_addr(u, args, slice_byte(s, y)) == addr_plus(bs, slice_byte(s, y)));
    }
}

/// A run of a slice touched its weight and its part.
proof fn lemma_touched(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        host_slice_run(sem, u, ev),
    ensures
        host_touched(u, ev),
{
    reveal(host_slice_run);
}

/// **The contract's shape**, for the lemmas below (the contract itself is opaque).
proof fn lemma_shape(u: HostSliceSpec)
    ensures
        ({
            let k = host_slice_spec(u);
            &&& k.events.len() == 1
            &&& k.events[0].reads == seq![src_view(u)] && k.events[0].writes == seq![dst_view(u)]
            &&& k.events[0].int_pre == Seq::<MemAssert>::empty() && k.events[0].int_post == Seq::<
                MemAssert,
            >::empty()
            &&& k.items == constant_affine(1)
            &&& k.inputs == seq![port(src_view(u), constant_affine(1))]
            &&& k.outputs == seq![
                Output { view: dst_view(u), source: out_source(u), live: seq![], pin: no_pin() },
            ]
            &&& u.op matches Some(op) ==> k.body == seq![
                BodyNode {
                    op,
                    args: seq![Operand::Input(0)],
                    len: constant_affine(u.slice.part() as int),
                },
            ]
            &&& u.op is None ==> k.body == Seq::<BodyNode>::empty()
        }),
{
    reveal(host_slice_spec);
}

/// The contract has one event.
proof fn lemma_one_event(u: HostSliceSpec)
    ensures
        host_slice_spec(u).events.len() == 1,
{
    reveal(host_slice_spec);
}

/// A point of a flat view is `[0, 0, e]` with `e < n`.
proof fn lemma_flat_point(m: Mem, args: Args, f: Flat, pt: Point)
    requires
        point_ok(m, args, flat_view(f), pt),
    ensures
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < f.n,
{
    let v = flat_view(f);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(1int));
    assert(eval_linear(args, pt, v.bounds[1]) == Some(1int));
    assert(eval_linear(args, pt, v.bounds[2]) == Some(f.n as int));
}

/// `[0, 0, e]` is a point of a flat view when `e < n`.
proof fn lemma_flat_in(m: Mem, args: Args, f: Flat, e: int)
    requires
        0 <= e < f.n,
    ensures
        point_ok(m, args, flat_view(f), element_point(e)),
{
    let v = flat_view(f);
    let pt = element_point(e);
    assert forall|k: int| 0 <= k < 3 implies match eval_linear(args, pt, #[trigger] v.bounds[k]) {
        Some(bd) => 0 <= pt[k] < bd,
        None => false,
    } by {
        assert(v.bounds[k] == constant_linear(
            if k == 2 {
                f.n as int
            } else {
                1
            },
        ));
    }
    assert(in_box(args, pt, v.rank, v.bounds));
    assert(guards_hold(m, args, pt, v.guards));
}

/// In a view of rank 3, the element at a point `[0, 0, e]` is read there.
proof fn lemma_rank3_elem(m: Mem, args: Args, v: View, e: int)
    requires
        v.rank == 3,
        point_ok(m, args, v, element_point(e)),
    ensures
        elem_point(m, args, v, 0, 0, e) == Some(element_point(e)),
{
    let pt = element_point(e);
    assert(at_ije(m, args, v, 0, 0, e, pt));
    assert(bounds_in_order(v));
    lemma_elem_point(m, args, v, 0, 0, e);
    let q = elem_point(m, args, v, 0, 0, e).unwrap();
    assert(at_ije(m, args, v, 0, 0, e, q));
    assert(q.len() == 3);
    assert(q =~= pt);
}

/// Element `e < n` of a flat view is at its point `[0, 0, e]`.
proof fn lemma_flat_elem(m: Mem, args: Args, f: Flat, e: int)
    requires
        0 <= e < f.n,
    ensures
        point_ok(m, args, flat_view(f), element_point(e)),
        elem_point(m, args, flat_view(f), 0, 0, e) == Some(element_point(e)),
{
    lemma_flat_in(m, args, f, e);
    lemma_rank3_elem(m, args, flat_view(f), e);
}

/// The cell of element `pt[2]` is at `base + width * pt[2]`.
proof fn lemma_flat_cell(m: Mem, args: Args, b: BufferId, base: nat, width: nat, pt: Point)
    requires
        args.base.contains_key(b),
        pt.len() == 3,
    ensures
        cell_addr(m, args, pt, elem_cell(b, base, width)) == Some(
            addr_plus(args.base[b], base + width * pt[2]),
        ),
{
    reveal_with_fuel(sum_terms, 2);
    let c = elem_cell(b, base, width);
    assert(sum_terms(args, pt, c.offset.linear.terms, 1) == Some(width * pt[2]));
    assert(eval_affine(m, args, pt, c.offset) == Some(base + width * pt[2]));
}

/// **An offset below `n` elements of `w` bytes splits** into element `e < n` and a byte inside it.
proof fn lemma_split_off(off: int, w: nat, n: nat) -> (e: int)
    requires
        w >= 1,
        0 <= off < n * w,
    ensures
        0 <= e < n,
        e * w <= off < e * w + w,
{
    let e = off / w as int;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(off, w as int);
    vstd::arithmetic::div_mod::lemma_mod_bound(off, w as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(off, w as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w as int, n as int);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(off, w as int, n as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w as int, e);
    e
}

/// Byte `x` of the whole weight is in the weight's view, at any memory.
proof fn lemma_src_byte(u: HostSliceSpec, args: Args, m: Mem, x: Addr)
    requires
        u.slice.width >= 1,
        args.base.contains_key(u.src),
        x.device == args.base[u.src].device,
        0 <= x.offset - (args.base[u.src].offset + u.src_at) < u.slice.whole()
            * u.slice.width as nat,
    ensures
        view_footprint(m, args, src_view(u)).contains(x),
{
    let s = u.slice;
    let (w, whole) = (s.width as nat, s.whole());
    let bin = args.base[u.src];
    let off = x.offset - (bin.offset + u.src_at);
    let e = lemma_split_off(off, w, whole);
    let pt = element_point(e);
    let vin = src_view(u);
    lemma_flat_elem(m, args, src_flat(u), e);
    lemma_cell_has(m, args, u.src, u.src_at, w, x, e);
    assert(vin.cells[0] == elem_cell(u.src, u.src_at, w));
    assert(cell_bytes(m, args, pt, vin.cells[0]).contains(x));
    assert(cells_bytes(m, args, pt, vin.cells).contains(x));
    assert(in_box(args, pt, vin.rank, vin.bounds) && guards_hold(m, args, pt, vin.guards));
}

/// A loaded byte lies in a cell of the weight's view.
proof fn lemma_load_in(u: HostSliceSpec, ev: UnitEvent, x: Addr)
    requires
        u.slice.width >= 1,
        host_touched(u, ev),
        ev.events[0].loads.contains(x),
    ensures
        view_footprint(ev.events[0].m0, ev.args, src_view(u)).contains(x),
{
    lemma_run_basics(u, ev);
    lemma_loads_span(u, ev, x);
    lemma_src_byte(u, ev.args, ev.events[0].m0, x);
}

/// A loaded byte is a byte of the whole weight: on its buffer's device, below
/// `rows * columns * width` from its start.
proof fn lemma_loads_span(u: HostSliceSpec, ev: UnitEvent, x: Addr)
    requires
        host_touched(u, ev),
        ev.events.len() == 1,
        ev.events[0].loads.contains(x),
    ensures
        x.device == ev.args.base[u.src].device,
        0 <= x.offset - (ev.args.base[u.src].offset + u.src_at) < u.slice.whole()
            * u.slice.width as nat,
{
    reveal(host_touched);
    reveal(HostSlice::src_len);
}

/// Byte `x`, `x.offset = base address + base + e * width + r` with `r < width`, is in element `e`'s
/// cell.
proof fn lemma_cell_has(m: Mem, args: Args, b: BufferId, base: nat, width: nat, x: Addr, e: int)
    requires
        args.base.contains_key(b),
        x.device == args.base[b].device,
        e * width <= x.offset - (args.base[b].offset + base) < e * width + width,
    ensures
        cell_bytes(m, args, element_point(e), elem_cell(b, base, width)).contains(x),
{
    lemma_flat_cell(m, args, b, base, width, element_point(e));
    vstd::arithmetic::mul::lemma_mul_is_commutative(width as int, e);
}

/// Byte `x` of the part is in the part's write units, at any memory.
proof fn lemma_dst_byte(u: HostSliceSpec, args: Args, m: Mem, x: Addr)
    requires
        u.slice.width >= 1,
        args.base.contains_key(u.dst),
        x.device == args.base[u.dst].device,
        0 <= x.offset - (args.base[u.dst].offset + u.dst_at) < u.slice.part()
            * u.slice.width as nat,
    ensures
        view_write_bytes(m, args, dst_view(u)).contains(x),
{
    let s = u.slice;
    let (w, part) = (s.width as nat, s.part());
    let off = x.offset - (args.base[u.dst].offset + u.dst_at);
    let e = lemma_split_off(off, w, part);
    let pt = element_point(e);
    let vout = dst_view(u);
    lemma_flat_elem(m, args, dst_flat(u), e);
    lemma_cell_has(m, args, u.dst, u.dst_at, w, x, e);
    assert(cell_bytes(m, args, pt, vout.write_units[0]).contains(x));
    assert(cells_bytes(m, args, pt, vout.write_units).contains(x));
}

/// A byte the part's write units may store, at any memory, is a byte of the part.
proof fn lemma_dst_byte_back(u: HostSliceSpec, args: Args, m: Mem, x: Addr)
    requires
        args.base.contains_key(u.dst),
        view_write_bytes(m, args, dst_view(u)).contains(x),
    ensures
        x.device == args.base[u.dst].device,
        0 <= x.offset - (args.base[u.dst].offset + u.dst_at) < u.slice.part()
            * u.slice.width as nat,
{
    let s = u.slice;
    let (w, part) = (s.width as nat, s.part());
    let v = dst_view(u);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
    lemma_flat_point(m, args, dst_flat(u), pt);
    let k = choose|k: int|
        0 <= k < v.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.write_units[k],
        ).contains(x);
    assert(v.write_units[k] == elem_cell(u.dst, u.dst_at, w));
    lemma_flat_cell(m, args, u.dst, u.dst_at, w, pt);
    let e = pt[2];
    vstd::arithmetic::mul::lemma_mul_is_commutative(w as int, e);
    vstd::arithmetic::mul::lemma_mul_inequality(e + 1, part as int, w as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w as int, e, 1);
}

/// A stored byte lies in a write unit of the part's view.
proof fn lemma_store_in(u: HostSliceSpec, ev: UnitEvent, x: Addr)
    requires
        u.slice.width >= 1,
        host_touched(u, ev),
        ev.events[0].stores.contains(x),
    ensures
        view_write_bytes(ev.events[0].m0, ev.args, dst_view(u)).contains(x),
{
    reveal(host_touched);
    reveal(HostSlice::len);
    let s = u.slice;
    lemma_dst_byte(u, ev.args, ev.events[0].m0, x);
}

/// The weight's view covers the whole weight, at any memory.
proof fn lemma_reads_cover(u: HostSliceSpec, args: Args, m: Mem)
    requires
        u.slice.width >= 1,
        args.base.contains_key(u.src),
    ensures
        byte_range(addr_plus(args.base[u.src], u.src_at as int), u.slice.src_len()).subset_of(
            view_footprint(m, args, src_view(u)),
        ),
{
    reveal(HostSlice::src_len);
    let s = u.slice;
    assert forall|x: Addr| #[trigger]
        byte_range(addr_plus(args.base[u.src], u.src_at as int), s.src_len()).contains(
            x,
        ) implies view_footprint(m, args, src_view(u)).contains(x) by {
        lemma_src_byte(u, args, m, x);
    }
}

/// The part's write units are exactly the part, at any memory.
proof fn lemma_writes_are(u: HostSliceSpec, args: Args, m: Mem)
    requires
        u.slice.width >= 1,
        args.base.contains_key(u.dst),
    ensures
        byte_range(addr_plus(args.base[u.dst], u.dst_at as int), u.slice.len()) == view_write_bytes(
            m,
            args,
            dst_view(u),
        ),
{
    reveal(HostSlice::len);
    let s = u.slice;
    let part = byte_range(addr_plus(args.base[u.dst], u.dst_at as int), s.len());
    assert forall|x: Addr| #[trigger]
        part.contains(x) == view_write_bytes(m, args, dst_view(u)).contains(x) by {
        if part.contains(x) {
            lemma_dst_byte(u, args, m, x);
        }
        if view_write_bytes(m, args, dst_view(u)).contains(x) {
            lemma_dst_byte_back(u, args, m, x);
        }
    }
    assert(part =~= view_write_bytes(m, args, dst_view(u)));
}

/// **What a slice reads and may store, at any memory** (`HostKernel::lemma_fits`): one event with
/// no integer assertions, whose read views cover the whole weight and whose write views are exactly
/// the part.
pub proof fn lemma_host_slice_fits(u: HostSliceSpec, args: Args, m: Mem)
    requires
        u.slice.width >= 1,
        args.base.contains_key(u.src) && args.base.contains_key(u.dst),
    ensures
        host_slice_spec(u).events.len() == 1,
        host_slice_spec(u).events[0].int_pre.len() == 0 && host_slice_spec(
            u,
        ).events[0].int_post.len() == 0,
        byte_range(addr_plus(args.base[u.src], u.src_at as int), u.slice.src_len()).subset_of(
            views_footprint(m, args, host_slice_spec(u).events[0].reads),
        ),
        byte_range(addr_plus(args.base[u.dst], u.dst_at as int), u.slice.len())
            == views_write_bytes(m, args, host_slice_spec(u).events[0].writes),
        forall|b: BufferId| #[trigger]
            event_writes_buffer(host_slice_spec(u).events[0], b) ==> b == u.dst,
{
    lemma_shape(u);
    let e = host_slice_spec(u).events[0];
    assert forall|b: BufferId| #[trigger] event_writes_buffer(e, b) implies b == u.dst by {
        reveal(event_writes_buffer);
        let k = choose|k: int|
            0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, b);
        assert(e.writes[k] == dst_view(u));
    }
    lemma_reads_cover(u, args, m);
    lemma_writes_are(u, args, m);
    assert forall|x: Addr| #[trigger]
        view_footprint(m, args, src_view(u)).contains(x) implies views_footprint(
        m,
        args,
        e.reads,
    ).contains(x) by {
        assert(e.reads[0] == src_view(u));
    }
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, e.writes).contains(x) == view_write_bytes(
            m,
            args,
            dst_view(u),
        ).contains(x) by {
        assert(e.writes[0] == dst_view(u));
    }
    assert(views_write_bytes(m, args, e.writes) =~= view_write_bytes(m, args, dst_view(u)));
}

/// **The event stays physically safe**: loads in the weight, stores in the part, nothing else
/// changed.
proof fn lemma_event(u: HostSliceSpec, ev: UnitEvent)
    requires
        u.slice.width >= 1,
        host_touched(u, ev),
    ensures
        event_ok(host_slice_spec(u).events[0], ev.args, ev.events[0]),
{
    lemma_shape(u);
    let (k, se, args) = (host_slice_spec(u), ev.events[0], ev.args);
    assert forall|x: Addr| se.loads.contains(x) implies #[trigger] views_footprint(
        se.m0,
        args,
        k.events[0].reads,
    ).contains(x) by {
        lemma_load_in(u, ev, x);
        assert(k.events[0].reads[0] == src_view(u));
    }
    assert forall|x: Addr| se.stores.contains(x) implies #[trigger] views_write_bytes(
        se.m0,
        args,
        k.events[0].writes,
    ).contains(x) by {
        lemma_store_in(u, ev, x);
        assert(k.events[0].writes[0] == dst_view(u));
    }
    reveal(host_touched);
}

/// **Weight element `e` decodes at `[0, 0, e]` to the tensor's element**, when the port's member is
/// tensor `t`.
proof fn lemma_input_elem(sem: Sem, u: HostSliceSpec, ev: UnitEvent, t: Tensor, e: int)
    requires
        member_tensor(sem.codecs, entry(ev), ev.args, host_slice_spec(u).inputs[0], 0, 0) == Some(
            t,
        ),
        0 <= e < t.len(),
        t.len() == u.slice.whole(),
    ensures
        view_scalar(sem.codecs, entry(ev), ev.args, src_view(u), element_point(e)) == Some(
            Scalar::Finite(t[e]),
        ),
{
    lemma_shape(u);
    let (args, m0, port0) = (ev.args, entry(ev), host_slice_spec(u).inputs[0]);
    let (w, whole) = (u.slice.width as nat, u.slice.whole());
    lemma_flat_elem(m0, args, src_flat(u), e);
    assert(member_len(args, src_view(u), 0, 0) == whole);
    assert(!zero_at(m0, args, port0, element_point(e)));
    assert(elem_at(sem.codecs, m0, args, port0, 0, 0, e) matches Some(Scalar::Finite(_)));
}

/// The weight's port has one member of `rows * columns` elements.
proof fn lemma_port_shape(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    ensures
        member_count(entry(ev), ev.args, host_slice_spec(u).inputs[0], 0) == 1,
        member_len(ev.args, src_view(u), 0, 0) == u.slice.whole(),
{
    lemma_shape(u);
    lemma_no_pin();
}

/// **The weight's decoded tensor**: when item 0's inputs decode, they are the one tensor `t`, whose
/// element `e` is the finite value decoded at `[0, 0, e]` of the weight's view.
proof fn lemma_inputs(sem: Sem, u: HostSliceSpec, ev: UnitEvent) -> (t: Tensor)
    requires
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
    ensures
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) == Some(seq![seq![t]]),
        member_tensor(sem.codecs, entry(ev), ev.args, host_slice_spec(u).inputs[0], 0, 0) == Some(
            t,
        ),
        t.len() == u.slice.whole(),
        forall|e: int|
            0 <= e < t.len() ==> #[trigger] view_scalar(
                sem.codecs,
                entry(ev),
                ev.args,
                src_view(u),
                element_point(e),
            ) == Some(Scalar::Finite(t[e])),
{
    lemma_shape(u);
    let (k, args, m0) = (host_slice_spec(u), ev.args, entry(ev));
    let (w, whole) = (u.slice.width as nat, u.slice.whole());
    let port0 = k.inputs[0];
    lemma_port_shape(sem, u, ev);
    let ins = item_inputs(sem.codecs, m0, args, k, 0).unwrap();
    assert(port_tensors(sem.codecs, m0, args, port0, 0) is Some);
    assert(member_tensor(sem.codecs, m0, args, port0, 0, 0) is Some);
    let t = member_tensor(sem.codecs, m0, args, port0, 0, 0).unwrap();
    let pts = port_tensors(sem.codecs, m0, args, port0, 0).unwrap();
    assert(pts =~= seq![t]);
    assert(ins =~= seq![seq![t]]);
    assert forall|e: int| 0 <= e < t.len() implies #[trigger] view_scalar(
        sem.codecs,
        m0,
        args,
        src_view(u),
        element_point(e),
    ) == Some(Scalar::Finite(t[e])) by {
        lemma_input_elem(sem, u, ev, t, e);
    }
    t
}

/// **Element `e` of the cut of `t` is element `slice_elem(e)` of `t`.**
proof fn lemma_value(s: HostSlice, t: Tensor, e: int)
    requires
        s.wf(),
        t.len() == s.whole(),
        0 <= e < s.part(),
    ensures
        part_of(s, t).len() == s.part(),
        part_of(s, t)[e] == t[slice_elem(s, e)],
{
    reveal(part_of);
    reveal(slice_elem);
    reveal(HostSlice::kept);
    lemma_by_row_lens();
    lemma_cuts_inside(s);
    lemma_index_digits(e as nat, s.rows as nat, s.kept());
    lemma_runs_of_rows(
        s.cuts(),
        s.rows as nat,
        s.columns as nat,
        t,
        (e / s.kept() as int) as nat,
        (e % s.kept() as int) as nat,
    );
}

/// **Byte `bb` of part element `e` at exit is byte `bb` of its source element at entry.**
proof fn lemma_byte(sem: Sem, u: HostSliceSpec, ev: UnitEvent, e: int, bb: int)
    requires
        u.slice.wf(),
        host_slice_run(sem, u, ev),
        0 <= e < u.slice.part(),
        0 <= bb < u.slice.width,
    ensures
        ({
            let (args, w, g) = (ev.args, u.slice.width as int, slice_elem(u.slice, e));
            let a_out = addr_plus(addr_plus(args.base[u.dst], u.dst_at + w * e), bb);
            let a_in = addr_plus(addr_plus(args.base[u.src], u.src_at + w * g), bb);
            &&& ev.events[0].m1.bytes.contains_key(a_out) && ev.events[0].m0.bytes.contains_key(
                a_in,
            )
            &&& ev.events[0].m1.bytes[a_out] == ev.events[0].m0.bytes[a_in]
        }),
{
    reveal(host_slice_run);
    reveal(host_touched);
    let (s, args, w, g) = (u.slice, ev.args, u.slice.width as int, slice_elem(u.slice, e));
    lemma_part_byte(s, e, bb);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, e);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, g);
    assert(addr_plus(addr_plus(args.base[u.dst], u.dst_at + w * e), bb) == dst_addr(
        u,
        args,
        e * w + bb,
    ));
    assert(addr_plus(addr_plus(args.base[u.src], u.src_at + w * g), bb) == src_addr(
        u,
        args,
        g * w + bb,
    ));
    assert(ev.events[0].m1.bytes.contains_key(dst_addr(u, args, e * w + bb)));
    assert(ev.events[0].m0.bytes.contains_key(src_addr(u, args, g * w + bb)));
}

/// The run's single event and its two buffers' addresses.
proof fn lemma_run_basics(u: HostSliceSpec, ev: UnitEvent)
    requires
        host_touched(u, ev),
    ensures
        ev.events.len() == 1,
        entry(ev) == ev.events[0].m0 && exit(ev) == ev.events[0].m1,
        ev.args.base.contains_key(u.src) && ev.args.base.contains_key(u.dst),
{
    reveal(host_touched);
}

/// **The part element's cell bytes at exit are its source element's cell bytes at entry**, all
/// initialized.
proof fn lemma_read_same(sem: Sem, u: HostSliceSpec, ev: UnitEvent, e: int)
    requires
        u.slice.wf(),
        host_slice_run(sem, u, ev),
        0 <= e < u.slice.part(),
    ensures
        ({
            let (args, w, g) = (ev.args, u.slice.width as nat, slice_elem(u.slice, e));
            let a_out = addr_plus(args.base[u.dst], u.dst_at + w * e);
            let a_in = addr_plus(args.base[u.src], u.src_at + w * g);
            &&& read_bytes(ev.events[0].m1, a_out, w) is Some
            &&& read_bytes(ev.events[0].m1, a_out, w) == read_bytes(ev.events[0].m0, a_in, w)
        }),
{
    let (args, w, g) = (ev.args, u.slice.width as nat, slice_elem(u.slice, e));
    let (m0, m1) = (ev.events[0].m0, ev.events[0].m1);
    let a_out = addr_plus(args.base[u.dst], u.dst_at + w * e);
    let a_in = addr_plus(args.base[u.src], u.src_at + w * g);
    assert forall|bb: int| 0 <= bb < w implies m1.bytes.contains_key(
        #[trigger] addr_plus(a_out, bb),
    ) && m0.bytes.contains_key(addr_plus(a_in, bb)) && m1.bytes[addr_plus(a_out, bb)]
        == m0.bytes[addr_plus(a_in, bb)] by {
        lemma_byte(sem, u, ev, e, bb);
    }
    assert forall|bb: int| 0 <= bb < w implies #[trigger] m0.bytes.contains_key(
        addr_plus(a_in, bb),
    ) by {
        assert(m1.bytes.contains_key(addr_plus(a_out, bb)));
    }
    assert(Seq::new(w, |kk: int| m1.bytes[addr_plus(a_out, kk)]) =~= Seq::new(
        w,
        |kk: int| m0.bytes[addr_plus(a_in, kk)],
    ));
}

/// **A one-cell view with lane 0 decodes its cell's bytes**, when they are initialized.
proof fn lemma_one_cell(sem: Sem, m: Mem, args: Args, v: View, pt: Point)
    requires
        v.cells.len() == 1,
        v.lane == constant_linear(0),
        cell_value(m, args, pt, v.cells[0]) is Some,
    ensures
        view_scalar(sem.codecs, m, args, v, pt) == Some(
            (sem.codecs.decode)(v.codec, 0, seq![cell_value(m, args, pt, v.cells[0]).unwrap()]),
        ),
{
    assert(eval_linear(args, pt, constant_linear(0)) == Some(0int));
    assert(forall|kk: int|
        0 <= kk < v.cells.len() ==> (#[trigger] cell_value(m, args, pt, v.cells[kk])) is Some);
    assert(Seq::new(v.cells.len(), |kk: int| cell_value(m, args, pt, v.cells[kk]).unwrap())
        =~= seq![cell_value(m, args, pt, v.cells[0]).unwrap()]);
}

/// **Part element `e` at exit decodes as weight element `slice_elem(e)` at entry**: the same bytes,
/// the same codec.
proof fn lemma_out_elem(sem: Sem, u: HostSliceSpec, ev: UnitEvent, e: int)
    requires
        u.slice.wf(),
        u.out_codec == u.codec,
        host_slice_run(sem, u, ev),
        0 <= e < u.slice.part(),
    ensures
        view_scalar(sem.codecs, exit(ev), ev.args, dst_view(u), element_point(e)) == view_scalar(
            sem.codecs,
            entry(ev),
            ev.args,
            src_view(u),
            element_point(slice_elem(u.slice, e)),
        ),
{
    lemma_touched(sem, u, ev);
    lemma_run_basics(u, ev);
    let (s, args, m0, m1) = (u.slice, ev.args, ev.events[0].m0, ev.events[0].m1);
    let w = s.width as nat;
    let g = slice_elem(s, e);
    lemma_cuts_inside(s);
    lemma_part_byte(s, e, 0);
    let (pt, pin) = (element_point(e), element_point(g));
    let a_out = addr_plus(args.base[u.dst], u.dst_at + w * e);
    let a_in = addr_plus(args.base[u.src], u.src_at + w * g);
    lemma_read_same(sem, u, ev, e);
    let (vin, vout) = (src_view(u), dst_view(u));
    lemma_flat_cell(m1, args, u.dst, u.dst_at, w, pt);
    lemma_flat_cell(m0, args, u.src, u.src_at, w, pin);
    assert(cell_value(m1, args, pt, vout.cells[0]) == read_bytes(m1, a_out, w));
    assert(cell_value(m0, args, pin, vin.cells[0]) == read_bytes(m0, a_in, w));
    lemma_one_cell(sem, m1, args, vout, pt);
    lemma_one_cell(sem, m0, args, vin, pin);
}

/// **A point of the part at exit holds the slice's element there.**
proof fn lemma_out_point(sem: Sem, u: HostSliceSpec, ev: UnitEvent, t: Tensor, pt: Point)
    requires
        u.slice.wf(),
        u.out_codec == u.codec,
        host_slice_run(sem, u, ev),
        t.len() == u.slice.whole(),
        forall|e: int|
            0 <= e < t.len() ==> #[trigger] view_scalar(
                sem.codecs,
                entry(ev),
                ev.args,
                src_view(u),
                element_point(e),
            ) == Some(Scalar::Finite(t[e])),
        point_ok(exit(ev), ev.args, dst_view(u), pt),
    ensures
        pt.len() == 3 && pt[1] == 0,
        0 <= pt[2] < part_of(u.slice, t).len(),
        view_scalar(sem.codecs, exit(ev), ev.args, dst_view(u), pt) == Some(
            Scalar::Finite(part_of(u.slice, t)[pt[2]]),
        ),
{
    let s = u.slice;
    lemma_flat_point(exit(ev), ev.args, dst_flat(u), pt);
    let e = pt[2];
    assert(pt =~= element_point(e));
    lemma_value(s, t, e);
    lemma_out_elem(sem, u, ev, e);
    lemma_cuts_inside(s);
    lemma_part_byte(s, e, 0);
}

/// A part has an element.
proof fn lemma_part_some(s: HostSlice)
    requires
        s.wf(),
    ensures
        s.part() >= 1,
{
    reveal(HostSlice::wf);
    lemma_cuts_inside(s);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(s.rows as int, s.kept() as int);
}

/// **Item 0 of a slice is correct** when its inputs decode: its body value is the slice, related by
/// the op, and the part holds it at exit.
proof fn lemma_item(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        u.slice.wf(),
        u.op is Some,
        op_is_slice(sem, u),
        host_slice_run(sem, u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
    ensures
        item_ok(sem, host_slice_spec(u), ev, 0),
{
    lemma_shape(u);
    lemma_one_format(sem, u);
    let (s, k, args) = (u.slice, host_slice_spec(u), ev.args);
    let part = s.part();
    let t = lemma_inputs(sem, u, ev);
    let ins = seq![seq![t]];
    lemma_part_some(s);
    lemma_value(s, t, 0);
    let val = part_of(s, t);
    assert(ev.body_values == IMap::empty().insert((0int, 0int), val)) by {
        reveal(host_slice_run);
    }
    assert(body_ins(k, ev, ins, 0, 0) =~= ins);
    assert((sem.policy.rel)(u.op.unwrap(), ins, val)) by {
        reveal(op_is_slice);
    }
    assert(body_len(entry(ev), args, k, 0, 0) == Some(part as int));
    let out = k.outputs[0];
    assert(operand_vals(k, ev, ins, 0, out.source) == seq![val]);
    assert forall|pt: Point| #[trigger]
        point_ok(exit(ev), args, out.view, pt) && pt.len() >= 3 && pt[0] == 0 implies {
        &&& 0 <= pt[1] < seq![val].len()
        &&& 0 <= pt[2] < seq![val][pt[1]].len()
        &&& view_scalar(sem.codecs, exit(ev), args, out.view, pt) == Some(
            Scalar::Finite(seq![val][pt[1]][pt[2]]),
        )
    } by {
        lemma_out_point(sem, u, ev, t, pt);
    }
    assert(output_stored(
        sem.codecs,
        exit(ev),
        args,
        out,
        0,
        operand_vals(k, ev, ins, 0, out.source),
    ));
}

/// For a copy, part element `e` is weight element `e`, and the part is as long as the weight.
proof fn lemma_copy_elem(s: HostSlice, e: int)
    requires
        s.wf() && s.is_copy(),
        0 <= e < s.part(),
    ensures
        slice_elem(s, e) == e,
        s.part() == s.whole(),
{
    reveal(HostSlice::is_copy);
    reveal(HostSlice::kept);
    reveal(slice_elem);
    reveal_with_fuel(section_start, 2);
    reveal_with_fuel(section_taken, 2);
    reveal_with_fuel(entry_of, 2);
    vstd::arithmetic::mul::lemma_mul_basics(s.columns as int);
    vstd::arithmetic::div_mod::lemma_small_mod(e as nat, s.columns as nat);
    vstd::arithmetic::div_mod::lemma_basic_div(e, s.columns as int);
}

/// **For a copy, part byte `y` is source byte `y`**, and there are as many of them.
pub(crate) proof fn lemma_copy_bytes(s: HostSlice)
    requires
        s.wf() && s.is_copy(),
    ensures
        s.len() == s.src_len(),
        forall|y: int| 0 <= y < s.len() ==> #[trigger] slice_byte(s, y) == y,
{
    reveal(HostSlice::len);
    reveal(HostSlice::src_len);
    let w = s.width as int;
    assert(w >= 1) by {
        reveal(HostSlice::wf);
    }
    assert(s.part() == s.whole()) by {
        reveal(HostSlice::is_copy);
        reveal(HostSlice::kept);
        reveal_with_fuel(section_taken, 2);
    }
    assert forall|y: int| 0 <= y < s.len() implies #[trigger] slice_byte(s, y) == y by {
        reveal(slice_byte);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(y, w);
        vstd::arithmetic::div_mod::lemma_multiply_divide_lt(y, w, s.part() as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(y, w);
        vstd::arithmetic::mul::lemma_mul_is_commutative(y / w, w);
        lemma_copy_elem(s, y / w);
    }
}

/// **A point of a copy's output at exit holds the input's element there**, for any tensor `t` the
/// input decodes to.
proof fn lemma_copy_point(sem: Sem, u: HostSliceSpec, ev: UnitEvent, t: Tensor, pt: Point)
    requires
        u.slice.wf() && u.slice.is_copy(),
        u.out_codec == u.codec,
        host_slice_run(sem, u, ev),
        t.len() == u.slice.whole(),
        forall|e: int|
            0 <= e < t.len() ==> #[trigger] view_scalar(
                sem.codecs,
                entry(ev),
                ev.args,
                src_view(u),
                element_point(e),
            ) == Some(Scalar::Finite(t[e])),
        point_ok(exit(ev), ev.args, dst_view(u), pt),
    ensures
        pt.len() == 3 && pt[1] == 0,
        0 <= pt[2] < t.len(),
        view_scalar(sem.codecs, exit(ev), ev.args, dst_view(u), pt) == Some(
            Scalar::Finite(t[pt[2]]),
        ),
{
    lemma_flat_point(exit(ev), ev.args, dst_flat(u), pt);
    let e = pt[2];
    assert(pt =~= element_point(e));
    lemma_copy_elem(u.slice, e);
    lemma_out_elem(sem, u, ev, e);
}

/// **Every point of a copy's output holds the input's member**, element by element, whenever the
/// member decodes.
proof fn lemma_copy_exact(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        u.slice.wf() && u.slice.is_copy(),
        u.op is None,
        u.out_codec == u.codec,
        host_slice_run(sem, u, ev),
    ensures
        copies_exact(sem.codecs, host_slice_spec(u), ev, 0),
{
    lemma_shape(u);
    lemma_port_shape(sem, u, ev);
    let k = host_slice_spec(u);
    let port0 = k.inputs[0];
    assert forall|o: int, pt: Point|
        #![trigger point_ok(exit(ev), ev.args, k.outputs[o].view, pt)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ) && pt.len() >= 3 && pt[0] == 0 && 0 <= pt[1] < member_count(
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            0,
        ) && member_tensor(
            sem.codecs,
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            0,
            pt[1],
        ) is Some implies {
        let t = member_tensor(
            sem.codecs,
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            0,
            pt[1],
        ).unwrap();
        &&& 0 <= pt[2] < t.len()
        &&& view_scalar(sem.codecs, exit(ev), ev.args, k.outputs[o].view, pt) == Some(
            Scalar::Finite(t[pt[2]]),
        )
    } by {
        assert(o == 0 && copy_source(k, o) == 0 && pt[1] == 0);
        let t = member_tensor(sem.codecs, entry(ev), ev.args, port0, 0, 0).unwrap();
        assert(t.len() == u.slice.whole());
        assert forall|e: int| 0 <= e < t.len() implies #[trigger] view_scalar(
            sem.codecs,
            entry(ev),
            ev.args,
            src_view(u),
            element_point(e),
        ) == Some(Scalar::Finite(t[e])) by {
            lemma_input_elem(sem, u, ev, t, e);
        }
        lemma_copy_point(sem, u, ev, t, pt);
    }
}

/// **Item 0 of a copy is correct** when its input decodes: the output holds it at exit.
proof fn lemma_copy_item(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        u.slice.wf() && u.slice.is_copy(),
        u.op is None,
        u.out_codec == u.codec,
        host_slice_run(sem, u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
    ensures
        item_ok(sem, host_slice_spec(u), ev, 0),
{
    lemma_shape(u);
    let (k, args) = (host_slice_spec(u), ev.args);
    let t = lemma_inputs(sem, u, ev);
    let ins = seq![seq![t]];
    let out = k.outputs[0];
    assert(operand_vals(k, ev, ins, 0, out.source) == seq![t]);
    assert forall|pt: Point| #[trigger]
        point_ok(exit(ev), args, out.view, pt) && pt.len() >= 3 && pt[0] == 0 implies {
        &&& 0 <= pt[1] < seq![t].len()
        &&& 0 <= pt[2] < seq![t][pt[1]].len()
        &&& view_scalar(sem.codecs, exit(ev), args, out.view, pt) == Some(
            Scalar::Finite(seq![t][pt[1]][pt[2]]),
        )
    } by {
        lemma_copy_point(sem, u, ev, t, pt);
    }
    assert(output_stored(
        sem.codecs,
        exit(ev),
        args,
        out,
        0,
        operand_vals(k, ev, ins, 0, out.source),
    ));
}

/// **Every item meets the value half**: there is one, item 0, which is correct when it does not
/// fault, and copies exactly when it is a copy.
proof fn lemma_items(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        u.slice.wf(),
        u.op is None ==> u.slice.is_copy(),
        op_is_slice(sem, u),
        host_slice_run(sem, u, ev),
    ensures
        item_count(entry(ev), ev.args, host_slice_spec(u)) == 1,
        !item_faulted(sem.codecs, host_slice_spec(u), ev, 0) && mirrors_agree(
            sem.codecs,
            host_slice_spec(u),
            ev,
            0,
        ) ==> item_ok(sem, host_slice_spec(u), ev, 0),
        copies_exact(sem.codecs, host_slice_spec(u), ev, 0),
{
    lemma_shape(u);
    lemma_one_format(sem, u);
    let k = host_slice_spec(u);
    assert(item_count(entry(ev), ev.args, k) == 1);
    if u.op is Some {
        if item_inputs(sem.codecs, entry(ev), ev.args, k, 0) is Some {
            lemma_item(sem, u, ev);
        }
        assert(copies_exact(sem.codecs, k, ev, 0));
    } else {
        if item_inputs(sem.codecs, entry(ev), ev.args, k, 0) is Some {
            lemma_copy_item(sem, u, ev);
        }
        lemma_copy_exact(sem, u, ev);
    }
}

/// **A run of host slice unit `u` meets its contract.**
pub proof fn lemma_host_slice_meets(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        u.slice.wf(),
        u.op is None ==> u.slice.is_copy(),
        op_is_slice(sem, u),
        host_slice_run(sem, u, ev),
    ensures
        meets(host_slice_spec(u), sem, ev),
{
    lemma_one_event(u);
    lemma_cuts_inside(u.slice);
    lemma_touched(sem, u, ev);
    lemma_run_basics(u, ev);
    lemma_event(u, ev);
    lemma_items(sem, u, ev);
    lemma_meets_one(sem, host_slice_spec(u), ev);
}

/// **A cut of numbers stores numbers**: each element of the part is one of the weight's.
pub proof fn lemma_host_slice_numbers(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        u.slice.wf(),
        u.out_codec == u.codec,
        host_slice_run(sem, u, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, host_slice_spec(u), 0) is Some,
    ensures
        !output_nonfinite(sem.codecs, host_slice_spec(u), ev, 0),
{
    lemma_shape(u);
    let k = host_slice_spec(u);
    let t = lemma_inputs(sem, u, ev);
    if output_nonfinite(sem.codecs, k, ev, 0) {
        let (o, pt) = choose|o: int, pt: Point|
            0 <= o < k.outputs.len() && #[trigger] point_ok(
                exit(ev),
                ev.args,
                k.outputs[o].view,
                pt,
            ) && pt.len() >= 1 && pt[0] == 0 && view_scalar(
                sem.codecs,
                exit(ev),
                ev.args,
                k.outputs[o].view,
                pt,
            ) == Some(Scalar::NonFinite);
        assert(k.outputs[o].view == dst_view(u));
        lemma_out_point(sem, u, ev, t, pt);
        assert(false);
    }
}

/// A slice's contract has one item.
pub proof fn lemma_host_slice_one_item(sem: Sem, u: HostSliceSpec, ev: UnitEvent)
    requires
        u.slice.wf(),
        u.op is None ==> u.slice.is_copy(),
        op_is_slice(sem, u),
        host_slice_run(sem, u, ev),
    ensures
        item_count(entry(ev), ev.args, host_slice_spec(u)) == 1,
{
    lemma_items(sem, u, ev);
}

} // verus!
pub mod data;
pub mod launch;
pub mod made;
pub mod scaled;
mod intro;
#[cfg(verus_keep_ghost)]
use intro::lemma_meets_one;

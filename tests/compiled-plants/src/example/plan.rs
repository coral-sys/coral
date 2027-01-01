//! The plan: three units, five buffers, and that it is sealed (`seal_physical`).
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// The bytes of buffer `b`: 0 the kept array, 1 the result, 2 the table on the device, 3 the
/// staging slot and 4 the outbox on the host. The slot and the outbox differ in size, so no upload
/// could send the outbox back.
pub(crate) open spec fn len_of(b: nat) -> nat {
    if b == 0 || b == 2 || b == 3 {
        8
    } else {
        4
    }
}

/// Where buffer `b` lies.
pub(crate) open spec fn home(b: nat) -> DeviceId {
    if b < 3 {
        chip()
    } else {
        host()
    }
}

/// Each buffer has an allocation of its own.
pub(crate) open spec fn frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 5,
            |a: AllocId| AllocFrame { device: home(a.0), tiles: seq![linear(len_of(a.0) as int)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 5,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// The buffers whose addresses unit `u`'s call receives.
pub(crate) open spec fn handed(u: nat) -> Seq<nat> {
    if u == 0 {
        seq![3nat, 2]
    } else if u == 1 {
        seq![0nat, 2, 1]
    } else {
        seq![1nat, 4]
    }
}

/// A pointer to the start of buffer `b`.
pub(crate) open spec fn pointer(b: nat) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(b), offset: constant(0) }
}

/// The last word of a copy: its length.
pub(crate) open spec fn length(u: nat) -> Seq<ArgSlot> {
    if u == 1 {
        Seq::empty()
    } else {
        seq![ArgSlot::Scalar { value: constant(len_of(handed(u)[1]) as int), width: 8 }]
    }
}

/// Unit `u`'s launch: 0 the upload, 1 the program, 2 the read. The two copies name the host, and
/// receive a source, a destination and a length.
pub(crate) open spec fn call_of(u: nat) -> Launch {
    Launch {
        slots: handed(u).map_values(|b: nat| pointer(b)) + length(u),
        peer: if u == 1 {
            None
        } else {
            Some(host())
        },
        ..launch(u as u8, 0)
    }
}

/// What unit `u` reads.
pub(crate) open spec fn reads_of(u: nat) -> Seq<View> {
    if u == 0 {
        seq![read(3, 0, 8)]
    } else if u == 1 {
        seq![read(2, 0, 8), read(0, 0, 8)]
    } else {
        seq![read(1, 0, 4)]
    }
}

/// What unit `u` writes: the program page 1 of the kept array, and the whole result.
pub(crate) open spec fn writes_of(u: nat) -> Seq<View> {
    if u == 0 {
        seq![written(2, 0, 8)]
    } else if u == 1 {
        seq![written(0, 2, 2), written(1, 0, 4)]
    } else {
        seq![written(4, 0, 4)]
    }
}

/// Unit `u`'s event.
pub(crate) open spec fn event_at(u: nat) -> AtomicEvent {
    AtomicEvent {
        launches: seq![call_of(u)],
        preds: Seq::empty(),
        reads: reads_of(u),
        writes: writes_of(u),
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// Unit `u` names buffer `b`.
pub(crate) open spec fn uses(u: nat, b: nat) -> bool {
    if u == 0 {
        b == 2 || b == 3
    } else if u == 1 {
        b < 3
    } else {
        b == 1 || b == 4
    }
}

/// Unit `u` writes buffer `b`.
pub(crate) open spec fn fills(u: nat, b: nat) -> bool {
    if u == 0 {
        b == 2
    } else if u == 1 {
        b < 2
    } else {
        b == 4
    }
}

/// The deployment: one plan of the three units in a row, on a host and the device.
pub(crate) open spec fn sealed_plan() -> Deployment {
    let plan = ExecutionPlan {
        units: Seq::new(
            3,
            |u: int| Unit { contract: ContractId(u as nat), binding: arbitrary(), stream: 0 },
        ),
        streams: 1,
        sync: ISet::new(|p: (nat, nat)| p.0 < p.1 < 3),
        entry: Seq::empty(),
        exit: Seq::empty(),
        frame: frame(),
    };
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::new(|c: ContractId| c.0 < 3, |c: ContractId| contract(event_at(c.0))),
        plans: seq![plan],
        devices: seq![
            DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
            DeviceInfo { node: 0, kind: DeviceKind::Device { backend: seq!['t'] }, ordinal: 0 },
        ],
    }
}

/// What the plan's units are.
pub(crate) proof fn lemma_units(u: int)
    requires
        0 <= u < 3,
    ensures
        contract_of(sealed_plan(), 0, u) == contract(event_at(u as nat)),
        contract_of(sealed_plan(), 0, u).events.len() == 1,
        contract_of(sealed_plan(), 0, u).events[0] == event_at(u as nat),
        event_at(u as nat).launches[0].device == chip() && event_at(
            u as nat,
        ).launches[0].comm is None,
        !is_host(sealed_plan().devices, chip()) && is_host(sealed_plan().devices, host()),
{
    assert(sealed_plan().plans[0].units[u].contract == ContractId(u as nat));
}

/// A view of one point over constant cells names the buffers of its cells, and loads no word.
proof fn lemma_one_cell(b: nat, from: int, len: nat, x: BufferId)
    ensures
        view_touches(read(b, from, len), x) <==> x == BufferId(b),
        view_touches(written(b, from, len), x) <==> x == BufferId(b),
        cells_in(written(b, from, len).write_units, x) <==> x == BufferId(b),
        cells_in(read(b, from, len).cells, x) <==> x == BufferId(b),
        !view_loads(read(b, from, len), x) && !view_loads(written(b, from, len), x),
{
    let cs = piece_cells(b, from, len);
    assert(cs[0].buffer == BufferId(b) && cs[0].offset.words.len() == 0);
    assert(!affine_uses_buffer(cs[0].offset, x));
    assert(cells_touch(cs, x) <==> x == BufferId(b));
    assert(cells_in(cs, x) <==> x == BufferId(b));
    let none = Seq::<Cell>::empty();
    assert(!cells_touch(none, x) && !cells_in(none, x));
}

/// Which buffers unit `u` names and writes.
pub(crate) proof fn lemma_uses(u: nat, x: BufferId)
    requires
        u < 3,
    ensures
        event_touches(event_at(u), x) <==> uses(u, x.0),
        event_accesses(event_at(u), x) <==> uses(u, x.0),
        event_writes_buffer(event_at(u), x) <==> fills(u, x.0),
        !event_states(event_at(u), x),
        forall|k: int| 0 <= k < reads_of(u).len() ==> !#[trigger] view_loads(reads_of(u)[k], x),
        forall|k: int| 0 <= k < writes_of(u).len() ==> !#[trigger] view_loads(writes_of(u)[k], x),
{
    reveal(event_writes_buffer);
    let e = event_at(u);
    assert(x == BufferId(x.0));
    if u == 0 {
        lemma_one_cell(3, 0, 8, x);
        lemma_one_cell(2, 0, 8, x);
        assert(e.reads[0] == read(3, 0, 8) && e.writes[0] == written(2, 0, 8));
    } else if u == 1 {
        lemma_one_cell(2, 0, 8, x);
        lemma_one_cell(0, 0, 8, x);
        lemma_one_cell(0, 2, 2, x);
        lemma_one_cell(1, 0, 4, x);
        assert(e.reads[0] == read(2, 0, 8) && e.reads[1] == read(0, 0, 8));
        assert(e.writes[0] == written(0, 2, 2) && e.writes[1] == written(1, 0, 4));
    } else {
        lemma_one_cell(1, 0, 4, x);
        lemma_one_cell(4, 0, 4, x);
        assert(e.reads[0] == read(1, 0, 4) && e.writes[0] == written(4, 0, 4));
    }
    assert(event_touches(e, x) <==> uses(u, x.0));
    if event_accesses(e, x) {
        lemma_access_touches(e, x);
    }
    if event_touches(e, x) {
        lemma_touch_accesses(e, x);
    }
}

/// The bytes of buffer `b`, at arguments that fit.
pub(crate) proof fn lemma_buffer(args: Args, b: nat)
    requires
        b < 5,
        args.base.contains_key(BufferId(b)),
    ensures
        buffer_span(args, frame(), frame().buffers[BufferId(b)]) == Some((0int, len_of(b) as int)),
        buffer_bytes(args, frame(), BufferId(b)) == byte_range(args.base[BufferId(b)], len_of(b)),
{
    let tiles = seq![linear(len_of(b) as int)];
    assert(frame().allocs[AllocId(b)].tiles == tiles);
    reveal_with_fuel(tile_offset, 2);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, Seq::empty(), tiles[0]) == Some(len_of(b) as int));
    assert(tile_offset(args, tiles, 0) == Some(0int));
    assert(tile_offset(args, tiles, 1) == Some(len_of(b) as int));
}

/// A piece of a buffer lies in the buffer, read or written, and its addresses need no word.
proof fn lemma_piece_in(args: Args, m: Mem, b: nat, from: int, len: nat)
    requires
        b < 5,
        args.base.contains_key(BufferId(b)),
        0 <= from,
        from + len <= len_of(b),
    ensures
        view_footprint(m, args, read(b, from, len)).subset_of(
            buffer_bytes(args, frame(), BufferId(b)),
        ),
        view_write_bytes(m, args, written(b, from, len)).subset_of(
            buffer_bytes(args, frame(), BufferId(b)),
        ),
        view_defined(m, args, read(b, from, len)) && view_defined(m, args, written(b, from, len)),
{
    lemma_buffer(args, b);
    lemma_piece_writes(m, args, b, from, len);
    lemma_piece_reads(m, args, b, from, len);
}

/// What `lemma_in_buffers` says of unit `u`.
pub(crate) open spec fn in_buffers(args: Args, m: Mem, u: nat) -> bool {
    &&& forall|x: Addr| #[trigger]
        views_footprint(m, args, event_at(u).reads).contains(x) ==> exists|b: BufferId|
            b.0 < 5 && uses(u, b.0) && #[trigger] buffer_bytes(args, frame(), b).contains(x)
    &&& forall|x: Addr| #[trigger]
        views_write_bytes(m, args, event_at(u).writes).contains(x) ==> exists|b: BufferId|
            b.0 < 5 && fills(u, b.0) && #[trigger] buffer_bytes(args, frame(), b).contains(x)
    &&& views_defined(m, args, event_at(u).reads) && views_defined(m, args, event_at(u).writes)
}

/// A unit that reads buffer `b` and writes buffer `b2`, each as one piece.
proof fn lemma_copy_in_buffers(args: Args, m: Mem, u: nat, b: nat, b2: nat)
    requires
        (u == 0 && b == 3 && b2 == 2) || (u == 2 && b == 1 && b2 == 4),
        forall|b: BufferId| b.0 < 5 ==> #[trigger] args.base.contains_key(b),
    ensures
        in_buffers(args, m, u),
{
    let len = len_of(b);
    assert(BufferId(b).0 < 5 && BufferId(b2).0 < 5);
    assert(reads_of(u) == seq![read(b, 0, len)] && writes_of(u) == seq![written(b2, 0, len)]);
    lemma_piece_in(args, m, b, 0, len);
    lemma_piece_in(args, m, b2, 0, len);
    let bytes = buffer_bytes(args, frame(), BufferId(b));
    let bytes2 = buffer_bytes(args, frame(), BufferId(b2));
    assert forall|x: Addr|
        views_footprint(m, args, event_at(u).reads).contains(x) implies bytes.contains(x) by {}
    assert forall|x: Addr|
        views_write_bytes(m, args, event_at(u).writes).contains(x) implies bytes2.contains(x) by {}
}

/// What the program reads is of the table and the kept array.
proof fn lemma_program_reads(args: Args, m: Mem, x: Addr)
    requires
        args.base.contains_key(BufferId(0)) && args.base.contains_key(BufferId(2)),
        views_footprint(m, args, event_at(1).reads).contains(x),
    ensures
        exists|b: BufferId|
            b.0 < 5 && uses(1, b.0) && #[trigger] buffer_bytes(args, frame(), b).contains(x),
{
    lemma_two_reads(m, args, read(2, 0, 8), read(0, 0, 8));
    lemma_piece_in(args, m, 2, 0, 8);
    lemma_piece_in(args, m, 0, 0, 8);
    let b = if buffer_bytes(args, frame(), BufferId(2)).contains(x) {
        BufferId(2)
    } else {
        BufferId(0)
    };
    assert(buffer_bytes(args, frame(), b).contains(x));
}

/// What the program writes is of the kept array and the result.
proof fn lemma_program_writes(args: Args, m: Mem, x: Addr)
    requires
        args.base.contains_key(BufferId(0)) && args.base.contains_key(BufferId(1)),
        views_write_bytes(m, args, event_at(1).writes).contains(x),
    ensures
        exists|b: BufferId|
            b.0 < 5 && fills(1, b.0) && #[trigger] buffer_bytes(args, frame(), b).contains(x),
{
    lemma_two_writes(m, args, written(0, 2, 2), written(1, 0, 4));
    lemma_piece_in(args, m, 0, 2, 2);
    lemma_piece_in(args, m, 1, 0, 4);
    let b = if buffer_bytes(args, frame(), BufferId(0)).contains(x) {
        BufferId(0)
    } else {
        BufferId(1)
    };
    assert(buffer_bytes(args, frame(), b).contains(x));
}

/// The program, which reads and writes two buffers each.
proof fn lemma_program_in_buffers(args: Args, m: Mem)
    requires
        forall|b: BufferId| b.0 < 5 ==> #[trigger] args.base.contains_key(b),
    ensures
        in_buffers(args, m, 1),
{
    assert(args.base.contains_key(BufferId(0)) && args.base.contains_key(BufferId(1))
        && args.base.contains_key(BufferId(2)));
    let e = event_at(1);
    assert(views_defined(m, args, e.reads) && views_defined(m, args, e.writes)) by {
        lemma_piece_in(args, m, 2, 0, 8);
        lemma_piece_in(args, m, 0, 0, 8);
        lemma_piece_in(args, m, 0, 2, 2);
        lemma_piece_in(args, m, 1, 0, 4);
    }
    assert forall|x: Addr| #[trigger] views_footprint(m, args, e.reads).contains(x) implies exists|
        b: BufferId,
    |
        b.0 < 5 && uses(1, b.0) && #[trigger] buffer_bytes(args, frame(), b).contains(x) by {
        lemma_program_reads(args, m, x);
    }
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, e.writes).contains(x) implies exists|b: BufferId|
        b.0 < 5 && fills(1, b.0) && #[trigger] buffer_bytes(args, frame(), b).contains(x) by {
        lemma_program_writes(args, m, x);
    }
}

/// The bytes that unit `u` reads and writes are of buffers that it names and writes.
pub(crate) proof fn lemma_in_buffers(args: Args, m: Mem, u: nat)
    requires
        u < 3,
        forall|b: BufferId| b.0 < 5 ==> #[trigger] args.base.contains_key(b),
    ensures
        in_buffers(args, m, u),
{
    if u == 0 {
        lemma_copy_in_buffers(args, m, 0, 3, 2);
    } else if u == 1 {
        lemma_program_in_buffers(args, m);
    } else {
        lemma_copy_in_buffers(args, m, 2, 1, 4);
    }
}

/// No unit reads a word to know where it reads or writes.
pub(crate) proof fn lemma_no_words(args: Args, m: Mem, u: nat)
    requires
        u < 3,
    ensures
        pre_tables(m, args, event_at(u)) == ISet::<Addr>::empty(),
        asserts_footprint(m, args, event_at(u).int_post) == ISet::<Addr>::empty(),
        views_index_words(args, event_at(u).writes) == ISet::<Addr>::empty(),
        asserts_footprint(m, args, event_at(u).int_pre) == ISet::<Addr>::empty(),
{
    let e = event_at(u);
    assert forall|k: int, b: BufferId| 0 <= k < e.reads.len() implies !#[trigger] view_loads(
        e.reads[k],
        b,
    ) by {
        lemma_uses(u, b);
    }
    assert forall|k: int, b: BufferId| 0 <= k < e.writes.len() implies !#[trigger] view_loads(
        e.writes[k],
        b,
    ) by {
        lemma_uses(u, b);
    }
    lemma_no_index_words(e.reads);
    lemma_no_index_words(e.writes);
    assert(views_index_words(args, e.writes) =~= ISet::<Addr>::empty());
    assert(asserts_footprint(m, args, e.int_pre) =~= ISet::<Addr>::empty());
    assert(asserts_footprint(m, args, e.int_post) =~= ISet::<Addr>::empty());
    assert(pre_tables(m, args, e) =~= ISet::<Addr>::empty());
}

/// Neighbouring units meet: the later one reads what the earlier one writes.
proof fn lemma_neighbours_meet(u: nat)
    requires
        u < 2,
    ensures
        plan_hb(sealed_plan(), 0, u as int, 0, u as int + 1, 0),
{
    let b = if u == 0 {
        BufferId(2)
    } else {
        BufferId(1)
    };
    lemma_units(u as int);
    lemma_units(u as int + 1);
    lemma_uses(u, b);
    lemma_uses(u + 1, b);
    let (e, e2) = (event_at(u), event_at(u + 1));
    assert(launched_on(e, chip()) && launched_on(e2, chip())) by {
        assert(e.launches[0].device == chip() && e2.launches[0].device == chip());
    }
    assert(events_meet(frame(), e, e2)) by {
        reveal(events_meet);
        reveal(share_card);
        reveal(stores_where_read);
        reveal(tiles_meet);
        assert(may_touch(e2, chip()));
        assert(tiles_meet(frame(), b, b));
    }
    assert(sealed_plan().plans[0].sync.contains((u, (u + 1) as nat)));
}

/// Two units that the plan leaves unordered share no byte that one of them writes.
proof fn lemma_accesses()
    ensures
        plan_accesses_safe(sealed_plan()),
{
    reveal(plan_accesses_safe);
    let d = sealed_plan();
    assert(events_within_buffers(d)) by {
        assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
            0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
                && args_ok(d, q, args) && ints_hold(
                contract_of(d, q, u).events[j].int_pre,
                m,
                args,
            ) implies #[trigger] event_within_buffers(d, q, u, j, args, m) by {
            assert(q == 0);
            lemma_units(u);
            lemma_fits(args);
            lemma_in_buffers(args, m, u as nat);
        }
    }
    assert(unordered_spare_index_words(d)) by {
        assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
            args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
                contract_of(d, q, u).events[j],
                m1,
                args,
            ) implies #[trigger] spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2) by {
            assert(q == 0);
            lemma_units(u2);
            lemma_no_words(args, m2, u2 as nat);
        }
    }
    assert(unordered_writes_disjoint(d)) by {
        assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
            args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
                contract_of(d, q, u).events[j],
                m1,
                args,
            ) && facts_place(
                contract_of(d, q, u2).events[j2],
                m2,
                args,
            ) implies #[trigger] writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2) by {
            assert(q == 0);
            lemma_units(u);
            lemma_units(u2);
            lemma_neighbours_meet(0);
            lemma_neighbours_meet(1);
            assert((u == 0 && u2 == 2) || (u == 2 && u2 == 0));
            lemma_apart_units(args, m1, m2, u as nat, u2 as nat);
        }
    }
}

/// Arguments that fit give each buffer a place.
pub(crate) proof fn lemma_fits(args: Args)
    requires
        args_ok(sealed_plan(), 0, args),
    ensures
        forall|b: BufferId| b.0 < 5 ==> #[trigger] args.base.contains_key(b),
        forall|b: BufferId, b2: BufferId|
            b.0 < 5 && b2.0 < 5 && b != b2 ==> (#[trigger] buffer_bytes(args, frame(), b)).disjoint(
                #[trigger] buffer_bytes(args, frame(), b2),
            ),
{
    let f = frame();
    assert(sealed_plan().plans[0].frame == f);
    assert forall|b: BufferId| b.0 < 5 implies #[trigger] args.base.contains_key(b) by {
        assert(f.buffers.contains_key(b));
    }
    assert forall|b: BufferId, b2: BufferId| b.0 < 5 && b2.0 < 5 && b != b2 implies (
    #[trigger] buffer_bytes(args, f, b)).disjoint(#[trigger] buffer_bytes(args, f, b2)) by {
        assert(f.buffers.contains_key(b) && f.buffers.contains_key(b2));
        assert(f.buffers[b].alloc != f.buffers[b2].alloc);
    }
}

/// The upload and the read name no buffer in common.
proof fn lemma_apart_units(args: Args, m1: Mem, m2: Mem, u: nat, u2: nat)
    requires
        args_ok(sealed_plan(), 0, args),
        (u == 0 && u2 == 2) || (u == 2 && u2 == 0),
    ensures
        views_write_bytes(m1, args, event_at(u).writes).disjoint(
            views_footprint(m2, args, event_at(u2).reads),
        ),
        views_write_bytes(m1, args, event_at(u).writes).disjoint(
            views_write_bytes(m2, args, event_at(u2).writes),
        ),
{
    lemma_fits(args);
    lemma_in_buffers(args, m1, u);
    lemma_in_buffers(args, m2, u2);
    let w = views_write_bytes(m1, args, event_at(u).writes);
    assert forall|x: Addr| w.contains(x) implies !views_footprint(
        m2,
        args,
        event_at(u2).reads,
    ).contains(x) && !views_write_bytes(m2, args, event_at(u2).writes).contains(x) by {
        let b = choose|b: BufferId|
            b.0 < 5 && fills(u, b.0) && #[trigger] buffer_bytes(args, frame(), b).contains(x);
        if views_footprint(m2, args, event_at(u2).reads).contains(x) {
            let b2 = choose|b2: BufferId|
                b2.0 < 5 && uses(u2, b2.0) && #[trigger] buffer_bytes(args, frame(), b2).contains(
                    x,
                );
            assert(b != b2);
        }
        if views_write_bytes(m2, args, event_at(u2).writes).contains(x) {
            let b2 = choose|b2: BufferId|
                b2.0 < 5 && fills(u2, b2.0) && #[trigger] buffer_bytes(args, frame(), b2).contains(
                    x,
                );
            assert(b != b2);
        }
    }
}

/// Each launch gets the addresses of the buffers that its event names, on its device or its peer.
proof fn lemma_launches()
    ensures
        events_touch_own_devices(sealed_plan()),
{
    let d = sealed_plan();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {
        lemma_units(u);
        let k = contract(event_at(u as nat));
        assert(k.items.words.len() == 0);
        assert forall|b: BufferId| !#[trigger] contract_cites(k, b) by {
            assert(!affine_uses_buffer(k.items, b));
        }
        assert forall|b: BufferId| !#[trigger] contract_stores(k, b) by {}
    }
    assert forall|q: int, u: int, j: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() implies event_on_devices(
        d.plans[q].frame,
        #[trigger] contract_of(d, q as nat, u).events[j],
    ) && contract_of(d, q as nat, u).events[j].launches.len() > 0 && event_launches_ok(
        d.devices,
        d.plans[q].frame,
        contract_of(d, q as nat, u).events[j],
    ) by {
        lemma_units(u);
        lemma_launch_right(u as nat);
    }
}

/// Unit `u`'s launch.
proof fn lemma_launch_right(u: nat)
    requires
        u < 3,
    ensures
        event_on_devices(frame(), event_at(u)),
        event_launches_ok(sealed_plan().devices, frame(), event_at(u)),
{
    lemma_units(u as int);
    let (e, f) = (event_at(u), frame());
    let l = e.launches[0];
    assert(launched_on(e, chip()));
    assert(u != 1 ==> l.peer == Some(host()));
    assert forall|b: BufferId| b.0 < 5 implies #[trigger] buffer_device(f, b) == home(b.0) by {}
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, buffer_device(f, b)) by {
        lemma_uses(u, b);
    }
    assert forall|b: BufferId| #[trigger] event_states(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, buffer_device(f, b)) by {
        lemma_uses(u, b);
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies slot_names(e, f, b) by {
        lemma_uses(u, b);
        reveal(slot_names);
        let s = if u == 0 {
            if b.0 == 3 {
                0int
            } else {
                1int
            }
        } else if u == 1 {
            if b.0 == 0 {
                0int
            } else if b.0 == 2 {
                1int
            } else {
                2int
            }
        } else {
            if b.0 == 1 {
                0int
            } else {
                1int
            }
        };
        assert(handed(u)[s] == b.0);
        assert(l.slots[s] == pointer(b.0));
        assert(e.launches[0].slots[s] is Ptr && reaches(l, buffer_device(f, b)));
    }
    assert forall|s: int| 0 <= s < handed(u).len() implies #[trigger] l.slots[s] == pointer(
        handed(u)[s],
    ) && uses(u, handed(u)[s]) && handed(u)[s] < 5 by {}
    assert forall|s: int| handed(u).len() <= s < l.slots.len() implies #[trigger] l.slots[s]
        == length(u)[0] && u != 1 by {}
    assert forall|s: int| 0 <= s < handed(u).len() implies event_accesses(
        e,
        BufferId(#[trigger] handed(u)[s]),
    ) by {
        lemma_uses(u, BufferId(handed(u)[s]));
    }
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
}

/// **The plan is sealed.**
pub(crate) proof fn lemma_sealed()
    ensures
        seal_physical(sealed_plan()),
{
    let d = sealed_plan();
    lemma_units(0);
    lemma_units(1);
    lemma_units(2);
    lemma_accesses();
    lemma_launches();
    assert(plans_have_contracts(d)) by {
        assert forall|q: int, u: int|
            0 <= q < d.plans.len() && 0 <= u
                < d.plans[q].units.len() implies d.contracts.contains_key(
            #[trigger] d.plans[q].units[u].contract,
        ) by {}
    }
    assert(plans_forward(d) && plans_closed(d)) by {
        assert forall|c: ContractId| #[trigger]
            d.contracts.contains_key(c) implies d.contracts[c].events.len() == 1
            && d.contracts[c].events[0].preds.len() == 0 by {}
    }
    assert(reaching_defs_ok(d)) by {
        lemma_no_facts();
    }
    assert(devices_ok(d)) by {
        reveal(devices_ok);
        assert(d.devices[0].kind is Host && !(d.devices[1].kind is Host));
        assert forall|q: int, u: int, j: int, l: int|
            0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
                d,
                q as nat,
                u,
            ).events.len() && 0 <= l < contract_of(
                d,
                q as nat,
                u,
            ).events[j].launches.len() implies {
            let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
            launch.device.0 < d.devices.len() && (launch.peer matches Some(p) ==> p.0
                < d.devices.len())
        } by {
            lemma_units(u);
        }
    }
    assert(joints_plain(d)) by {
        reveal(joints_plain);
        assert forall|q: nat, u: int, j: int| #[trigger]
            plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(
            d,
            q,
            u,
        ).events[j].launches.len() <= 1 by {
            lemma_units(u);
        }
    }
    assert(collectives_call_every_device(d)) by {
        assert forall|q: nat, u: int, j: int| #[trigger]
            plan_event(d, q, u, j) && q < d.plans.len() implies one_launch_each(
            contract_of(d, q, u).events[j],
        ) && event_comm(contract_of(d, q, u).events[j]) is None by {
            lemma_units(u);
            lemma_lone_launch(contract_of(d, q, u).events[j]);
        }
        lemma_comms_whole(d, ISet::empty());
    }
}

/// No event asks a fact and no unit takes a value, so each has its source.
proof fn lemma_no_facts()
    ensures
        reaching_defs_ok(sealed_plan()),
{
    let d = sealed_plan();
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(
        d,
        q,
        u,
    ).events[j].int_pre.len() == 0 by {
        lemma_units(u);
    }
    assert(int_facts_sourced(d));
    assert(reaching_defs_int_ok(d)) by {
        assert forall|st: PlanInvocation| #[trigger]
            invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(d, st)
                && events_physical_ok(d, st) implies events_int_pre(d, st) && int_exit_holds(
            d,
            st,
        ) by {
            assert forall|u: int, j: int|
                0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies ints_hold(
                contract_of(d, st.plan, u).events[j].int_pre,
                (#[trigger] st.units[u].events[j]).m0,
                st.args,
            ) by {
                lemma_units(u);
            }
        }
    }
    assert(reaching_values_ok(d)) by {
        assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
            reach_premises(d, w, st, env) implies st.plan == 0 && st.units.len() == 3 by {}
        assert forall|u: int| 0 <= u < 3 implies (#[trigger] contract_of(d, 0, u)).inputs.len()
            == 0 by {
            lemma_units(u);
        }
    }
}

} // verus!

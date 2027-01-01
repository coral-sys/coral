//! **The plan**: four units in a row, each moving the same four bytes one buffer on. Buffer 0 is a
//! weight as the host was given it, 1 the staging slot, 2 the bytes on the device and 3 the outbox
//! on the host.
//!
//! | Unit | Runs on | What it does | Reads | Writes |
//! | --- | --- | --- | --- | --- |
//! | 0 | the host | fills the slot with the weight | 0 | 1 |
//! | 1 | the device | the upload | 1 | 2 |
//! | 2 | the device | the read-back | 2 | 3 |
//! | 3 | the host | reads the outbox | 3 | |
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::example::plan::pointer;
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
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// Where buffer `b` lies.
pub(crate) open spec fn home(b: nat) -> DeviceId {
    if b == 2 {
        chip()
    } else {
        host()
    }
}

/// Where unit `u` runs.
pub(crate) open spec fn runs_on(u: nat) -> DeviceId {
    if u == 1 || u == 2 {
        chip()
    } else {
        host()
    }
}

/// Four bytes for each buffer, each in an allocation of its own.
pub(crate) open spec fn frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 4,
            |a: AllocId| AllocFrame { device: home(a.0), tiles: seq![linear(4)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 4,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// The words of unit `u`'s call: a copy gets its source, its destination and its length; the host's
/// own work gets none.
pub(crate) open spec fn slots_of(u: nat) -> Seq<ArgSlot> {
    if u == 1 || u == 2 {
        seq![pointer(u), pointer(u + 1), ArgSlot::Scalar { value: constant(4), width: 8 }]
    } else {
        Seq::empty()
    }
}

/// Unit `u`'s launch.
pub(crate) open spec fn call_of(u: nat) -> Launch {
    Launch {
        device: runs_on(u),
        slots: slots_of(u),
        peer: if u == 1 || u == 2 {
            Some(host())
        } else {
            None
        },
        ..launch(u as u8, 0)
    }
}

/// What unit `u` writes.
pub(crate) open spec fn writes_of(u: nat) -> Seq<View> {
    if u < 3 {
        seq![written(u + 1, 0, 4)]
    } else {
        Seq::empty()
    }
}

/// Unit `u`'s event.
pub(crate) open spec fn event_at(u: nat) -> AtomicEvent {
    AtomicEvent {
        launches: seq![call_of(u)],
        preds: Seq::empty(),
        reads: seq![read(u, 0, 4)],
        writes: writes_of(u),
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// Unit `u` names buffer `b`.
pub(crate) open spec fn uses(u: nat, b: nat) -> bool {
    b == u || (u < 3 && b == u + 1)
}

/// The deployment: the one plan, on a host and the device.
pub(crate) open spec fn hosted_plan() -> Deployment {
    let plan = ExecutionPlan {
        units: Seq::new(
            4,
            |u: int| Unit { contract: ContractId(u as nat), binding: arbitrary(), stream: 0 },
        ),
        streams: 1,
        sync: ISet::new(|p: (nat, nat)| p.0 < p.1 < 4),
        entry: Seq::empty(),
        exit: Seq::empty(),
        frame: frame(),
    };
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::new(|c: ContractId| c.0 < 4, |c: ContractId| contract(event_at(c.0))),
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
        0 <= u < 4,
    ensures
        contract_of(hosted_plan(), 0, u) == contract(event_at(u as nat)),
        contract_of(hosted_plan(), 0, u).events.len() == 1,
        contract_of(hosted_plan(), 0, u).events[0] == event_at(u as nat),
        event_at(u as nat).launches.len() == 1 && event_at(u as nat).launches[0] == call_of(
            u as nat,
        ),
        !is_host(hosted_plan().devices, chip()) && is_host(hosted_plan().devices, host()),
{
    assert(hosted_plan().plans[0].units[u].contract == ContractId(u as nat));
}

/// A view of one point over constant cells names the buffers of its cells, and loads no word.
proof fn lemma_one_cell(b: nat, x: BufferId)
    ensures
        view_touches(read(b, 0, 4), x) <==> x == BufferId(b),
        view_touches(written(b, 0, 4), x) <==> x == BufferId(b),
        cells_in(written(b, 0, 4).write_units, x) <==> x == BufferId(b),
        cells_in(read(b, 0, 4).cells, x) <==> x == BufferId(b),
        !view_loads(read(b, 0, 4), x) && !view_loads(written(b, 0, 4), x),
{
    let cs = piece_cells(b, 0, 4);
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
        u < 4,
    ensures
        event_touches(event_at(u), x) <==> uses(u, x.0),
        event_accesses(event_at(u), x) <==> uses(u, x.0),
        event_writes_buffer(event_at(u), x) <==> u < 3 && x.0 == u + 1,
        !event_states(event_at(u), x),
        forall|k: int|
            0 <= k < event_at(u).reads.len() ==> !#[trigger] view_loads(event_at(u).reads[k], x),
        forall|k: int| 0 <= k < writes_of(u).len() ==> !#[trigger] view_loads(writes_of(u)[k], x),
{
    reveal(event_writes_buffer);
    let e = event_at(u);
    assert(x == BufferId(x.0));
    lemma_one_cell(u, x);
    lemma_one_cell(u + 1, x);
    assert(e.reads[0] == read(u, 0, 4));
    if u < 3 {
        assert(e.writes[0] == written(u + 1, 0, 4));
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
        b < 4,
        args.base.contains_key(BufferId(b)),
    ensures
        buffer_span(args, frame(), frame().buffers[BufferId(b)]) == Some((0int, 4int)),
        buffer_bytes(args, frame(), BufferId(b)) == byte_range(args.base[BufferId(b)], 4),
{
    let tiles = seq![linear(4)];
    assert(frame().allocs[AllocId(b)].tiles == tiles);
    reveal_with_fuel(tile_offset, 2);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, Seq::empty(), tiles[0]) == Some(4int));
    assert(tile_offset(args, tiles, 0) == Some(0int));
    assert(tile_offset(args, tiles, 1) == Some(4int));
}

/// The bytes that unit `u` reads and writes are its two buffers, whole, at any memory.
pub(crate) proof fn lemma_moves(args: Args, m: Mem, u: nat)
    requires
        u < 4,
        args.base.contains_key(BufferId(u)),
        u < 3 ==> args.base.contains_key(BufferId(u + 1)),
    ensures
        views_footprint(m, args, event_at(u).reads) == byte_range(args.base[BufferId(u)], 4),
        views_write_bytes(m, args, event_at(u).writes) == if u < 3 {
            byte_range(args.base[BufferId(u + 1)], 4)
        } else {
            ISet::empty()
        },
        views_defined(m, args, event_at(u).reads) && views_defined(m, args, event_at(u).writes),
{
    lemma_one_read(m, args, read(u, 0, 4));
    lemma_piece_reads(m, args, u, 0, 4);
    assert(addr_plus(args.base[BufferId(u)], 0) == args.base[BufferId(u)]);
    if u < 3 {
        lemma_one_write(m, args, written(u + 1, 0, 4));
        lemma_piece_writes(m, args, u + 1, 0, 4);
        lemma_piece_reads(m, args, u + 1, 0, 4);
        assert(addr_plus(args.base[BufferId(u + 1)], 0) == args.base[BufferId(u + 1)]);
    } else {
        assert(views_write_bytes(m, args, event_at(u).writes) =~= ISet::<Addr>::empty());
    }
}

/// No unit reads a word to know where it reads or writes.
pub(crate) proof fn lemma_no_words(args: Args, m: Mem, u: nat)
    requires
        u < 4,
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

/// Arguments that fit give each buffer a place of its own.
pub(crate) proof fn lemma_fits(args: Args)
    requires
        args_ok(hosted_plan(), 0, args),
    ensures
        forall|b: BufferId| b.0 < 4 ==> #[trigger] args.base.contains_key(b),
        forall|b: BufferId, b2: BufferId|
            b.0 < 4 && b2.0 < 4 && b != b2 ==> (#[trigger] buffer_bytes(args, frame(), b)).disjoint(
                #[trigger] buffer_bytes(args, frame(), b2),
            ),
{
    let f = frame();
    assert(hosted_plan().plans[0].frame == f);
    assert forall|b: BufferId| b.0 < 4 implies #[trigger] args.base.contains_key(b) by {
        assert(f.buffers.contains_key(b));
    }
    assert forall|b: BufferId, b2: BufferId| b.0 < 4 && b2.0 < 4 && b != b2 implies (
    #[trigger] buffer_bytes(args, f, b)).disjoint(#[trigger] buffer_bytes(args, f, b2)) by {
        assert(f.buffers.contains_key(b) && f.buffers.contains_key(b2));
        assert(f.buffers[b].alloc != f.buffers[b2].alloc);
    }
}

/// Neighbouring units meet: the later one reads what the earlier one writes.
proof fn lemma_neighbours_meet(u: nat)
    requires
        u < 3,
    ensures
        plan_hb(hosted_plan(), 0, u as int, 0, u as int + 1, 0),
{
    let b = BufferId(u + 1);
    lemma_units(u as int);
    lemma_units(u as int + 1);
    lemma_uses(u, b);
    lemma_uses(u + 1, b);
    let (e, e2) = (event_at(u), event_at(u + 1));
    assert(launched_on(e, runs_on(u)) && launched_on(e2, runs_on(u + 1)));
    assert(events_meet(frame(), e, e2)) by {
        reveal(events_meet);
        reveal(share_card);
        reveal(stores_where_read);
        reveal(tiles_meet);
        if u == 2 {
            assert(may_touch(e, host()) && launched_on(e2, host()));
        } else {
            assert(may_touch(e2, runs_on(u)));
        }
        assert(tiles_meet(frame(), b, b));
    }
    assert(hosted_plan().plans[0].sync.contains((u, (u + 1) as nat)));
}

/// Two units that are no neighbours name no buffer in common.
proof fn lemma_apart_units(args: Args, m1: Mem, m2: Mem, u: nat, u2: nat)
    requires
        args_ok(hosted_plan(), 0, args),
        u < 4 && u2 < 4 && u != u2 && u2 != u + 1 && u != u2 + 1,
    ensures
        views_write_bytes(m1, args, event_at(u).writes).disjoint(
            views_footprint(m2, args, event_at(u2).reads),
        ),
        views_write_bytes(m1, args, event_at(u).writes).disjoint(
            views_write_bytes(m2, args, event_at(u2).writes),
        ),
{
    lemma_fits(args);
    assert forall|b: nat| b < 4 implies #[trigger] args.base.contains_key(BufferId(b)) by {}
    lemma_moves(args, m1, u);
    lemma_moves(args, m2, u2);
    if u < 3 {
        lemma_buffer(args, u + 1);
        lemma_buffer(args, u2);
        assert(BufferId(u + 1) != BufferId(u2));
        if u2 < 3 {
            lemma_buffer(args, u2 + 1);
            assert(BufferId(u + 1) != BufferId(u2 + 1));
        }
    }
}

/// Two units that the plan leaves unordered share no byte that one of them writes.
proof fn lemma_accesses()
    ensures
        plan_accesses_safe(hosted_plan()),
{
    reveal(plan_accesses_safe);
    let d = hosted_plan();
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
            lemma_within(args, m, u as nat);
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
            lemma_neighbours_meet(2);
            lemma_apart_units(args, m1, m2, u as nat, u2 as nat);
        }
    }
}

/// The bytes that a unit reads and writes are of buffers that it names.
proof fn lemma_within(args: Args, m: Mem, u: nat)
    requires
        u < 4,
        args_ok(hosted_plan(), 0, args),
    ensures
        event_within_buffers(hosted_plan(), 0, u as int, 0, args, m),
{
    let e = event_at(u);
    lemma_units(u as int);
    lemma_fits(args);
    assert forall|b: nat| b < 4 implies #[trigger] args.base.contains_key(BufferId(b)) by {}
    lemma_moves(args, m, u);
    lemma_buffer(args, u);
    lemma_uses(u, BufferId(u));
    lemma_uses(u, BufferId(u + 1));
    if u < 3 {
        lemma_buffer(args, u + 1);
    }
    assert forall|x: Addr| #[trigger]
        views_footprint(m, args, e.reads).contains(x) implies event_touches(e, BufferId(u))
        && buffer_bytes(args, frame(), BufferId(u)).contains(x) by {}
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, e.writes).contains(x) implies event_writes_buffer(
        e,
        BufferId(u + 1),
    ) && event_touches(e, BufferId(u + 1)) && buffer_bytes(args, frame(), BufferId(u + 1)).contains(
        x,
    ) by {}
}

/// Each launch gets the addresses of the buffers that its event names, on its device or its peer.
proof fn lemma_launches()
    ensures
        events_touch_own_devices(hosted_plan()),
{
    let d = hosted_plan();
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
        u < 4,
    ensures
        event_on_devices(frame(), event_at(u)),
        event_launches_ok(hosted_plan().devices, frame(), event_at(u)),
{
    lemma_units(u as int);
    let (e, f) = (event_at(u), frame());
    let l = e.launches[0];
    assert(launched_on(e, runs_on(u)));
    assert forall|b: BufferId| b.0 < 4 implies #[trigger] buffer_device(f, b) == home(b.0) by {}
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, buffer_device(f, b)) by {
        lemma_uses(u, b);
    }
    assert forall|b: BufferId| #[trigger] event_states(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, buffer_device(f, b)) by {
        lemma_uses(u, b);
    }
    if u == 1 || u == 2 {
        assert(l.slots[0] == pointer(u) && l.slots[1] == pointer(u + 1));
        assert forall|b: BufferId| #[trigger] event_touches(e, b) implies slot_names(e, f, b) by {
            lemma_uses(u, b);
            reveal(slot_names);
            let s = if b.0 == u {
                0int
            } else {
                1int
            };
            assert(b == BufferId(b.0));
            assert(e.launches[0].slots[s] is Ptr && reaches(l, buffer_device(f, b)));
        }
        lemma_uses(u, BufferId(u));
        lemma_uses(u, BufferId(u + 1));
    } else {
        assert(launches_on_host(hosted_plan().devices, e)) by {
            reveal(launches_on_host);
            assert(is_host(hosted_plan().devices, e.launches[0].device));
        }
    }
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
}

/// **The plan is sealed.**
pub(crate) proof fn lemma_sealed()
    ensures
        seal_physical(hosted_plan()),
{
    let d = hosted_plan();
    lemma_units(0);
    lemma_units(1);
    lemma_units(2);
    lemma_units(3);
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
    lemma_no_facts();
    lemma_devices();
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

/// The two rows of the table, and that each launch is on one of them.
proof fn lemma_devices()
    ensures
        devices_ok(hosted_plan()),
{
    let d = hosted_plan();
    reveal(devices_ok);
    assert(d.devices[0].kind is Host && !(d.devices[1].kind is Host));
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < d.devices.len() && (launch.peer matches Some(p) ==> p.0 < d.devices.len())
    } by {
        lemma_units(u);
    }
}

/// No event asks a fact and no unit takes a value, so each has its source.
proof fn lemma_no_facts()
    ensures
        reaching_defs_ok(hosted_plan()),
{
    let d = hosted_plan();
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
            reach_premises(d, w, st, env) implies st.plan == 0 && st.units.len() == 4 by {}
        assert forall|u: int| 0 <= u < 4 implies (#[trigger] contract_of(d, 0, u)).inputs.len()
            == 0 by {
            lemma_units(u);
        }
    }
}

// ---------------------------------------------------------------- The buffers on the host
/// The buffers on the host have one use each: host code fills the slot and reads the outbox, and
/// the driver's two copies use them besides.
pub(crate) proof fn lemma_host_buffers()
    ensures
        host_buffers_have_one_use(hosted_plan()),
{
    let d = hosted_plan();
    reveal(host_buffers_have_one_use);
    reveal(names_host_buffer);
    assert forall|q: nat, b: BufferId| q < d.plans.len() implies #[trigger] host_buffer_users(
        d,
        q,
        b,
    ) && host_buffer_one_use(d, q, b) by {
        assert forall|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b) implies 0 <= u < 4
            && j == 0 && contract_of(d, q, u).events[j] == event_at(u as nat) && uses(u as nat, b.0)
            && b.0 != 2 && b.0 < 4 && (event_writes_buffer(event_at(u as nat), b) <==> b.0 == u + 1)
            && event_touches(event_at(u as nat), b) by {
            lemma_units(u);
            lemma_uses(u as nat, b);
            assert(buffer_device(frame(), b) == home(b.0));
        }
        if b.0 == 1 {
            lemma_units(0);
            lemma_uses(0, b);
            assert(names_host_buffer(d, 0, 0, 0, b));
            assert(host_buffer_written(d, 0, b, true)) by {
                reveal(host_buffer_written);
            }
        }
        reveal(host_buffer_users);
        reveal(host_buffer_one_use);
    }
}

/// No plan sends a page back from the host: the host itself reads the one buffer that a read-back
/// fills.
pub(crate) proof fn lemma_no_kept_source(q: nat, b: BufferId)
    ensures
        !kept_source(hosted_plan(), q, b),
{
    let d = hosted_plan();
    if kept_source(d, q, b) {
        reveal(kept_source);
        let s = choose|s: ReadbackBuffer| #[trigger] copies_fit(d, q, b, s);
        reveal(copies_fit);
        reveal(copies_only);
        reveal(names_host_buffer);
        let (u, j) = choose|u: int, j: int| #[trigger] names_host_buffer(d, s.q, u, j, s.b);
        assert(names_host_buffer(d, s.q, u, j, s.b));
        lemma_units(u);
        lemma_uses(u as nat, s.b);
        assert(buffer_device(frame(), s.b) == home(s.b.0));
        assert(event_writes_buffer(event_at(u as nat), s.b) && u == 2 && s.b.0 == 3);
        lemma_units(3);
        lemma_uses(3, s.b);
        assert(names_host_buffer(d, s.q, 3, 0, s.b));
    }
}

} // verus!

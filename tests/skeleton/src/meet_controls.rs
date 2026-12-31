//! What makes two events of a plan meet (`events_meet`), each clause by a pair that it alone joins,
//! and beside them two pairs on one card that do not meet: these may run at one time.
//!
//! | Two events on GPU 1 | Meet |
//! |---|---|
//! | one writes the tile that the other reads | yes |
//! | one writes the first tile of an allocation, the other reads its second | no: by allocation they would |
//! | one writes the whole allocation, the other reads an empty buffer that stands inside it | no: an empty buffer has no tile |
//! | one leaves a fact that the other asks, and neither writes | yes |
//! | both name one communicator, of this card alone, and share no buffer | yes |
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::{lemma_comm_meets, lemma_fact_meets, lemma_tile_meets};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
use vstd::prelude::*;

verus! {

/// One allocation of two tiles on GPU 1. Buffer 0 is its first tile, buffer 1 its second, buffer 2
/// both, and buffer 3 is empty and stands between them.
spec fn two_tiles() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 == 0,
            |a: AllocId|
                AllocFrame { device: DeviceId(1), tiles: seq![ex_linear(4), ex_linear(4)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 4,
            |b: BufferId|
                BufferFrame {
                    alloc: AllocId(0),
                    first: if b.0 == 1 || b.0 == 3 {
                        1
                    } else {
                        0
                    },
                    count: if b.0 == 3 {
                        0
                    } else if b.0 == 2 {
                        2
                    } else {
                        1
                    },
                },
        ),
    }
}

/// A kernel on GPU 1 that writes buffer `b`.
spec fn writer(b: nat) -> AtomicEvent {
    ex_contract(seq![ex_launch(1, None)], Seq::empty(), seq![ex_view(b, true)]).events[0]
}

/// A kernel on GPU 1 that reads buffer `b`.
spec fn reader(b: nat) -> AtomicEvent {
    ex_contract(seq![ex_launch(1, None)], seq![ex_view(b, false)], Seq::empty()).events[0]
}

/// The fact that one of them hands on: it reads no word.
spec fn a_fact() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: ex_const(0),
    }
}

/// The writer writes its buffer and no other, and the reader accesses its buffer, writes none and
/// has one launch, as the writer has.
proof fn lemma_uses(b: nat, x: BufferId)
    ensures
        event_writes_buffer(writer(b), x) <==> x.0 == b,
        event_accesses(reader(b), x) <==> x.0 == b,
        event_accesses(writer(b), x) <==> x.0 == b,
        !event_writes_buffer(reader(b), x),
{
    reveal(event_writes_buffer);
    reveal(event_accesses);
    let (w, r) = (writer(b), reader(b));
    let (v, u) = (ex_view(b, true), ex_view(b, false));
    assert(w.writes[0] == v && r.reads[0] == u);
    assert(v.write_units[0].buffer == BufferId(b) && u.cells[0].buffer == BufferId(b));
    assert(!affine_uses_buffer(ex_const(0), x));
    assert(!view_loads(v, x) && !view_loads(u, x));
    if x.0 == b {
        assert(cells_in(w.writes[0].write_units, x));
        assert(cells_in(r.reads[0].cells, x));
    }
}

/// Any two of them share GPU 1.
proof fn lemma_one_card(a: AtomicEvent, b: AtomicEvent)
    requires
        a.launches.len() > 0 && a.launches[0].device == DeviceId(1),
        b.launches.len() > 0 && b.launches[0].device == DeviceId(1),
    ensures
        share_card(a, b),
{
    reveal(share_card);
    assert(launched_on(a, DeviceId(1)) && may_touch(b, DeviceId(1)));
}

/// A writer and a reader meet exactly when their buffers have a tile in common.
proof fn lemma_by_tile(b: nat, c: nat)
    ensures
        events_meet(two_tiles(), writer(b), reader(c)) <==> tiles_meet(
            two_tiles(),
            BufferId(b),
            BufferId(c),
        ),
{
    let (f, w, r) = (two_tiles(), writer(b), reader(c));
    lemma_one_card(w, r);
    if tiles_meet(f, BufferId(b), BufferId(c)) {
        lemma_uses(b, BufferId(b));
        lemma_uses(c, BufferId(c));
        lemma_tile_meets(f, w, r, BufferId(b), BufferId(c));
    }
    if events_meet(f, w, r) {
        reveal(events_meet);
        reveal(hands_a_fact);
        reveal(stores_where_read);
        assert(stores_where_read(f, w, r) || stores_where_read(f, r, w));
        if stores_where_read(f, w, r) {
            let (x, y) = choose|x: BufferId, y: BufferId|
                event_writes_buffer(w, x) && event_accesses(r, y) && #[trigger] tiles_meet(f, x, y);
            lemma_uses(b, x);
            lemma_uses(c, y);
            assert(x == BufferId(b) && y == BufferId(c));
        } else {
            let (x, y) = choose|x: BufferId, y: BufferId|
                event_writes_buffer(r, x) && event_accesses(w, y) && #[trigger] tiles_meet(f, x, y);
            lemma_uses(c, x);
        }
    }
}

/// **A tile that one writes and the other reads makes two events meet; two tiles of one allocation
/// do not, nor does an empty buffer.**
proof fn control_meet_by_tile()
    ensures
        events_meet(two_tiles(), writer(0), reader(0)),
        events_meet(two_tiles(), writer(2), reader(1)),
        !events_meet(two_tiles(), writer(0), reader(1)),
        !events_meet(two_tiles(), writer(2), reader(3)),
        two_tiles().buffers[BufferId(0)].alloc == two_tiles().buffers[BufferId(1)].alloc,
{
    lemma_by_tile(0, 0);
    lemma_by_tile(2, 1);
    lemma_by_tile(0, 1);
    lemma_by_tile(2, 3);
    reveal(tiles_meet);
}

/// **A fact that one leaves and the other asks makes two events meet that write nothing the other
/// names.**
proof fn control_meet_by_fact()
    ensures
        ({
            let (a, b) = (
                AtomicEvent { int_post: seq![a_fact()], ..reader(0) },
                AtomicEvent { int_pre: seq![a_fact()], ..reader(1) },
            );
            events_meet(two_tiles(), a, b) && events_meet(two_tiles(), b, a)
        }),
        !events_meet(two_tiles(), reader(0), reader(1)),
{
    let (a, b) = (
        AtomicEvent { int_post: seq![a_fact()], ..reader(0) },
        AtomicEvent { int_pre: seq![a_fact()], ..reader(1) },
    );
    lemma_one_card(a, b);
    lemma_fact_meets(two_tiles(), a, b, 0, 0);
    reveal(events_meet);
    lemma_one_card(b, a);
    reveal(hands_a_fact);
    reveal(stores_where_read);
    assert forall|x: BufferId|
        !event_writes_buffer(reader(0), x) && !event_writes_buffer(reader(1), x) by {
        lemma_uses(0, x);
        lemma_uses(1, x);
    }
}

/// **One communicator makes two events meet**, also where its group is this card alone and each has
/// one launch.
proof fn control_meet_by_communicator()
    ensures
        ({
            let on = |c: nat, b: nat|
                AtomicEvent {
                    launches: seq![Launch { comm: Some(CommId(c)), ..ex_launch(1, None) }],
                    ..reader(b)
                };
            events_meet(two_tiles(), on(0, 0), on(0, 1))
        }),
{
    let (a, b) = (
        AtomicEvent {
            launches: seq![Launch { comm: Some(CommId(0)), ..ex_launch(1, None) }],
            ..reader(0)
        },
        AtomicEvent {
            launches: seq![Launch { comm: Some(CommId(0)), ..ex_launch(1, None) }],
            ..reader(1)
        },
    );
    lemma_one_card(a, b);
    lemma_comm_meets(two_tiles(), a, b);
}

} // verus!

//! `plan_accesses_safe` for the miniature's plans, from the tables of `conflicts`: two events that
//! a plan leaves unordered never write what the other uses.
#[cfg(verus_keep_ghost)]
use crate::bindings::*;
#[cfg(verus_keep_ghost)]
use crate::bind_paged::*;
#[cfg(verus_keep_ghost)]
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::optimized_graph::*;
#[cfg(verus_keep_ghost)]
use crate::bind_dense::*;
#[cfg(verus_keep_ghost)]
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::contracts::*;
#[cfg(verus_keep_ghost)]
use crate::dense::*;
#[cfg(verus_keep_ghost)]
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::terms::{aff, dim, lin};
#[cfg(verus_keep_ghost)]
use crate::unit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::conflicts::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Unordered events
/// Two units that the miniature's decode plan leaves unordered, by contract number: neither writes
/// a buffer the other uses.
proof fn lemma_decode_apart(u: nat, v: nat, b: BufferId)
    requires
        u < 16 && v < 16 && u != v,
        !b1_decode_before(u, v) && !b1_decode_before(v, u),
        writes_buf(b1_decode_contract(u).0, 0, b),
    ensures
        u != 6 && v != 6,
        !reads_buf(b1_decode_contract(v).0, 0, b) && !writes_buf(b1_decode_contract(v).0, 0, b),
        !cites_buf(b1_decode_contract(v).0, 0, b),
{
    reveal(b1_decode_before);
    reveal(reads_buf);
    reveal(writes_buf);
}

/// The same for the prefill plan: only its first two units are unordered.
proof fn lemma_prefill_apart(u: nat, v: nat, b: BufferId)
    requires
        u < 3 && v < 3 && u != v,
        !b1_prefill_before(u, v) && !b1_prefill_before(v, u),
        writes_buf(b1_prefill_contract(u).0, 0, b),
    ensures
        !reads_buf(b1_prefill_contract(v).0, 0, b) && !writes_buf(b1_prefill_contract(v).0, 0, b),
        !cites_buf(b1_prefill_contract(v).0, 0, b),
{
    reveal(reads_buf);
    reveal(writes_buf);
}

/// The plans' unit counts and sync edges.
proof fn lemma_syncs(q: nat, u: int, u2: int)
    requires
        q < 3,
        0 <= u < b1_deployment().plans[q as int].units.len(),
        0 <= u2 < b1_deployment().plans[q as int].units.len(),
        u != u2,
    ensures
        q != 0,
        q == 1 ==> u < 3 && u2 < 3 && b1_deployment().plans[1].sync.contains((u as nat, u2 as nat))
            == b1_prefill_before(u as nat, u2 as nat),
        q == 2 ==> u < 16 && u2 < 16 && b1_deployment().plans[2].sync.contains(
            (u as nat, u2 as nat),
        ) == b1_decode_before(u as nat, u2 as nat),
{
    lemma_b1_deployment();
}

/// Two events of one unit are ordered.
proof fn lemma_one_unit(q: nat, u: int, j: int, j2: int)
    requires
        q < 3,
        plan_unordered(b1_deployment(), q, u, j, u, j2),
    ensures
        false,
{
    let n = b1_index(q, u as nat);
    lemma_b1_deployment();
    lemma_unit_at(q, u);
    lemma_event_count(n);
    if n == 6 {
        let pr = b1_contract_of(n).events[1].preds;
        assert(pr[0] == EventId(0));
        assert(pr.contains(EventId(0)));
        // The second event reads the scratch that the first writes, so its order holds.
        assert(writes_buf(n, 0, b1_b_scr(0))) by {
            reveal(writes_buf);
        }
        assert(reads_buf(n, 1, b1_b_scr(0))) by {
            reveal(reads_buf);
        }
        crate::meet::lemma_b1_share_meets(n, 0, n, 1, b1_b_scr(0));
    }
}

/// Two unordered units of a plan, by the plan's table (their events meet, so only the units can
/// leave them unordered).
proof fn lemma_unit_order(q: nat, u: int, j: int, u2: int, j2: int)
    requires
        q < 3,
        u != u2,
        plan_unordered(b1_deployment(), q, u, j, u2, j2),
        events_meet(
            b1_frame(),
            contract_of(b1_deployment(), q, u).events[j],
            contract_of(b1_deployment(), q, u2).events[j2],
        ),
    ensures
        q == 1 || q == 2,
        q == 1 ==> u < 3 && u2 < 3 && !b1_prefill_before(u as nat, u2 as nat) && !b1_prefill_before(
            u2 as nat,
            u as nat,
        ),
        q == 2 ==> u < 16 && u2 < 16 && !b1_decode_before(u as nat, u2 as nat) && !b1_decode_before(
            u2 as nat,
            u as nat,
        ),
{
    lemma_syncs(q, u, u2);
    lemma_syncs(q, u2, u);
    lemma_b1_deployment();
    lemma_unit_at(q, u);
    coral_theorems::execution::run::meet_proof::lemma_events_meet_sym(
        b1_frame(),
        contract_of(b1_deployment(), q, u).events[j],
        contract_of(b1_deployment(), q, u2).events[j2],
    );
}

/// Every unit but the attention's has one event.
proof fn lemma_only_event(q: nat, u: int, j: int)
    requires
        q < 3,
        plan_event(b1_deployment(), q, u, j),
        b1_index(q, u as nat) != 6,
    ensures
        j == 0,
{
    assert(b1_deployment().plans.len() == 3) by {
        lemma_b1_deployment();
    }
    lemma_unit_at(q, u);
    lemma_event_count(b1_index(q, u as nat));
}

/// Two unordered events of two units that meet: neither unit is the attention, so each has one
/// event, and the plan's own table applies.
proof fn lemma_two_units(q: nat, u: int, j: int, u2: int, j2: int)
    requires
        q < 3,
        u != u2,
        plan_unordered(b1_deployment(), q, u, j, u2, j2),
        events_meet(
            b1_frame(),
            contract_of(b1_deployment(), q, u).events[j],
            contract_of(b1_deployment(), q, u2).events[j2],
        ),
    ensures
        j == 0 && j2 == 0,
        q == 1 || q == 2,
        q == 1 ==> u < 3 && u2 < 3 && !b1_prefill_before(u as nat, u2 as nat) && !b1_prefill_before(
            u2 as nat,
            u as nat,
        ),
        q == 2 ==> u < 16 && u2 < 16 && !b1_decode_before(u as nat, u2 as nat) && !b1_decode_before(
            u2 as nat,
            u as nat,
        ),
{
    assert(u >= 0 && u2 >= 0) by {
        reveal(plan_event);
    }
    lemma_unit_order(q, u, j, u2, j2);
    if q == 2 {
        lemma_decode_ends(u as nat, u2 as nat);
    }
    lemma_only_event(q, u, j);
    lemma_only_event(q, u2, j2);
}

/// Two events of a plan that do not meet have no written buffer in common (`lemma_b1_share_meets`).
proof fn lemma_unordered_no_meet(q: nat, u: int, j: int, u2: int, j2: int, b: BufferId)
    requires
        q < 3,
        plan_unordered(b1_deployment(), q, u, j, u2, j2),
        !events_meet(
            b1_frame(),
            contract_of(b1_deployment(), q, u).events[j],
            contract_of(b1_deployment(), q, u2).events[j2],
        ),
        writes_buf(b1_index(q, u as nat), j, b),
    ensures
        !reads_buf(b1_index(q, u2 as nat), j2, b),
        !writes_buf(b1_index(q, u2 as nat), j2, b),
        !cites_buf(b1_index(q, u2 as nat), j2, b),
{
    assert(plan_event(b1_deployment(), q, u, j) && plan_event(b1_deployment(), q, u2, j2)) by {
        reveal(plan_unordered);
    }
    assert(b1_deployment().plans.len() == 3) by {
        lemma_b1_deployment();
    }
    lemma_unit_at(q, u);
    lemma_unit_at(q, u2);
    if reads_buf(b1_index(q, u2 as nat), j2, b) || writes_buf(b1_index(q, u2 as nat), j2, b)
        || cites_buf(b1_index(q, u2 as nat), j2, b) {
        crate::meet::lemma_b1_share_meets(b1_index(q, u as nat), j, b1_index(q, u2 as nat), j2, b);
    }
}

/// Events that a plan leaves unordered have no written buffer in common.
pub proof fn lemma_unordered_apart(q: nat, u: int, j: int, u2: int, j2: int, b: BufferId)
    requires
        q < 3,
        plan_unordered(b1_deployment(), q, u, j, u2, j2),
        writes_buf(b1_index(q, u as nat), j, b),
    ensures
        !reads_buf(b1_index(q, u2 as nat), j2, b),
        !writes_buf(b1_index(q, u2 as nat), j2, b),
        !cites_buf(b1_index(q, u2 as nat), j2, b),
{
    if u == u2 {
        lemma_one_unit(q, u, j, j2);
    } else {
        assert(u >= 0 && u2 >= 0) by {
            reveal(plan_unordered);
        }
        let d = b1_deployment();
        if !events_meet(
            b1_frame(),
            contract_of(d, q, u).events[j],
            contract_of(d, q, u2).events[j2],
        ) {
            // Two events that do not meet share no buffer one of them writes.
            lemma_unordered_no_meet(q, u, j, u2, j2, b);
        } else {
            lemma_two_units(q, u, j, u2, j2);
            if q == 1 {
                lemma_prefill_apart(u as nat, u2 as nat, b);
            } else {
                lemma_decode_apart(u as nat, u2 as nat, b);
            }
        }
    }
}

/// Every other unit of the decode plan comes before or after the attention.
proof fn lemma_decode_ends(u: nat, v: nat)
    requires
        u < 16 && v < 16 && u != v,
        !b1_decode_before(u, v) && !b1_decode_before(v, u),
    ensures
        u != 6 && v != 6,
{
    reveal(b1_decode_before);
}

// ---------------------------------------------------------------- The three rules
/// What a pair of unordered events gives: the first's writes miss all that the second reads, writes
/// or cites.
proof fn lemma_pair_apart(q: nat, args: Args, u: int, j: int, u2: int, j2: int)
    requires
        q < 3,
        buffers_ok(args),
        plan_unordered(b1_deployment(), q, u, j, u2, j2),
    ensures
        rooms(args, written_bufs(b1_index(q, u as nat), j)).disjoint(
            rooms(args, read_bufs(b1_index(q, u2 as nat), j2)),
        ),
        rooms(args, written_bufs(b1_index(q, u as nat), j)).disjoint(
            rooms(args, written_bufs(b1_index(q, u2 as nat), j2)),
        ),
        rooms(args, written_bufs(b1_index(q, u as nat), j)).disjoint(
            rooms(args, cited_bufs(b1_index(q, u2 as nat), j2)),
        ),
{
    let (n, n2) = (b1_index(q, u as nat), b1_index(q, u2 as nat));
    assert forall|b: BufferId| writes_buf(n, j, b) implies !reads_buf(n2, j2, b) && !writes_buf(
        n2,
        j2,
        b,
    ) && !cites_buf(n2, j2, b) by {
        lemma_unordered_apart(q, u, j, u2, j2, b);
    }
    lemma_rooms_apart(args, written_bufs(n, j), read_bufs(n2, j2));
    lemma_rooms_apart(args, written_bufs(n, j), written_bufs(n2, j2));
    lemma_rooms_apart(args, written_bufs(n, j), cited_bufs(n2, j2));
}

/// Every buffer's bytes are the frame's.
proof fn lemma_rooms_framed(q: nat, args: Args, p: spec_fn(BufferId) -> bool)
    requires
        args_ok(b1_deployment(), q, args),
        q < 3,
    ensures
        rooms(args, p).subset_of(frame_bytes(b1_deployment(), q, args)),
{
    reveal(rooms);
    let d = b1_deployment();
    let f = b1_frame();
    assert(d.plans[q as int].frame == f) by {
        lemma_b1_deployment();
    }
    assert forall|x: Addr| #[trigger] rooms(args, p).contains(x) implies frame_bytes(
        d,
        q,
        args,
    ).contains(x) by {
        let b = choose|b: BufferId| b.0 < b1_nbuf() && p(b) && #[trigger] room(args, b).contains(x);
        lemma_room_bytes(d, q, args, b);
        assert(f.buffers.contains_key(b));
        assert(buffer_bytes(args, f, b).contains(x));
    }
}

/// Where unit `u` stands: a plan of the miniature, its contract, and arguments with the miniature's
/// layout.
proof fn lemma_place(q: nat, args: Args, u: int)
    requires
        args_ok(b1_deployment(), q, args),
        0 <= u < b1_deployment().plans[q as int].units.len(),
    ensures
        q < 3,
        buffers_ok(args),
        b1_index(q, u as nat) < 17,
        contract_of(b1_deployment(), q, u) == b1_contract_of(b1_index(q, u as nat)),
{
    assert(b1_deployment().plans.len() == 3) by {
        lemma_b1_deployment();
    }
    lemma_unit_at(q, u);
    lemma_buffers_ok(b1_deployment(), q, args);
}

/// One event stays inside the frame.
proof fn lemma_c1_at(q: nat, u: int, j: int, args: Args, m: Mem)
    requires
        args_ok(b1_deployment(), q, args),
        plan_event(b1_deployment(), q, u, j),
        ints_hold(contract_of(b1_deployment(), q, u).events[j].int_pre, m, args),
    ensures
        event_within_buffers(b1_deployment(), q, u, j, args, m),
{
    lemma_place(q, args, u);
    let n = b1_index(q, u as nat);
    lemma_event(n, j, m, args);
    lemma_event_bytes(n, j, m, args);
    lemma_rooms_framed(q, args, read_bufs(n, j));
    lemma_rooms_framed(q, args, written_bufs(n, j));
}

/// Every event stays inside the frame, and its views are defined.
proof fn lemma_c1()
    ensures
        events_within_buffers(b1_deployment()),
{
    let d = b1_deployment();
    assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
        #![trigger event_within_buffers(d, q, u, j, args, m)]
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
            && args_ok(d, q, args) && ints_hold(
            contract_of(d, q, u).events[j].int_pre,
            m,
            args,
        ) implies event_within_buffers(d, q, u, j, args, m) by {
        lemma_c1_at(q, u, j, args, m);
    }
}

/// What a unit's event reads and writes lies in its buffers.
proof fn lemma_uses_at(q: nat, args: Args, u: int, j: int, m: Mem)
    requires
        args_ok(b1_deployment(), q, args),
        plan_event(b1_deployment(), q, u, j),
        ints_hold(contract_of(b1_deployment(), q, u).events[j].int_pre, m, args),
    ensures
        views_footprint(m, args, contract_of(b1_deployment(), q, u).events[j].reads).subset_of(
            rooms(args, read_bufs(b1_index(q, u as nat), j)),
        ),
        views_write_bytes(m, args, contract_of(b1_deployment(), q, u).events[j].writes).subset_of(
            rooms(args, written_bufs(b1_index(q, u as nat), j)),
        ),
{
    lemma_place(q, args, u);
    let n = b1_index(q, u as nat);
    lemma_event(n, j, m, args);
    lemma_event_bytes(n, j, m, args);
}

/// What a unit's event cites, in any memory.
proof fn lemma_cites_at(q: nat, args: Args, u: int, j: int, m: Mem)
    requires
        args_ok(b1_deployment(), q, args),
        plan_event(b1_deployment(), q, u, j),
    ensures
        pre_tables(m, args, contract_of(b1_deployment(), q, u).events[j]).subset_of(
            rooms(args, cited_bufs(b1_index(q, u as nat), j)),
        ),
        asserts_footprint(m, args, contract_of(b1_deployment(), q, u).events[j].int_post).subset_of(
            rooms(args, cited_bufs(b1_index(q, u as nat), j)),
        ),
{
    lemma_place(q, args, u);
    let n = b1_index(q, u as nat);
    lemma_tables(n, j, m, args);
    lemma_table_bytes(n, j, m, args);
}

/// One event of a pair spares the integers that the other reads through.
proof fn lemma_c2a_at(q: nat, args: Args, p: (int, int), r: (int, int), m1: Mem, m2: Mem)
    requires
        args_ok(b1_deployment(), q, args),
        plan_unordered(b1_deployment(), q, p.0, p.1, r.0, r.1),
        ints_hold(contract_of(b1_deployment(), q, p.0).events[p.1].int_pre, m1, args),
    ensures
        spares_index_words_of(b1_deployment(), q, args, p.0, p.1, r.0, r.1, m1, m2),
{
    let (u, j, u2, j2) = (p.0, p.1, r.0, r.1);
    lemma_place(q, args, u);
    lemma_uses_at(q, args, u, j, m1);
    lemma_cites_at(q, args, u2, j2, m2);
    lemma_pair_apart(q, args, u, j, u2, j2);
}

/// The one event of several launches asks no fact, so where an event's place is known its facts
/// hold.
proof fn lemma_placed(q: nat, args: Args, u: int, j: int, m: Mem)
    requires
        q < 3,
        plan_event(b1_deployment(), q, u, j),
        facts_place(contract_of(b1_deployment(), q, u).events[j], m, args),
    ensures
        ints_hold(contract_of(b1_deployment(), q, u).events[j].int_pre, m, args),
{
    lemma_b1_deployment();
    lemma_unit_at(q, u);
    crate::meet::lemma_b1_where(b1_index(q, u as nat), j);
    reveal(ints_hold);
}

/// An event writes no integer that an unordered event reads through.
proof fn lemma_c2a()
    ensures
        unordered_spare_index_words(b1_deployment()),
{
    let d = b1_deployment();
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        #![trigger spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2)]
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
            contract_of(d, q, u).events[j],
            m1,
            args,
        ) implies spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2) by {
        lemma_b1_deployment();
        lemma_placed(q, args, u, j, m1);
        lemma_c2a_at(q, args, (u, j), (u2, j2), m1, m2);
    }
}

/// The writes of one event of a pair are apart from the other's accesses.
proof fn lemma_c2b_at(q: nat, args: Args, p: (int, int), r: (int, int), m1: Mem, m2: Mem)
    requires
        args_ok(b1_deployment(), q, args),
        plan_unordered(b1_deployment(), q, p.0, p.1, r.0, r.1),
        ints_hold(contract_of(b1_deployment(), q, p.0).events[p.1].int_pre, m1, args),
        ints_hold(contract_of(b1_deployment(), q, r.0).events[r.1].int_pre, m2, args),
    ensures
        writes_disjoint_from(b1_deployment(), q, args, p.0, p.1, r.0, r.1, m1, m2),
{
    let (u, j, u2, j2) = (p.0, p.1, r.0, r.1);
    lemma_place(q, args, u);
    lemma_uses_at(q, args, u, j, m1);
    lemma_uses_at(q, args, u2, j2, m2);
    lemma_pair_apart(q, args, u, j, u2, j2);
}

/// An event writes no byte that an unordered event reads or writes.
proof fn lemma_c2b()
    ensures
        unordered_writes_disjoint(b1_deployment()),
{
    let d = b1_deployment();
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        #![trigger writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2)]
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
            contract_of(d, q, u).events[j],
            m1,
            args,
        ) && facts_place(contract_of(d, q, u2).events[j2], m2, args) implies writes_disjoint_from(
        d,
        q,
        args,
        u,
        j,
        u2,
        j2,
        m1,
        m2,
    ) by {
        lemma_b1_deployment();
        lemma_placed(q, args, u, j, m1);
        lemma_placed(q, args, u2, j2, m2);
        lemma_c2b_at(q, args, (u, j), (u2, j2), m1, m2);
    }
}

/// **The miniature's conflicts**: `plan_accesses_safe`, with no premise.
pub proof fn lemma_b1_conflicts_ok()
    ensures
        plan_accesses_safe(b1_deployment()),
{
    reveal(plan_accesses_safe);
    lemma_c1();
    lemma_c2a();
    lemma_c2b();
}

} // verus!

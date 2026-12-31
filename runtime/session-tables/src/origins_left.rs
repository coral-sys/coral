//! **A log in which some records leave none of their steps in the pages** (`left_by`). The
//! session's log counts a row for each new step of a record. A plan that only reads pages stores
//! none of them, so its records are marked (`InvocationCellUse::reading`): they write no cell.
//!
//! The marked log still says which record wrote each cell that a later one reads
//! (`lemma_left_sourced`), if no request has a step of a marked record before its own steps
//! (`older_rows_left`).
#[cfg(verus_keep_ghost)]
use crate::origins::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The log `l`, where a record that `leaves` does not name is marked as one that leaves nothing.
// verus-lint: allow(no-new-open-spec): one choice for each entry
pub open spec fn left_by(l: Seq<InvocationCellUse>, leaves: spec_fn(int) -> bool) -> Seq<
    InvocationCellUse,
> {
    Seq::new(
        l.len(),
        |k: int|
            if leaves(k) {
                l[k]
            } else {
                l[k].reading()
            },
    )
}

/// **No step that a request had before record `k` is one that a marked record ran.**
#[verifier::opaque]
pub open spec fn older_rows_left(
    l: Seq<InvocationCellUse>,
    leaves: spec_fn(int) -> bool,
    k: int,
) -> bool {
    forall|n: int, r: int, y: int, s: int, x: int|
        0 <= n < k && !leaves(n) && #[trigger] l[n].is_new_step(r, y) && 0 <= s
            < l[k].requests.len() && 0 <= x < l[k].requests[s].old
            ==> #[trigger] l[k].requests[s].chain[x] != l[n].requests[r].chain[y]
}

/// A marked record writes no cell.
proof fn lemma_reading_writes(t: InvocationCellUse, at: StoreCell)
    ensures
        !t.reading().writes(at),
{
    reveal(InvocationCellUse::writes);
}

/// The cells of `held` whose last writer leaves its steps.
spec fn held_left(
    l: Seq<InvocationCellUse>,
    leaves: spec_fn(int) -> bool,
    n: int,
    held: CellContents,
) -> CellContents {
    |at: StoreCell|
        if held(at) matches Some(p) && exists|o: StepOrigin| #[trigger]
            origin_ok(l, n, at, p, o) && leaves(o.record) {
            held(at)
        } else {
            None
        }
}

/// These cells have their origin in the marked log too: no marked record writes over them.
proof fn lemma_origins_left(
    l: Seq<InvocationCellUse>,
    leaves: spec_fn(int) -> bool,
    n: int,
    held: CellContents,
)
    requires
        0 <= n <= l.len(),
    ensures
        origins_ok(left_by(l, leaves), n, held_left(l, leaves, n, held)),
{
    let (m, h) = (left_by(l, leaves), held_left(l, leaves, n, held));
    reveal(origins_ok);
    reveal(origin_ok);
    assert forall|at: StoreCell| #![trigger h(at)] h(at) is Some implies exists|o: StepOrigin|
     #[trigger]
        origin_ok(m, n, at, h(at)->0, o) by {
        let p = held(at)->0;
        let o = choose|o: StepOrigin| #[trigger] origin_ok(l, n, at, p, o) && leaves(o.record);
        assert(m[o.record] == l[o.record]);
        assert forall|r: int| o.record < r < n implies !(#[trigger] m[r]).writes(at) by {
            lemma_reading_writes(l[r], at);
            assert(!l[r].writes(at));
        }
        assert(origin_ok(m, n, at, p, o));
    }
}

/// The older steps of record `k` are in cells whose last writer leaves its steps.
proof fn lemma_older_left(
    l: Seq<InvocationCellUse>,
    leaves: spec_fn(int) -> bool,
    k: int,
    held: CellContents,
    g: int,
)
    requires
        0 <= k < l.len() && origins_ok(l, k, held) && older_steps_held(held, l[k], g),
        older_rows_left(l, leaves, k),
    ensures
        older_steps_held(held_left(l, leaves, k, held), l[k], g),
{
    let h = held_left(l, leaves, k, held);
    let t = l[k];
    reveal(older_steps_held);
    reveal(origins_ok);
    assert forall|s: int, x: int, at: StoreCell|
        0 <= s < t.requests.len() && 0 <= x < t.requests[s].old && at.store == g
            && #[trigger] t.lies(s, x, at) implies (h(at) matches Some(p) && t.requests[s].chain[x]
        == StepId(p as nat)) by {
        let p = held(at)->0;
        assert(held(at) is Some && t.requests[s].chain[x] == StepId(p as nat));
        let o = choose|o: StepOrigin| #[trigger] origin_ok(l, k, at, p, o);
        assert(leaves(o.record)) by {
            reveal(origin_ok);
            reveal(older_rows_left);
            assert(l[o.record].is_new_step(o.batch_index, o.at));
        }
    }
}

/// **Every record of the marked log reads what the records before it left.**
pub proof fn lemma_left_sourced(l: Seq<InvocationCellUse>, leaves: spec_fn(int) -> bool)
    requires
        all_sourced(l),
        forall|k: int| 0 <= k < l.len() ==> #[trigger] older_rows_left(l, leaves, k),
    ensures
        all_sourced(left_by(l, leaves)),
{
    let m = left_by(l, leaves);
    reveal(all_sourced);
    assert forall|k: int| 0 <= k < m.len() implies #[trigger] sourced(m, k) by {
        assert(sourced(l, k) && older_rows_left(l, leaves, k));
        reveal(sourced);
        let held = choose|held: CellContents| #[trigger]
            origins_ok(l.take(k), k, held) && (forall|g: int| #[trigger]
                older_steps_held(held, l[k], g)) && new_empty(held, l[k]);
        lemma_origins_of_prefix(l, k, held);
        let h = held_left(l, leaves, k, held);
        lemma_origins_left(l, leaves, k, held);
        lemma_origins_to_prefix(m, k, h);
        assert forall|g: int| #[trigger] older_steps_held(h, m[k], g) by {
            assert(older_steps_held(held, l[k], g));
            lemma_older_left(l, leaves, k, held, g);
            reveal(older_steps_held);
            assert(m[k].requests == l[k].requests);
            assert forall|s: int, x: int, at: StoreCell| #[trigger]
                m[k].lies(s, x, at) == l[k].lies(s, x, at) by {}
        }
        assert(new_empty(h, m[k])) by {
            reveal(new_empty);
            assert forall|at: StoreCell| #[trigger] m[k].writes(at) implies h(at) is None by {
                lemma_reading_writes(l[k], at);
                assert(l[k].writes(at));
                assert(held(at) is None);
            }
        }
    }
}

/// The first `n` records of a log each read what the records before them left.
pub proof fn lemma_sourced_to(l: Seq<InvocationCellUse>, n: int)
    requires
        all_sourced(l) && 0 <= n <= l.len(),
    ensures
        all_sourced(l.take(n)),
{
    reveal(all_sourced);
    assert forall|k: int| 0 <= k < n implies #[trigger] sourced(l.take(n), k) by {
        assert(sourced(l, k));
        assert(l.take(n).take(k) =~= l.take(k) && l.take(n)[k] == l[k]);
        reveal(sourced);
    }
}

/// An origin among the first `k` records is one in the list cut there, and the other way round.
proof fn lemma_origins_of_prefix(l: Seq<InvocationCellUse>, k: int, held: CellContents)
    requires
        0 <= k <= l.len() && origins_ok(l.take(k), k, held),
    ensures
        origins_ok(l, k, held),
{
    reveal(origins_ok);
    reveal(origin_ok);
    let c = l.take(k);
    assert forall|at: StoreCell| #![trigger held(at)] held(at) is Some implies exists|o: StepOrigin|
     #[trigger]
        origin_ok(l, k, at, held(at)->0, o) by {
        let o = choose|o: StepOrigin| #[trigger] origin_ok(c, k, at, held(at)->0, o);
        assert(c[o.record] == l[o.record]);
        assert forall|r: int| o.record < r < k implies !(#[trigger] l[r]).writes(at) by {
            assert(c[r] == l[r]);
        }
        assert(origin_ok(l, k, at, held(at)->0, o));
    }
}

/// The other direction.
proof fn lemma_origins_to_prefix(l: Seq<InvocationCellUse>, k: int, held: CellContents)
    requires
        0 <= k <= l.len() && origins_ok(l, k, held),
    ensures
        origins_ok(l.take(k), k, held),
{
    reveal(origins_ok);
    reveal(origin_ok);
    let c = l.take(k);
    assert forall|at: StoreCell| #![trigger held(at)] held(at) is Some implies exists|o: StepOrigin|
     #[trigger]
        origin_ok(c, k, at, held(at)->0, o) by {
        let o = choose|o: StepOrigin| #[trigger] origin_ok(l, k, at, held(at)->0, o);
        assert(c[o.record] == l[o.record]);
        assert forall|r: int| o.record < r < k implies !(#[trigger] c[r]).writes(at) by {
            assert(c[r] == l[r]);
        }
        assert(origin_ok(c, k, at, held(at)->0, o));
    }
}

/// Control: a marked record's step stands before another in a request. The marked log then has no
/// writer for its cell, so the older rows are not all left.
proof fn control_a_marked_step_is_read(
    l: Seq<InvocationCellUse>,
    leaves: spec_fn(int) -> bool,
    n: int,
    k: int,
)
    requires
        0 <= n < k < l.len() && !leaves(n),
        l[n].is_new_step(0, 0) && l[k].requests.len() == 1 && l[k].requests[0].old == 1,
        l[k].requests[0].chain[0] == l[n].requests[0].chain[0],
    ensures
        !older_rows_left(l, leaves, k),
{
    if older_rows_left(l, leaves, k) {
        reveal(older_rows_left);
        assert(l[k].requests[0].chain[0] != l[n].requests[0].chain[0]);
    }
}

} // verus!

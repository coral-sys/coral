//! **The tables of a recurrent call are those that the contract speaks of** (`call_reads`), so what
//! the contract says of them is what the pinned kernel may rest on (`RecurrentCall::tables_right`).
#[cfg(verus_keep_ghost)]
use super::super::attended::{
    step::rows_stand,
    tables::{lemma_one_on, lemma_row_ends},
};
#[cfg(verus_keep_ghost)]
use super::facts::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::recurrent_call::RecurrentCall;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// **The call's four tables have the numbers of memory**, and its sizes are the tables'.
#[verifier::opaque]
pub(crate) open spec fn call_reads(t: StatesSeen, x: RecurrentCall, m: Mem, args: Args) -> bool {
    &&& x.z.requests == t.requests && x.z.units == t.units
    &&& x.xs[8].ty.shape == seq![t.requests] && x.xs[9].ty.shape == seq![t.requests]
    &&& x.xs[10].ty.shape == seq![t.requests] && x.xs[11].ty.shape == seq![(t.requests + 1) as u64]
    &&& forall|r: int|
        0 <= r < t.requests ==> #[trigger] x.at1(8, r) == HloNum::Int(t.source(m, args, r)->0)
    &&& forall|r: int|
        0 <= r < t.requests ==> #[trigger] x.at1(9, r) == HloNum::Int(t.target(m, args, r)->0)
    &&& forall|r: int|
        0 <= r < t.requests ==> #[trigger] x.at1(10, r) == HloNum::Int(t.state(m, args, r)->0)
    &&& forall|r: int|
        0 <= r <= t.requests ==> #[trigger] x.at1(11, r) == HloNum::Int(t.first(m, args, r)->0)
}

/// Its tables are integers.
proof fn lemma_known(t: StatesSeen, x: RecurrentCall, m: Mem, args: Args)
    requires
        call_reads(t, x, m, args) && t.requests < u64::MAX,
    ensures
        x.tables_known(),
{
    reveal(call_reads);
    assert forall|table: int, i: HloIndex|
        8 <= table < 12 && inside(x.xs[table].ty.shape, i) implies (#[trigger] x.element(
        table,
        i,
    )) is Int by {
        reveal(inside);
        let r = i[0];
        assert(i =~= seq![r]);
        assert(table == 8 || table == 9 || table == 10 || table == 11);
        assert(x.element(table, i) == x.at1(table, r));
    }
    reveal(RecurrentCall::tables_known);
}

/// The first rows of one request and of the next one are memory's: they do not fall, and a live
/// request has a row.
proof fn lemma_one_start(t: StatesSeen, x: RecurrentCall, m: Mem, args: Args, r: int)
    requires
        call_reads(t, x, m, args) && rows_stand(t.runs(), m, args) && all_run(t, m, args),
        0 <= r < t.requests && 0 <= t.on(args) <= t.requests,
    ensures
        x.start(r) == t.first(m, args, r)->0 && x.start(r + 1) == t.first(m, args, r + 1)->0,
        0 <= x.start(r) <= x.start(r + 1),
        r < t.on(args) ==> x.start(r) < x.start(r + 1),
{
    assert(x.at1(11, r) == HloNum::Int(t.first(m, args, r)->0) && x.at1(11, r + 1) == HloNum::Int(
        t.first(m, args, r + 1)->0,
    )) by {
        reveal(call_reads);
    }
    lemma_one_on(t.runs(), m, args, r);
    if r < t.on(args) {
        reveal(all_run);
        assert(t.first(m, args, r) is Some);
    }
}

/// The rows of its requests stand as the contract says.
proof fn lemma_rows(t: StatesSeen, x: RecurrentCall, m: Mem, args: Args)
    requires
        call_reads(t, x, m, args) && states_fit(t, m, args) && t.live(args) <= x.z.rows,
        0 < t.live(args) && 0 <= t.on(args) <= t.requests,
    ensures
        x.rows_by_request(t.live(args), t.on(args)),
{
    let (live, on) = (t.live(args), t.on(args));
    assert(rows_stand(t.runs(), m, args) && all_run(t, m, args)) by {
        reveal(states_fit);
    }
    lemma_row_ends(t.runs(), m, args);
    assert(0 < on);
    assert(x.z.requests == t.requests) by {
        reveal(call_reads);
    }
    lemma_one_start(t, x, m, args, 0);
    lemma_one_start(t, x, m, args, on - 1);
    lemma_one_start(t, x, m, args, t.requests - 1);
    assert(x.start(0) == 0 && x.start(on) == live && x.start(t.requests as int) == live);
    assert forall|r: int| 0 <= r < x.z.requests implies 0 <= #[trigger] x.start(r) <= x.start(
        r + 1,
    ) by {
        lemma_one_start(t, x, m, args, r);
    }
    assert forall|r: int| 0 <= r < on implies #[trigger] x.start(r) < x.start(r + 1) by {
        lemma_one_start(t, x, m, args, r);
    }
    reveal(RecurrentCall::rows_by_request);
}

/// Its units are as the contract says.
proof fn lemma_units_right(t: StatesSeen, x: RecurrentCall, m: Mem, args: Args)
    requires
        call_reads(t, x, m, args) && states_fit(t, m, args) && 0 <= t.on(args) <= t.requests,
    ensures
        x.units_right(t.on(args)),
{
    let on = t.on(args);
    reveal(states_fit);
    assert forall|r: int| 0 <= r < t.requests implies {
        &&& #[trigger] x.from(r) == t.source(m, args, r)->0 && x.to(r) == t.target(m, args, r)->0
        &&& x.entry(10, r) == t.state(m, args, r)->0
        &&& t.source(m, args, r) is Some && t.target(m, args, r) is Some
        &&& 0 <= x.from(r) < x.z.units && 0 <= x.to(r) < x.z.units && 0 <= x.entry(10, r) <= 1
        &&& r < on ==> 1 <= x.from(r) && 1 <= x.to(r)
        &&& on <= r ==> x.from(r) == 0 && x.to(r) == 0
    } by {
        reveal(call_reads);
        reveal(units_named);
        reveal(has_or_not);
        assert(x.at1(8, r) == HloNum::Int(t.source(m, args, r)->0));
        assert(x.at1(9, r) == HloNum::Int(t.target(m, args, r)->0));
        assert(x.at1(10, r) == HloNum::Int(t.state(m, args, r)->0));
    }
    assert(x.z.requests == t.requests) by {
        reveal(call_reads);
    }
    assert forall|r: int, q: int| 0 <= r < on && 0 <= q < on && r != q implies #[trigger] x.to(r)
        != #[trigger] x.to(q) by {
        reveal(units_apart);
        assert(x.from(r) == t.source(m, args, r)->0 && x.from(q) == t.source(m, args, q)->0);
        assert(t.target(m, args, r) != t.target(m, args, q));
    }
    assert forall|r: int, q: int| 0 <= r < on && 0 <= q < on && r != q implies #[trigger] x.to(r)
        != #[trigger] x.from(q) by {
        reveal(units_apart);
        assert(x.from(r) == t.source(m, args, r)->0);
        assert(t.target(m, args, r) != t.source(m, args, q));
    }
    reveal(RecurrentCall::units_right);
}

/// **What the contract says of the tables is all that the kernel may rest on**, in a launch with at
/// least one row. That there is one stands in none of the contract's three facts: it follows from
/// an item, or from the range of the launch's number.
pub(crate) proof fn lemma_tables_right(t: StatesSeen, x: RecurrentCall, m: Mem, args: Args)
    requires
        call_reads(t, x, m, args) && states_fit(t, m, args),
        0 < t.live(args) <= x.z.rows && 0 <= t.on(args) <= t.requests < u64::MAX,
    ensures
        x.tables_right(t.live(args), t.on(args)),
{
    lemma_known(t, x, m, args);
    lemma_rows(t, x, m, args);
    lemma_units_right(t, x, m, args);
    reveal(RecurrentCall::tables_right);
}

} // verus!

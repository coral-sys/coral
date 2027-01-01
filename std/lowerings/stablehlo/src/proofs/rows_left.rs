//! **What a unit leaves in a pool of rows** ([`super::row_store`]), in its two halves:
//! - **the bytes that its contract does not name** come back as they were
//!   (`lemma_rows_come_back`). It is what `UnitBytes::rest_comes_back` asks of that result;
//! - **the numbers that a stored row brings** stand in memory at its place
//!   (`lemma_row_lands`): what an output that names them there is read from.
//!
//! The slots are the run's own list of them, whatever made it: the first words of a table, or, for
//! rows that only some items have, the places of a list that says for which. So nothing is asked
//! here of the contract's items. Two conditions stand for the contract, each by its name:
//! - `slots_fit`: in each launch the list is one of slots as a store asks them;
//! - `rows_are_named`: the write views name every number that a stored row brings.
#[cfg(verus_keep_ghost)]
use super::{
    bytes::{ByteLaunch, UnitBytes},
    module::input,
    row_store::*,
    rows::cell,
    stored::*,
};
use crate::proofs::row_store::{RowArrays, RowPool};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, ops::*, unit::*, RunsOwn};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// Where a program has a store of rows.
pub ghost struct RowsLeft {
    /// The pool, and what a row brings.
    pub k: RowPool,
    /// How many rows are given.
    pub rows: u64,
    /// What the store reads.
    pub a: RowArrays,
    /// The chip.
    pub chip: int,
    /// The result that is the pool.
    pub result: int,
    /// The argument that is the pool, and its number among the chip's inputs.
    pub pool: (int, int),
}

/// **The program has the store there**: the pool comes back in place, on its own chip alone, and
/// what is stored into is the pool as it came.
#[verifier::opaque]
pub open spec fn rows_lie(p: Program, s: RowsLeft) -> bool {
    &&& s.k.fits() && (s.k.t.element is U8 || s.k.t.element is U16 || s.k.t.element is U32)
    &&& 0 <= s.result < p.gives.len() && p.gives[s.result].array.ty == s.k.t
    &&& lies_alone(p, s.result, s.chip)
    &&& p.gives[s.result].into == ResultPlace::InPlace(s.pool.0)
    &&& is_argument(p, s.pool, s.k.t, s.chip) && s.a.pool == input(s.pool.1, s.k.t)
}

/// Output `v` of the text is that result on the store's chip.
// verus-lint: allow(no-new-open-spec): the shared words of the statements below
pub open spec fn gives_pool(p: Program, s: RowsLeft, v: int) -> bool {
    &&& 0 <= v < p.outputs.len() && v < those_on(given_arrays(p), s.chip).len()
    &&& those_on(given_arrays(p), s.chip)[v] == s.result
}

/// **What each launch leaves in the pool is what the store says**, in either reading.
#[verifier::opaque]
pub open spec fn leaves_all_rows(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: RowsLeft,
) -> bool {
    forall|run: (Args, Mem, bool, RunsOwn), v: int, i: HloIndex|
        launched(p, k, run.0, run.1) && inside(s.k.t.shape, i) && gives_pool(p, s, v)
            ==> #[trigger] row_left_at(
            s.k,
            s.rows,
            s.a,
            p.outputs[v],
            (world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), s.chip),
            i,
        )
}

/// **The slots of each launch are as a store asks them.**
#[verifier::opaque]
pub open spec fn slots_fit(p: Program, rd: ByteReading, k: KernelContract, s: RowsLeft) -> bool {
    forall|run: (Args, Mem, bool, RunsOwn)| #[trigger]
        launched(p, k, run.0, run.1) ==> exists|live: int| #[trigger]
            s.k.asked(
                (s.a.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
                p.chips,
                (s.chip, live),
            )
}

/// What the chip gives for the pool is a store of these rows.
#[verifier::opaque]
pub open spec fn outputs_rows(p: Program, s: RowsLeft) -> bool {
    forall|v: int| #[trigger] gives_pool(p, s, v) ==> stores_rows(s.k, s.rows, s.a, p.outputs[v])
}

/// **A store of ours leaves the rows** in each launch of the unit.
pub proof fn lemma_rows_are_left(p: Program, rd: ByteReading, k: KernelContract, s: RowsLeft)
    requires
        outputs_rows(p, s) && slots_fit(p, rd, k, s),
    ensures
        leaves_all_rows(p, rd, k, s),
{
    reveal(leaves_all_rows);
    assert forall|run: (Args, Mem, bool, RunsOwn), v: int, i: HloIndex|
        launched(p, k, run.0, run.1) && inside(s.k.t.shape, i) && gives_pool(
            p,
            s,
            v,
        ) implies #[trigger] row_left_at(
        s.k,
        s.rows,
        s.a,
        p.outputs[v],
        (world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), s.chip),
        i,
    ) by {
        let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
        reveal(slots_fit);
        let live = choose|live: int| #[trigger] s.k.asked((s.a.slots)(w), p.chips, (s.chip, live));
        assert(w.chips == p.chips) by {
            reveal(world);
        }
        assert(stores_rows(s.k, s.rows, s.a, p.outputs[v])) by {
            reveal(outputs_rows);
        }
        reveal(stores_rows);
        assert(s.k.asked((s.a.slots)(w), w.chips, (s.chip, live)));
    }
}

/// The write views name every number that a row at position `p` brings.
#[verifier::opaque]
pub open spec fn names_position(u: UnitBytes, s: RowsLeft, args: Args, m0: Mem, p: int) -> bool {
    forall|e: int| s.k.brings(e) ==> #[trigger] u.is_named(args, m0, s.result, p * s.k.wide + e)
}

/// **The write views name what each stored row brings.**
#[verifier::opaque]
pub open spec fn rows_are_named(u: UnitBytes, s: RowsLeft) -> bool {
    forall|args: Args, m0: Mem, own: RunsOwn, r: int, p: int|
        u.starts(args, m0) && 0 <= r < s.rows && 0 <= p && #[trigger] is_stored_at(
            s.k,
            (s.a.slots)(u.start(args, m0, own)),
            s.chip,
            (r, p),
        ) ==> names_position(u, s, args, m0, p)
}

/// The write views name numbers `run.0 .. run.0 + run.1` of the position of each stored row: one of
/// a row's values, as its codes or its scales.
#[verifier::opaque]
pub open spec fn run_is_named(u: UnitBytes, s: RowsLeft, run: (int, int)) -> bool {
    forall|args: Args, m0: Mem, own: RunsOwn, r: int, p: int, e: int|
        u.starts(args, m0) && 0 <= r < s.rows && 0 <= p && run.0 <= e < run.0 + run.1
            && #[trigger] is_stored_at(s.k, (s.a.slots)(u.start(args, m0, own)), s.chip, (r, p))
            ==> #[trigger] u.is_named(args, m0, s.result, p * s.k.wide + e)
}

/// The runs lie one behind the other, from number `from` on up to number `to`.
// verus-lint: allow(no-new-open-spec): what a check of a contract's views shows, one run at a time
pub open spec fn side_by_side(runs: Seq<(int, int)>, (from, to): (int, int)) -> bool
    decreases runs.len(),
{
    if runs.len() == 0 {
        from == to
    } else {
        &&& runs.last().0 + runs.last().1 == to && 0 <= runs.last().1
        &&& side_by_side(runs.drop_last(), (from, runs.last().0))
    }
}

/// Then each number between is one of a run's.
proof fn lemma_some_run_has(runs: Seq<(int, int)>, (from, to): (int, int), e: int) -> (j: int)
    requires
        side_by_side(runs, (from, to)) && from <= e < to,
    ensures
        0 <= j < runs.len() && runs[j].0 <= e < runs[j].0 + runs[j].1,
    decreases runs.len(),
{
    if e < runs.last().0 {
        let j = lemma_some_run_has(runs.drop_last(), (from, runs.last().0), e);
        assert(runs.drop_last()[j] == runs[j]);
        j
    } else {
        runs.len() - 1
    }
}

/// **Runs side by side that are named, name all that a row brings**: codes, their scales and the
/// filling bytes behind them are one row of bytes.
pub proof fn lemma_runs_name_rows(u: UnitBytes, s: RowsLeft, runs: Seq<(int, int)>)
    requires
        side_by_side(runs, (s.k.first, s.k.first + s.k.many)),
        forall|j: int| 0 <= j < runs.len() ==> run_is_named(u, s, #[trigger] runs[j]),
    ensures
        rows_are_named(u, s),
{
    reveal(rows_are_named);
    assert forall|args: Args, m0: Mem, own: RunsOwn, r: int, p: int|
        u.starts(args, m0) && 0 <= r < s.rows && 0 <= p && #[trigger] is_stored_at(
            s.k,
            (s.a.slots)(u.start(args, m0, own)),
            s.chip,
            (r, p),
        ) implies names_position(u, s, args, m0, p) by {
        reveal(names_position);
        assert forall|e: int| s.k.brings(e) implies #[trigger] u.is_named(
            args,
            m0,
            s.result,
            p * s.k.wide + e,
        ) by {
            let j = lemma_some_run_has(runs, (s.k.first, s.k.first + s.k.many), e);
            assert(run_is_named(u, s, runs[j]));
            reveal(run_is_named);
        }
    }
}

/// **The bytes**: an element of the pool that no write view names comes back as the integer that
/// was there.
pub proof fn lemma_rows_come_back(u: UnitBytes, s: RowsLeft, args: Args, m0: Mem, n: int)
    requires
        rows_lie(u.p, s) && leaves_all_rows(u.p, u.rd, u.k, s) && rows_are_named(u, s),
        u.starts(args, m0) && u.has_element(s.result, n),
        !u.is_named(args, m0, s.result, n),
    ensures
        u.p.gives[s.result].into is InPlace,
        u.bytes_in(args, m0, m0, s.result, n) matches Some(b) ==> u.makes_bits(
            args,
            m0,
            s.result,
            n,
            b,
        ),
{
    let g = s.result;
    assert(u.p.gives[g].into == ResultPlace::InPlace(s.pool.0) && u.element(g) == s.k.t.element && (
    s.k.t.element is U8 || s.k.t.element is U16 || s.k.t.element is U32)) by {
        reveal(rows_lie);
    }
    if let Some(b) = u.bytes_in(args, m0, m0, g, n) {
        assert forall|by: (int, int, HloIndex), own: RunsOwn| #[trigger]
            u.stands_at(g, n, by) && #[trigger] is_own(own) implies (u.p.outputs[by.1](
            u.start(args, m0, own),
        ).at)(by.0, by.2) == element_of(u.rd, s.k.t.element, b) by {
            lemma_row_stays(u, s, (args, m0), n, (by, own));
        }
        reveal(UnitBytes::makes_bits);
    }
}

/// One chip's copy of such an element.
proof fn lemma_row_stays(
    u: UnitBytes,
    s: RowsLeft,
    (args, m0): (Args, Mem),
    n: int,
    (by, own): ((int, int, HloIndex), RunsOwn),
)
    requires
        rows_lie(u.p, s) && leaves_all_rows(u.p, u.rd, u.k, s) && rows_are_named(u, s),
        u.starts(args, m0) && !u.is_named(args, m0, s.result, n),
        u.stands_at(s.result, n, by) && u.bytes_in(args, m0, m0, s.result, n) is Some,
    ensures
        (u.p.outputs[by.1](u.start(args, m0, own)).at)(by.0, by.2) == element_of(
            u.rd,
            s.k.t.element,
            u.bytes_in(args, m0, m0, s.result, n)->0,
        ),
{
    let (g, l, run, i) = (s.result, launch_of(u.k), (args, m0, u.exact, own), by.2);
    let w = u.start(args, m0, own);
    assert(launched(u.p, u.k, args, m0)) by {
        reveal(UnitBytes::starts);
    }
    assert(s.k.fits() && (s.k.t.element is U8 || s.k.t.element is U16 || s.k.t.element is U32)
        && u.p.gives[g].array.ty == s.k.t && lies_alone(u.p, g, s.chip) && u.p.gives[g].into
        == ResultPlace::InPlace(s.pool.0) && is_argument(u.p, s.pool, s.k.t, s.chip) && s.a.pool
        == input(s.pool.1, s.k.t)) by {
        reveal(rows_lie);
    }
    assert(by.0 == s.chip && inside(s.k.t.shape, i) && flat(s.k.t.shape, i) == n && gives_pool(
        u.p,
        s,
        by.1,
    )) by {
        reveal(UnitBytes::stands_at);
    }
    assert(row_left_at(s.k, s.rows, s.a, u.p.outputs[by.1], (w, s.chip), i)) by {
        reveal(leaves_all_rows);
        assert(w == world(u.p, u.rd, l, run.0, run.1, run.2, run.3));
    }
    lemma_place_in_pool(s.k, i);
    let (p, e) = (s.k.place(i), s.k.number(i));
    if s.k.brings(e) {
        assert forall|r: int| 0 <= r < s.rows implies !#[trigger] is_stored_at(
            s.k,
            (s.a.slots)(w),
            s.chip,
            (r, p),
        ) by {
            if is_stored_at(s.k, (s.a.slots)(w), s.chip, (r, p)) {
                assert(names_position(u, s, args, m0, p)) by {
                    reveal(rows_are_named);
                }
                reveal(names_position);
                assert(u.is_named(args, m0, g, p * s.k.wide + e));
            }
        }
    }
    assert((u.p.outputs[by.1](w).at)(s.chip, i) == ((s.a.pool)(w).at)(s.chip, i)) by {
        reveal(row_left_at);
    }
    assert(taken_at(u.p, l, args, m0, s.pool.0) is Some) by {
        reveal(placed);
        reveal(is_argument);
    }
    lemma_argument_at(u.p, u.rd, u.k, run, s.pool, (s.k.t, s.chip), i);
}

// ---------------------------------------------------------------- What a stored row brings
/// Number `e` of position `p` is an element of the pool, and that position's.
proof fn lemma_number_there(k: RowPool, (p, e): (int, int))
    requires
        k.fits() && 0 <= p < k.places && 0 <= e < k.wide,
    ensures
        ({
            let n = p * k.wide + e;
            0 <= n < volume(k.t.shape) && n / k.wide == p && n % k.wide == e
        }),
{
    reveal(RowPool::fits);
    let n = p * k.wide + e;
    lemma_mul_nonnegative(p, k.wide);
    lemma_mul_is_distributive_add_other_way(k.wide, p, 1);
    lemma_mul_basics(k.wide);
    lemma_mul_inequality(p + 1, k.places, k.wide);
    lemma_fundamental_div_mod_converse(n, k.wide, p, e);
}

/// **The numbers**: behind a run each number that a stored row brings stands at the row's place in
/// the pool, as the bytes of the number that the program has of it.
pub proof fn lemma_row_lands(u: UnitBytes, s: RowsLeft, run: ByteLaunch, (r, p, e): (int, int, int))
    requires
        rows_lie(u.p, s) && leaves_all_rows(u.p, u.rd, u.k, s) && u.happened(run),
        0 <= r < s.rows && 0 <= p < s.k.places && s.k.brings(e),
        is_stored_at(s.k, (s.a.slots)(u.start(run.args, run.m0, run.own)), s.chip, (r, p)),
    ensures
        u.bytes_in(run.args, run.m0, run.m1, s.result, p * s.k.wide + e) matches Some(b)
            && holds_element(
            u.rd,
            s.k.t.element,
            cell((s.a.new)(u.start(run.args, run.m0, run.own)), s.chip, r, e - s.k.first),
            b,
        ),
{
    let (g, l, n) = (s.result, launch_of(u.k), p * s.k.wide + e);
    let w = u.start(run.args, run.m0, run.own);
    assert(launched(u.p, u.k, run.args, run.m0) && ran_by(
        u.p,
        u.rd,
        l,
        run.args,
        (run.m0, run.m1),
        u.exact,
        run.own,
    )) by {
        reveal(UnitBytes::happened);
        reveal(UnitBytes::starts);
    }
    assert(s.k.fits() && 0 <= g < u.p.gives.len() && u.p.gives[g].array.ty == s.k.t && lies_alone(
        u.p,
        g,
        s.chip,
    )) by {
        reveal(rows_lie);
    }
    assert(0 <= e < s.k.wide) by {
        reveal(RowPool::fits);
    }
    lemma_number_there(s.k, (p, e));
    let there = element_bytes(run.m1, given_at(u.p, l, run.args, run.m0, g)->0, s.k.t.element, n);
    assert(there is Some && exists|by: (int, int, HloIndex)| #[trigger]
        left_by(u.p, w, u.rd, g, n, there->0, by)) by {
        reveal(ran_by);
    }
    let by = choose|by: (int, int, HloIndex)| #[trigger] left_by(u.p, w, u.rd, g, n, there->0, by);
    let i = by.2;
    assert(by.0 == s.chip && inside(s.k.t.shape, i) && flat(s.k.t.shape, i) == n && gives_pool(
        u.p,
        s,
        by.1,
    ) && holds_element(u.rd, s.k.t.element, (u.p.outputs[by.1](w).at)(s.chip, i), there->0)) by {
        reveal(left_by);
    }
    assert(row_left_at(s.k, s.rows, s.a, u.p.outputs[by.1], (w, s.chip), i)) by {
        reveal(leaves_all_rows);
        let at = (run.args, run.m0, u.exact, run.own);
        assert(launched(u.p, u.k, at.0, at.1));
        assert(w == world(u.p, u.rd, l, at.0, at.1, at.2, at.3));
    }
    assert(s.k.place(i) == p && s.k.number(i) == e);
    reveal(row_left_at);
}

} // verus!

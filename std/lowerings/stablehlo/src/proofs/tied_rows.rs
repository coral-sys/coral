//! **All rows of a request in the step are tied, where each of them sees the one before it**
//! (`lemma_rows_tied`): an operand that goes on with the step's rows takes from each of them that
//! its row sees. Through a window a row may see less than all of its request, but it sees the row
//! before it, and that one the next. So a set of rows that holds together has all of them or none.
//!
//! What a unit's promise says of a row it says under this tie alone: that two rows are of one
//! request is not enough ([`crate::meaning::requests`]). A unit whose ports are all plain inputs
//! ties no row to another.
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, lists::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::Affine;
use vstd::prelude::*;

verus! {

/// What an operand goes on from and with: its port, its body node and its count.
pub type GoesOn = (nat, nat, Affine);

/// **The operand's count of row `i` has the row before it too**: behind the port's members it
/// counts two of the step's rows or more, and no more than there are up to `i`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn sees_the_last(u: Lowered, own: GoesOn, r: ProgramLaunch, i: int) -> bool {
    let old = member_count(r.m0, r.args, u.k.inputs[own.0 as int], i);
    carry_eval(r.m0, r.args, u.k, own.0, own.2, i) matches Some(n) && old + 2 <= n <= old + i + 1
}

/// **Each row of `rows.0 ..= rows.1` but the first takes from the one before it**, by operand `a`
/// of node `b`. Nothing is asked of the numbers that a row has: that one is tied to a row without
/// numbers is what a unit's promise goes by.
#[verifier::opaque]
pub open spec fn each_sees_the_last(
    u: Lowered,
    (b, a): (int, int),
    own: GoesOn,
    r: ProgramLaunch,
    rows: (int, int),
) -> bool {
    &&& 0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len() && u.k.body[b].args[a]
        == goes_on_up_to_reader(own)
    &&& u.happened(r) && forall|i: int|
        rows.0 < i <= rows.1 ==> #[trigger] sees_the_last(u, own, r, i) && 0 <= i < item_count(
            r.m0,
            r.args,
            u.k,
        )
}

/// A row takes from the one before it.
proof fn lemma_takes_the_last(
    u: Lowered,
    (b, a): (int, int),
    own: GoesOn,
    r: ProgramLaunch,
    (rows, i): ((int, int), int),
)
    requires
        each_sees_the_last(u, (b, a), own, r, rows) && rows.0 < i <= rows.1,
    ensures
        takes_from(u.k, u.unit(r), i, i - 1) && 0 <= i < item_count(r.m0, r.args, u.k),
{
    reveal(each_sees_the_last);
    let ev = u.unit(r);
    assert(sees_the_last(u, own, r, i));
    let old = member_count(r.m0, r.args, u.k.inputs[own.0 as int], i);
    let first = old + i + 1 - carry_eval(r.m0, r.args, u.k, own.0, own.2, i)->0;
    assert(entry(ev) == r.m0 && ev.args == r.args);
    lemma_takes_rows(u.k, ev, i, (b, a), own, first);
    assert(takes_from(u.k, ev, i, i - 1));
}

/// A set that holds together has row `i` just where it has the first.
proof fn lemma_as_the_first(
    u: Lowered,
    (b, a): (int, int),
    own: GoesOn,
    r: ProgramLaunch,
    (rows, i): ((int, int), int),
    s: ISet<int>,
)
    requires
        each_sees_the_last(u, (b, a), own, r, rows) && rows.0 <= i <= rows.1,
        holds_together(u.k, u.unit(r), s),
    ensures
        s.contains(rows.0) <==> s.contains(i),
    decreases i - rows.0,
{
    if rows.0 < i {
        lemma_as_the_first(u, (b, a), own, r, (rows, i - 1), s);
        lemma_takes_the_last(u, (b, a), own, r, (rows, i));
        let ev = u.unit(r);
        assert(entry(ev) == r.m0 && ev.args == r.args);
        reveal(holds_together);
        assert(takes_from(u.k, ev, i, i - 1));
    }
}

/// **So a node of any of them may rest on all.**
pub(crate) proof fn lemma_rows_tied(
    u: Lowered,
    (b, a): (int, int),
    own: GoesOn,
    r: ProgramLaunch,
    (rows, i, h): ((int, int), int, int),
)
    requires
        each_sees_the_last(u, (b, a), own, r, rows),
        rows.0 <= i <= rows.1 && rows.0 <= h <= rows.1,
    ensures
        rows_with(u.k, u.unit(r), i, h),
{
    assert forall|s: ISet<int>| #[trigger]
        holds_together(u.k, u.unit(r), s) && s.contains(i) implies s.contains(h) by {
        lemma_as_the_first(u, (b, a), own, r, (rows, i), s);
        lemma_as_the_first(u, (b, a), own, r, (rows, h), s);
    }
    reveal(rows_with);
}

} // verus!

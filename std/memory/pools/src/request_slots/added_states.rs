//! **Which states came with a record**: those of its batched requests, each in the unit that the
//! request wrote, and no other. The store's history of what the kernels leave in the units follows
//! this.
use super::*;

verus! {

/// After the first `n` rows of a record every state is one of theirs, or was there. The request
/// slot of each goes on from the unit that its row wrote.
#[verifier::opaque]
pub open spec fn states_came(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<(usize, u64)>,
    words: Seq<UnitWords>,
) -> bool {
    &&& forall|u: int|
        0 <= u < was.units() && (forall|i: int|
            0 <= i < words.len() ==> u != (#[trigger] words[i]).write_unit) && (
        #[trigger] now.state_in(u)) is Some ==> now.state_in(u) == was.state_in(u)
    &&& forall|i: int|
        0 <= i < words.len() ==> now.next_unit_words((#[trigger] rows[i]).0 as int).read_unit
            == words[i].write_unit
}

/// No row went yet.
pub(super) proof fn lemma_none_came(
    u: RecurrentStatePool,
    rows: Seq<(usize, u64)>,
    words: Seq<UnitWords>,
)
    requires
        words.len() == 0,
    ensures
        states_came(u, u, rows, words),
{
    reveal(states_came);
}

/// One row more.
pub(super) proof fn lemma_one_came(
    was: RecurrentStatePool,
    before: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<(usize, u64)>,
    words: Seq<UnitWords>,
)
    requires
        0 < words.len() <= rows.len() && states_came(was, before, rows, words.drop_last()),
        before.units() == was.units() && before.request_slots() == was.request_slots(),
        forall|x: int| 0 <= x < rows.len() ==> (#[trigger] rows[x]).0 < was.request_slots(),
        forall|x: int, y: int|
            0 <= x < y < rows.len() ==> (#[trigger] rows[x]).0 != (#[trigger] rows[y]).0,
        now.unchanged_except(before, rows[words.len() - 1].0 as int) && now.no_state_new(
            before,
            words.last().write_unit as int,
        ),
        now.next_unit_words(rows[words.len() - 1].0 as int).read_unit == words.last().write_unit,
    ensures
        states_came(was, now, rows, words),
{
    reveal(states_came);
    reveal(RecurrentStatePool::unchanged_except);
    reveal(RecurrentStatePool::no_state_new);
    let (i, less) = (words.len() - 1, words.drop_last());
    assert forall|u: int|
        0 <= u < was.units() && (forall|x: int|
            0 <= x < words.len() ==> u != (#[trigger] words[x]).write_unit) && (
        #[trigger] now.state_in(u)) is Some implies now.state_in(u) == was.state_in(u) by {
        assert(u != words[i].write_unit);
        assert(now.state_in(u) == before.state_in(u));
        assert forall|x: int| 0 <= x < less.len() implies u != (#[trigger] less[x]).write_unit by {
            assert(less[x] == words[x]);
        }
    }
    assert forall|x: int| 0 <= x < words.len() implies now.next_unit_words(
        (#[trigger] rows[x]).0 as int,
    ).read_unit == words[x].write_unit by {
        if x < i {
            assert(less[x] == words[x]);
            assert(rows[x].0 != rows[i].0);
            assert(now.slot_unchanged(before, rows[x].0 as int));
        }
    }
}

/// The same after rows whose steps wait for their verdict: every state is that of one of these
/// steps, or was there.
#[verifier::opaque]
pub open spec fn step_states_came(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<usize>,
    n: int,
) -> bool {
    forall|u: int|
        0 <= u < was.units() && (forall|i: int, j: int|
            0 <= i < n && 0 <= j < now.unjudged_step_count(rows[i] as int) ==> u
                != #[trigger] now.unjudged_unit(rows[i] as int, j)) && (#[trigger] now.state_in(
            u,
        )) is Some ==> now.state_in(u) == was.state_in(u)
}

/// One row more.
pub(super) proof fn lemma_one_step_came(
    was: RecurrentStatePool,
    before: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<usize>,
    i: int,
)
    requires
        0 <= i < rows.len() && step_states_came(was, before, rows, i) && before.units()
            == was.units() && before.request_slots() == was.request_slots(),
        forall|x: int| 0 <= x < rows.len() ==> #[trigger] rows[x] < was.request_slots(),
        forall|x: int, y: int| 0 <= x < y < rows.len() ==> #[trigger] rows[x] != #[trigger] rows[y],
        now.unchanged_except(before, rows[i] as int) && now.no_state_beside(before, rows[i] as int),
    ensures
        step_states_came(was, now, rows, i + 1),
{
    reveal(step_states_came);
    reveal(RecurrentStatePool::unchanged_except);
    reveal(RecurrentStatePool::same_unjudged_units);
    reveal(RecurrentStatePool::no_state_beside);
    assert forall|u: int|
        0 <= u < was.units() && (forall|x: int, j: int|
            0 <= x < i + 1 && 0 <= j < now.unjudged_step_count(rows[x] as int) ==> u
                != #[trigger] now.unjudged_unit(rows[x] as int, j)) && (#[trigger] now.state_in(
            u,
        )) is Some implies now.state_in(u) == was.state_in(u) by {
        assert forall|j: int| 0 <= j < now.unjudged_step_count(rows[i] as int) implies u
            != #[trigger] now.unjudged_unit(rows[i] as int, j) by {}
        assert(now.state_in(u) == before.state_in(u));
        assert forall|x: int, j: int|
            0 <= x < i && 0 <= j < before.unjudged_step_count(rows[x] as int) implies u
            != #[trigger] before.unjudged_unit(rows[x] as int, j) by {
            assert(rows[x] != rows[i]);
            assert(now.slot_unchanged(before, rows[x] as int));
            assert(now.same_unjudged_unit(before, rows[x] as int, j));
        }
    }
}

} // verus!

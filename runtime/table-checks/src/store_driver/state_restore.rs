//! **A record that brings one state back, in the session's stores**: which store can take the state
//! ([`RestoreRole`]), and what such a record leaves in each store (`lists_restored_state`). In the
//! store that its plan names it leaves one pair, the unit and its step. In the others it leaves
//! nothing.
//!
//! The unit is known only when the request slots have taken the state, and from then on nothing may
//! refuse. So there are two calls. The first asks whether the stores can take the state
//! (`RequestStores::can_restore`), and changes nothing. The second comes after the call to the
//! request slots, makes the actions (`RequestStores::restore_actions`), and cannot fail.
//!
//! `lists_restored_state` refuses a record that leaves a pair in a second store, one that also
//! reads, and one with another step or another unit.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;

verus! {

/// What a store does when a record brings a state back into one of the session's stores.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RestoreRole {
    /// It takes the state. The request slots have its units, so they say which unit belongs to the
    /// request.
    Takes,
    /// The state goes into another store. No plan has this one, so nobody reads there.
    Beside,
    /// Neither. The store finds its units itself, and does not follow the request slots.
    Never,
}

/// Where a state was brought back to: the store, by its number in the list, the unit, and the step
/// after which the state is.
pub ghost struct RestoredStateAt {
    /// The store.
    pub store: int,
    /// The unit.
    pub unit: int,
    /// The step.
    pub step: nat,
}

/// The history entry of a record that leaves one state in unit `unit` and does nothing else in the
/// store.
// verus-lint: allow(no-new-open-spec): the record's one pair
pub open spec fn one_left(unit: int, step: nat) -> InvocationCellAccess {
    one_run(ISet::empty(), ISet::new(|p: CellStep| p == (unit_of(unit), StepId(step))))
}

/// The entry lists exactly that state.
pub proof fn lemma_one_left(unit: int, step: nat)
    ensures
        forall|p: CellStep| !#[trigger] one_left(unit, step).reads(p),
        forall|p: CellStep| #[trigger]
            one_left(unit, step).leaves(p) <==> p == (unit_of(unit), StepId(step)),
{
    lemma_one_run(ISet::empty(), ISet::new(|p: CellStep| p == (unit_of(unit), StepId(step))));
}

/// What the units hold when the state after step `step` has come into unit `unit`.
// verus-lint: allow(no-new-open-spec): one unit more
pub open spec fn held_back(held: CellContents, unit: int, step: u64) -> CellContents {
    |c: StoreCell|
        if c == unit_of(unit) {
            Some(step)
        } else {
            held(c)
        }
}

/// What the record leaves in store `g`.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn left_in_store(b: Option<RestoredStateAt>, g: int) -> InvocationCellAccess {
    match b {
        Some(b) => if g == b.store {
            one_left(b.unit, b.step)
        } else {
            untouched()
        },
        None => untouched(),
    }
}

/// **`l` is what a record that brings back `b` lists**, store by store. If `b` is `None`, it lists
/// nothing in any of them.
#[verifier::opaque]
pub open spec fn lists_restored_state(
    l: Seq<InvocationCellAccess>,
    b: Option<RestoredStateAt>,
) -> bool {
    &&& b matches Some(b) ==> 0 <= b.store < l.len()
    &&& forall|g: int| 0 <= g < l.len() ==> #[trigger] l[g] == left_in_store(b, g)
}

/// **The actions are those of a record that brought one state back**, for stores with these numbers
/// of units. They have one entry for each store, and tell no kernel of a unit. The state is not in
/// unit 0, which belongs to nobody.
#[verifier::opaque]
pub open spec fn restores_one_state<S: RequestStores>(
    actions: S::Actions,
    units: Seq<nat>,
    b: RestoredStateAt,
) -> bool {
    &&& 0 < b.unit && lists_restored_state(S::lists(actions), Some(b)) && S::lists(actions).len()
        == units.len() && S::words_of(actions).len() == units.len()
    &&& forall|g: int|
        0 <= g < units.len() ==> (#[trigger] S::words_of(actions)[g]).writes.len() == 0
            && S::words_of(actions)[g].reads.len() == 0
}

/// Where the state goes, for the stores after the first: the store's number less one, or `None` if
/// it was the first.
// verus-lint: allow(no-new-open-spec): one subtraction
pub open spec fn past_first(to: Option<usize>) -> Option<usize> {
    match to {
        Some(g) if g > 0 => Some((g - 1) as usize),
        _ => None,
    }
}

/// `past_first`, computed.
pub(super) fn past_first_x(to: Option<usize>) -> (r: Option<usize>)
    ensures
        r == past_first(to),
{
    match to {
        Some(g) if g > 0 => Some(g - 1),
        _ => None,
    }
}

/// The state, if it goes into the first store.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn for_first(to: Option<usize>, unit: u32, step: u64) -> Option<(u32, u64)> {
    if to == Some(0usize) {
        Some((unit, step))
    } else {
        None
    }
}

/// Where the state goes, in the proof's numbers.
// verus-lint: allow(no-new-open-spec): three numbers
pub open spec fn restored_state_at(to: Option<usize>, unit: u32, step: u64) -> Option<
    RestoredStateAt,
> {
    match to {
        Some(g) => Some(RestoredStateAt { store: g as int, unit: unit as int, step: step as nat }),
        None => None,
    }
}

/// The first store's entry followed by those of the rest is the list for all stores.
pub(super) proof fn lemma_lists_before(
    first: InvocationCellAccess,
    rest: Seq<InvocationCellAccess>,
    to: Option<usize>,
    unit: u32,
    step: u64,
)
    requires
        first == left_in_store(restored_state_at(to, unit, step), 0),
        lists_restored_state(rest, restored_state_at(past_first(to), unit, step)),
    ensures
        lists_restored_state(seq![first] + rest, restored_state_at(to, unit, step)),
{
    reveal(lists_restored_state);
    let l = seq![first] + rest;
    assert forall|g: int| 0 <= g < l.len() implies #[trigger] l[g] == left_in_store(
        restored_state_at(to, unit, step),
        g,
    ) by {
        if g > 0 {
            assert(l[g] == rest[g - 1]);
        }
    }
}

/// Planted: **a second state, or a second store**: a record that leaves the state in two stores is
/// refused.
pub proof fn lemma_two_stores_refused(l: Seq<InvocationCellAccess>, b: RestoredStateAt, g: int)
    requires
        0 <= g < l.len() && g != b.store && l[g] == one_left(b.unit, b.step),
    ensures
        !lists_restored_state(l, Some(b)),
{
    reveal(lists_restored_state);
    lemma_one_left(b.unit, b.step);
    lemma_one_run(ISet::empty(), ISet::empty());
    assert(l[g].leaves((unit_of(b.unit), StepId(b.step))) && !untouched().leaves(
        (unit_of(b.unit), StepId(b.step)),
    ));
}

/// Planted: **the state of an older step**: a record that lists another step than the one that is
/// said is refused.
pub proof fn lemma_other_step_refused(l: Seq<InvocationCellAccess>, b: RestoredStateAt, step: nat)
    requires
        0 <= b.store < l.len() && l[b.store] == one_left(b.unit, step) && step != b.step,
    ensures
        !lists_restored_state(l, Some(b)),
{
    reveal(lists_restored_state);
    lemma_one_left(b.unit, b.step);
    lemma_one_left(b.unit, step);
    assert(l[b.store].leaves((unit_of(b.unit), StepId(step))) && !one_left(b.unit, b.step).leaves(
        (unit_of(b.unit), StepId(step)),
    ));
}

} // verus!

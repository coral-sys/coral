//! **The kinds of state that requests keep between records, as plugins.** A page, a request's
//! buffer part and an output kept on the GPU are each one: a type with a [`StoreSpec`]. A root
//! lists them in its library ([`KeepsStores`]), as it lists its operators, and no list here is
//! closed.
//!
//! A kind says which entry facts are about its state (`StoreSpec::is_about`) and what every plan
//! owes such a fact (`StoreSpec::kept_by_plans`), and its check decides the second. It also says
//! which exit facts are what a record leaves of the state (`StoreSpec::is_left`), so that nobody
//! takes them for an output. That a session has a source for the fact is the kind's other half,
//! above this crate (coral-runtime-table-checks, `stores::StoreSourced`).
//!
//! An entry fact of no listed kind, that is no word of its record and no weight, is refused
//! (`entry_kinds`), and so is one that two listed kinds are about. So a library that lists nothing
//! takes only deployments that keep nothing.
#[cfg(verus_keep_ghost)]
use crate::{
    kept_buffer_parts::buffer_parts_followed, kept_cells_kind::kept_cells, kept_named::kept_placed,
    kept_picks::picks_followed, kept_cache_writes::cache_writes_at_slots,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::*;
use coral_graph_ir::plugin::list::{Cons, Named};
use coral_plan_ir::plugin::Plugins;
use coral_plan_ir::refusal::*;
use coral_plan_units::key_forms::KeyParts;
use vstd::prelude::*;

verus! {

/// **What `verify_plan` has found of the plans of every library before it asks the library's
/// kinds**: the pages, the buffer parts and the outputs kept in place are kept as Coral's own kinds
/// ask it. So those kinds do not ask it a second time.
#[verifier::opaque]
pub open spec fn kept_in_every_library(d: DeploymentData, n: KeyParts) -> bool {
    kept_placed(d) && cache_writes_at_slots(d) && kept_cells(d) && buffer_parts_followed(d, n)
        && picks_followed(d, n)
}

/// **One kind of kept state**, a plugin.
pub trait StoreSpec: Named {
    /// The entry fact is about a state of this kind. Read off the fact alone.
    spec fn is_about(a: AssertData) -> bool;

    /// The exit fact is what a record leaves of a state of this kind, at a place that a word of the
    /// record names. Such a fact is no output. One whose place no word names is judged as an
    /// output, whatever a kind says of it (coral-runtime-table-checks,
    /// `record_exits::exit_picked`). Read off the fact alone.
    spec fn is_left(a: AssertData) -> bool;

    /// **What the plans owe the facts of this kind**: every plan leaves each such value where a
    /// later record reads it. `n`: how the deployment's keys name steps.
    spec fn kept_by_plans(d: DeploymentData, n: KeyParts) -> bool;

    /// `is_about`, decided. A `false` counts too: with it no second kind is about a fact of the
    /// first (`StoreList::alone`).
    fn check_is_about(a: &AssertData, steps: &mut u64) -> (r: bool)
        ensures
            r == Self::is_about(*a),
    ;

    /// `is_left`, decided. A `false` counts too (`StoreList::left_once`).
    fn check_is_left(a: &AssertData, steps: &mut u64) -> (r: bool)
        ensures
            r == Self::is_left(*a),
    ;

    /// The kind's check of a deployment, whose input lengths `verify_plan` has bounded before it,
    /// and of which it has found `kept_in_every_library`.
    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>)
        requires
            input_bounds_ok(*d) && kept_in_every_library(*d, *n),
        ensures
            r is Ok ==> Self::kept_by_plans(*d, *n),
    ;
}

/// **The kinds that a library lists**: `()`, or a kind before others ([`Cons`], written
/// `list![A, B]`).
pub trait StoreList {
    /// Some kind of the list is about `a`.
    spec fn knows(a: AssertData) -> bool;

    /// No two kinds of the list are about `a`: else each could leave the fact to the other.
    spec fn alone(a: AssertData) -> bool;

    /// Some kind of the list leaves what `a` says.
    spec fn left(a: AssertData) -> bool;

    /// **Exactly one kind of the list does.** Of two, each could take it for the other's.
    spec fn left_once(a: AssertData) -> bool;

    /// Every kind of the list has its facts kept.
    spec fn all_kept(d: DeploymentData, n: KeyParts) -> bool;

    /// `knows`, decided.
    fn knows_x(a: &AssertData, steps: &mut u64) -> (r: bool)
        ensures
            r == Self::knows(*a),
    ;

    /// `alone`, decided.
    fn alone_x(a: &AssertData, steps: &mut u64) -> (r: bool)
        ensures
            r == Self::alone(*a),
    ;

    /// `left`, decided.
    fn left_x(a: &AssertData, steps: &mut u64) -> (r: bool)
        ensures
            r == Self::left(*a),
    ;

    /// `left_once`, decided.
    fn left_once_x(a: &AssertData, steps: &mut u64) -> (r: bool)
        ensures
            r == Self::left_once(*a),
    ;

    /// The check of every kind, in the list's order. Refused by the first that refuses.
    fn check_all(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>)
        requires
            input_bounds_ok(*d) && kept_in_every_library(*d, *n),
        ensures
            r is Ok ==> Self::all_kept(*d, *n),
    ;
}

impl StoreList for () {
    open spec fn knows(a: AssertData) -> bool {
        false
    }

    open spec fn alone(a: AssertData) -> bool {
        true
    }

    open spec fn left(a: AssertData) -> bool {
        false
    }

    open spec fn left_once(a: AssertData) -> bool {
        false
    }

    open spec fn all_kept(d: DeploymentData, n: KeyParts) -> bool {
        true
    }

    fn knows_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        false
    }

    fn alone_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        true
    }

    fn left_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        false
    }

    fn left_once_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        false
    }

    fn check_all(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        Ok(())
    }
}

impl<A: StoreSpec, T: StoreList> StoreList for Cons<A, T> {
    open spec fn knows(a: AssertData) -> bool {
        A::is_about(a) || T::knows(a)
    }

    open spec fn alone(a: AssertData) -> bool {
        !(A::is_about(a) && T::knows(a)) && T::alone(a)
    }

    open spec fn left(a: AssertData) -> bool {
        A::is_left(a) || T::left(a)
    }

    open spec fn left_once(a: AssertData) -> bool {
        if A::is_left(a) {
            !T::left(a)
        } else {
            T::left_once(a)
        }
    }

    open spec fn all_kept(d: DeploymentData, n: KeyParts) -> bool {
        A::kept_by_plans(d, n) && T::all_kept(d, n)
    }

    fn knows_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        A::check_is_about(a, steps) || T::knows_x(a, steps)
    }

    fn alone_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        !(A::check_is_about(a, steps) && T::knows_x(a, steps)) && T::alone_x(a, steps)
    }

    fn left_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        A::check_is_left(a, steps) || T::left_x(a, steps)
    }

    fn left_once_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        if A::check_is_left(a, steps) {
            !T::left_x(a, steps)
        } else {
            T::left_once_x(a, steps)
        }
    }

    fn check_all(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        A::check(d, n, steps)?;
        T::check_all(d, n, steps)
    }
}

/// **A library that says which kinds of state its deployments keep.**
pub trait KeepsStores {
    /// The kinds.
    type Stores: StoreList;
}

impl<O, L, C, D, S: StoreList, K> KeepsStores for Plugins<O, L, C, D, S, K> {
    type Stores = S;
}

} // verus!

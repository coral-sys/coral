//! **An item can compute the right values and store no numbers**: a NaN or an infinity goes out in
//! place of the value that the contract computes. Its contract excuses it (`item_faulted`), so
//! `meets` says nothing of it. What is said here is that its values are right all the same
//! (`item_computed`), and which items of a unit may be so (`numbers_stay_but`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// **Item `i` computed the right values**: its inputs are there, and each value of its body is
/// there, as long as the contract says, and in the relation of its operator. It is the first half
/// of `item_ok`; the second is that the outputs hold these values.
#[verifier::opaque]
pub open spec fn item_computed(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    match item_inputs(sem.codecs, entry(ev), ev.args, k, i) {
        Some(ins) => forall|b: int|
            0 <= b < k.body.len() ==> #[trigger] ev.body_values.contains_key((i, b)) && body_len(
                entry(ev),
                ev.args,
                k,
                i,
                b,
            ) == Some(ev.body_values[(i, b)].len() as int) && (sem.policy.rel)(
                k.body[b].op,
                body_ins(k, ev, ins, i, b),
                ev.body_values[(i, b)],
            ),
        None => false,
    }
}

/// An item that is right computed the right values.
pub proof fn lemma_ok_computed(sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    requires
        item_ok(sem, k, ev, i),
    ensures
        item_computed(sem, k, ev, i),
{
    reveal(item_computed);
}

/// Item `i` computed the right values if it is an item of the unit and its inputs are numbers. One
/// whose inputs are no numbers computes nothing that could be right: a join of rows that are no
/// numbers is such an item.
pub closed spec fn computed_if_fed(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    0 <= i < item_count(entry(ev), ev.args, k) && item_inputs(
        sem.codecs,
        entry(ev),
        ev.args,
        k,
        i,
    ) is Some ==> item_computed(sem, k, ev, i)
}

/// **Numbers stay numbers in `ev`, but for the items `lost`**: an item whose inputs were numbers
/// and that stored a NaN or an infinity is one of them, and computed the right values.
#[verifier::opaque]
pub open spec fn numbers_stay_but(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    lost: ISet<int>,
) -> bool {
    k.body.len() > 0 ==> forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) && item_inputs(
            sem.codecs,
            entry(ev),
            ev.args,
            k,
            i,
        ) is Some && #[trigger] output_nonfinite(sem.codecs, k, ev, i) ==> lost.contains(i)
            && item_computed(sem, k, ev, i)
}

/// With no such item it is what the specification asks (`numbers_stay`).
pub proof fn lemma_none_lost_stays(sem: Sem, k: KernelContract, ev: UnitEvent)
    ensures
        numbers_stay_but(sem, k, ev, ISet::empty()) == numbers_stay(sem, k, ev),
{
    reveal(numbers_stay_but);
    reveal(numbers_stay);
}

/// Where numbers stay numbers they do so whatever items are excused.
pub proof fn lemma_stays_but(sem: Sem, k: KernelContract, ev: UnitEvent, lost: ISet<int>)
    requires
        numbers_stay(sem, k, ev),
    ensures
        numbers_stay_but(sem, k, ev, lost),
{
    reveal(numbers_stay_but);
    reveal(numbers_stay);
}

} // verus!

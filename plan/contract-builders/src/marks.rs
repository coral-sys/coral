//! The marks of the views that a contract says beside a launch or on its slots' lines: each says
//! something where it stands ([`ViewPlace`]), and none is dropped in silence.
use crate::boxes::ViewOf;
use crate::contract::NamedSlot;
use crate::num::{first, WhyNot};
use crate::pin::ViewPlace;
use vstd::prelude::*;

verus! {

/// Each mark of the views says something at the place `at`.
pub closed spec fn all_fit(all: Seq<ViewOf>, at: ViewPlace) -> bool {
    forall|i: int| 0 <= i < all.len() ==> (#[trigger] all[i]).fits(at)
}

/// The first of `all` that was refused, or has a mark that says nothing at the place `at`.
pub(crate) fn why_all_at(all: &Vec<ViewOf>, at: ViewPlace) -> (r: Option<WhyNot>)
    ensures
        r is None ==> all_fit(all@, at),
{
    for i in 0..all.len()
        invariant
            forall|j: int| 0 <= j < i ==> (#[trigger] all@[j]).fits(at),
    {
        let why = all[i].why_at(at);
        if why.is_some() {
            return why;
        }
    }
    None
}

/// Each mark of the views that stand on the slots' lines says something there.
pub closed spec fn slots_fit(slots: Seq<NamedSlot>) -> bool {
    forall|j: int|
        0 <= j < slots.len() ==> all_fit((#[trigger] slots[j]).given.reads@, ViewPlace::Read)
            && all_fit(slots[j].given.writes@, ViewPlace::Written)
}

/// Why the views of the slots' lines are none.
pub(crate) fn refuses_slots(slots: &Vec<NamedSlot>) -> (r: Option<WhyNot>)
    ensures
        r is None ==> slots_fit(slots@),
{
    for j in 0..slots.len()
        invariant
            forall|i: int|
                0 <= i < j ==> all_fit((#[trigger] slots@[i]).given.reads@, ViewPlace::Read)
                    && all_fit(slots@[i].given.writes@, ViewPlace::Written),
    {
        let given = &slots[j].given;
        let why = first(
            why_all_at(&given.reads, ViewPlace::Read),
            why_all_at(&given.writes, ViewPlace::Written),
        );
        if why.is_some() {
            return why;
        }
    }
    None
}

} // verus!
#[cfg(test)]
#[path = "marks_tests.rs"]
mod tests;

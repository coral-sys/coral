//! `meets` for any contract with one event and one item, from that event's and that item's facts.
//! Only this module unfolds `meets`, over an abstract contract, so a proof about a host kernel
//! never does.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {coral_spec::execution::kernel_contract::*, coral_spec::model::eval::Sem};

verus! {

/// **A contract with one event and one item is met** when the event is safe, and the item is
/// correct when it does not fault, and copies exactly.
pub(super) proof fn lemma_meets_one(sem: Sem, k: KernelContract, ev: UnitEvent)
    requires
        ev.events.len() == 1 && k.events.len() == 1,
        event_ok(k.events[0], ev.args, ev.events[0]),
        item_count(entry(ev), ev.args, k) == 1,
        !item_faulted(sem.codecs, k, ev, 0) && mirrors_agree(sem.codecs, k, ev, 0) ==> item_ok(
            sem,
            k,
            ev,
            0,
        ),
        copies_exact(sem.codecs, k, ev, 0),
    ensures
        meets(k, sem, ev),
{
    hide(event_ok);
    hide(item_ok);
    hide(item_faulted);
    hide(mirrors_agree);
    hide(copies_exact);
    hide(item_count);
    hide(all_int_pre);
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0);
    }
    assert forall|i: int| 0 <= i < item_count(entry(ev), ev.args, k) implies {
        &&& !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i)
            ==> #[trigger] item_ok(sem, k, ev, i)
        &&& copies_exact(sem.codecs, k, ev, i)
    } by {
        assert(i == 0);
    }
}

} // verus!

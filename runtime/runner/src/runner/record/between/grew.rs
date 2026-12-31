//! Logs that only grew by entries of earlier records leave the session at rest.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::same_end;
#[cfg(verus_keep_ghost)]
use crate::runner::held::{lemma_known_named_grows, logs_extended};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{lemma_before_empty, lemma_known_before_empty, lemma_known_before_later};
#[cfg(verus_keep_ghost)]
use super::{grew, lemma_grew_facts, lemma_start, ready_for_record, sets_ok};
#[cfg(verus_keep_ghost)]
use super::super::*;
use vstd::prelude::*;

verus! {

/// What `grew` says of the logs of the run.
pub(super) proof fn lemma_grew_logs<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        grew(s0, s1),
    ensures
        logs_extended(s0.logs(), s1.logs()) && s1.sid() == s0.sid() && s1.uses_copy_stream()
            == s0.uses_copy_stream(),
{
    reveal(grew);
    reveal(same_handle);
    reveal(logs_extended);
    s0.lemma_logs_are_logs(s0.logs());
    s1.lemma_logs_are_logs(s1.logs());
    reveal(Sides::logs_are);
    assert forall|x: DeviceId| #[trigger] s0.logs().contains_key(x) implies s1.logs().contains_key(
        x,
    ) && s0.logs()[x].is_prefix_of(s1.logs()[x]) by {
        if exists|d: int|
            0 <= d < s0.devices().len() && #[trigger] s0.devices()[d].view().device == x {
            let d = choose|d: int|
                0 <= d < s0.devices().len() && #[trigger] s0.devices()[d].view().device == x;
            assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
            assert(s1.devices()[d].view().device == x);
        } else {
            let j = choose|j: int|
                0 <= j < s0.hosts().len() && #[trigger] s0.hosts()[j].host() == x;
            assert(s1.hosts()[j].host() == x);
        }
    }
}

/// The logs grew, by nothing, over a call on device `d` that submitted nothing.
pub proof fn lemma_grew_quiet<B: Backend>(s0: Sides<B>, s1: Sides<B>, d: int)
    requires
        s0.inv() && s1.inv(),
        0 <= d < s0.devices().len() == s1.devices().len(),
        s1.sid() == s0.sid() && s1.arena() == s0.arena() && s1.hosts() == s0.hosts(),
        forall|d2: int|
            0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2]
                == s0.devices()[d2],
        same_handle(s0.devices()[d].view(), s1.devices()[d].view()),
        run_log(s1.devices()[d].view()) == run_log(s0.devices()[d].view()),
    ensures
        grew(s0, s1),
{
    reveal(grew);
    reveal(same_handle);
    assert forall|d2: int| 0 <= d2 < s0.devices().len() implies same_handle(
        (#[trigger] s0.devices()[d2]).view(),
        s1.devices()[d2].view(),
    ) && run_log(s0.devices()[d2].view()).is_prefix_of(run_log(s1.devices()[d2].view())) by {
        assert(run_log(s0.devices()[d2].view()) == run_log(s1.devices()[d2].view()));
    }
}

/// A record's submission only makes the logs grow.
pub proof fn lemma_grew_placed<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
)
    requires
        s0.inv() && s1.inv(),
        same_owners(s0, s1),
        placed_ok((s0, s1), k, ws, placed, n),
    ensures
        grew(s0, s1),
{
    reveal(grew);
    s0.lemma_counts();
    assert forall|d: int| 0 <= d < s0.devices().len() implies run_log(
        (#[trigger] s0.devices()[d]).view(),
    ).is_prefix_of(run_log(s1.devices()[d].view())) by {
        assert(grew_by((s0, s1), LogOwner::Device(d as usize), placed, n));
    }
    assert forall|j: int| 0 <= j < s0.hosts().len() implies (
    #[trigger] s0.hosts()[j]).log().is_prefix_of(s1.hosts()[j].log()) by {
        assert(grew_by((s0, s1), LogOwner::Host(j as usize), placed, n));
    }
}

/// Good evidence stays good as the logs grow and later records come next.
pub proof fn lemma_sets_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    ts: Seq<ISet<Know>>,
    k: nat,
    k2: nat,
)
    requires
        sets_ok(s0, ts, k),
        grew(s0, s1),
        k <= k2,
    ensures
        sets_ok(s1, ts, k2),
{
    reveal(sets_ok);
    lemma_grew_logs(s0, s1);
    assert forall|i: int| 0 <= i < ts.len() implies known_named(
        s1.logs(),
        s1.sid(),
        #[trigger] ts[i],
    ) by {
        lemma_known_named_grows(s0.logs(), s1.logs(), s0.sid(), ts[i]);
    }
    lemma_start(k, record_start(k2));
    lemma_known_before_later(ts, record_start(k), record_start(k2));
}

/// The first record may come next on a new session.
pub proof fn lemma_rests_open<B: Backend>(s: Sides<B>)
    requires
        s.inv(),
        s.live(),
        forall|d: int|
            0 <= d < s.devices().len() ==> run_log((#[trigger] s.devices()[d]).view()).len() == 0,
        forall|j: int| 0 <= j < s.hosts().len() ==> (#[trigger] s.hosts()[j]).log().len() == 0,
    ensures
        ready_for_record(s, None, 0),
{
    reveal(ready_for_record);
    reveal(sets_ok);
    lemma_known_before_empty(record_start(0));
    assert forall|d: int| 0 <= d < s.devices().len() implies s.next_on_device(
        d,
        record_start(0),
    ) by {
        lemma_before_empty(run_log(s.devices()[d].view()), record_start(0));
    }
    assert forall|j: int| 0 <= j < s.hosts().len() implies s.next_on_host(j, record_start(0)) by {
        lemma_before_empty(s.hosts()[j].log(), record_start(0));
    }
}

/// **A second hold of the same end serves as well**: what is asked of an end is asked of its
/// `Done`.
pub proof fn lemma_rests_again<B: Backend>(
    s: Sides<B>,
    seen: Option<SeenEnd>,
    again: Option<SeenEnd>,
    k: nat,
)
    requires
        ready_for_record(s, seen, k) && same_end(seen, again),
    ensures
        ready_for_record(s, again, k),
{
    reveal(ready_for_record);
    assert(seen_sets(again) == seen_sets(seen));
}

/// **An end that the host saw before a record still serves the next one**, whatever end that record
/// left (`left`).
pub proof fn lemma_rests_later<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    seen: Option<SeenEnd>,
    left: Option<SeenEnd>,
    k: nat,
    k2: nat,
)
    requires
        ready_for_record(s0, seen, k) && ready_for_record(s1, left, k2) && grew(s0, s1) && k <= k2,
    ensures
        ready_for_record(s1, seen, k2),
{
    reveal(ready_for_record);
    lemma_sets_grew(s0, s1, seen_sets(seen), k, k2);
    lemma_grew_facts(s0, s1);
}

/// The next record may still come after a call that submitted nothing and left the session live.
pub proof fn lemma_rests_quiet<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    seen: Option<SeenEnd>,
    k: nat,
    d: int,
)
    requires
        ready_for_record(s0, seen, k),
        grew(s0, s1),
        0 <= d < s0.devices().len(),
        s1.hosts() == s0.hosts(),
        forall|d2: int|
            0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2]
                == s0.devices()[d2],
        run_log(s1.devices()[d].view()) == run_log(s0.devices()[d].view()),
        s1.live(),
    ensures
        ready_for_record(s1, seen, k),
{
    reveal(ready_for_record);
    lemma_sets_grew(s0, s1, seen_sets(seen), k, k);
    lemma_grew_logs(s0, s1);
    reveal(grew);
    assert forall|d2: int| 0 <= d2 < s1.devices().len() implies s1.next_on_device(
        d2,
        record_start(k),
    ) by {
        assert(s0.next_on_device(d2, record_start(k)));
        assert(run_log(s1.devices()[d2].view()) == run_log(s0.devices()[d2].view()));
    }
    assert forall|j: int| 0 <= j < s1.hosts().len() implies s1.next_on_host(j, record_start(k)) by {
        assert(s0.next_on_host(j, record_start(k)));
    }
}

} // verus!

//! **Every slice that was placed went out as one replay** (`replays_sent`): what `submit_record`
//! says on Ok of the slices it was given. `entries_match_events` says what a replay entry holds if
//! there is one; this says that there is one.
//!
//! An event that went out by itself lies in no slice (`lemma_event_sent`); a slice's events share
//! its one new entry (`replay_slice::lemma_slice_sent`); and an entry stays where it is as the logs
//! grow (`lemma_sent_kept`).
#[cfg(verus_keep_ghost)]
use super::runs_at::RunAt;
use super::*;

verus! {

/// **Each slice of `at` went out as one replay, as far as it was placed**: every event of it that
/// `placed` has is at the place of the slice's first event, and the entry there is a replay. Of an
/// event in no slice it says nothing, so with no slice it says nothing at all.
#[verifier::opaque]
pub open spec fn replays_sent<B: Backend>(
    s: Sides<B>,
    placed: Seq<(LogOwner, nat)>,
    at: Seq<RunAt>,
) -> bool {
    forall|n: int, i: int|
        #![trigger at[n], placed[i]]
        0 <= n < at.len() && at[n].lo <= i < at[n].hi && i < placed.len() ==> {
            &&& placed[i] == placed[at[n].lo as int]
            &&& owner_in(s, placed[i].0) && placed[i].1 < log_of(s, placed[i].0).len() && log_of(
                s,
                placed[i].0,
            )[placed[i].1 as int] is Replay
        }
}

/// What `replays_sent` says of event `i` of slice `n`, for a reader outside this module.
pub proof fn lemma_replay_sent<B: Backend>(
    s: Sides<B>,
    placed: Seq<(LogOwner, nat)>,
    at: Seq<RunAt>,
    n: int,
    i: int,
)
    requires
        replays_sent(s, placed, at),
        0 <= n < at.len(),
        at[n].lo <= i < at[n].hi,
        i < placed.len(),
    ensures
        placed[i] == placed[at[n].lo as int],
        owner_in(s, placed[i].0) && placed[i].1 < log_of(s, placed[i].0).len(),
        log_of(s, placed[i].0)[placed[i].1 as int] is Replay,
{
    reveal(replays_sent);
    assert(at[n].lo <= i && placed[i] == placed[i]);
}

/// Each slice ends before every later one starts, so an event lies in one of them at most.
#[verifier::opaque]
pub open spec fn slices_apart(at: Seq<RunAt>) -> bool {
    forall|a: int, b: int| 0 <= a < b < at.len() ==> (#[trigger] at[a]).hi <= (#[trigger] at[b]).lo
}

/// The slices that a work list left out are apart.
pub(super) proof fn lemma_rest_apart(w: WorkList, at: Seq<RunAt>)
    requires
        holds_unsliced_events(w, at),
    ensures
        slices_apart(at),
{
    reveal(holds_unsliced_events);
    reveal(slices_apart);
    assert forall|a: int, b: int| 0 <= a < b < at.len() implies (#[trigger] at[a]).hi <= (
    #[trigger] at[b]).lo by {
        lemma_slices_order(at, a, b);
    }
}

/// Each slice has an event, and all of its events are among the first `n`.
#[verifier::opaque]
pub open spec fn slices_within(at: Seq<RunAt>, n: int) -> bool {
    forall|m: int| 0 <= m < at.len() ==> (#[trigger] at[m]).lo < at[m].hi <= n
}

/// The slices that a work list left out are slices of it.
pub proof fn lemma_rest_within(w: WorkList, at: Seq<RunAt>)
    requires
        holds_unsliced_events(w, at),
    ensures
        slices_within(at, w@.len() as int),
{
    reveal(holds_unsliced_events);
    reveal(slices_within);
}

/// Every log of `s.0` is the start of the same owner's log of `s.1`.
pub(super) open spec fn logs_longer<B: Backend>(s: (Sides<B>, Sides<B>)) -> bool {
    forall|owner: LogOwner| #[trigger]
        owner_in(s.0, owner) ==> owner_in(s.1, owner) && log_of(s.0, owner).is_prefix_of(
            log_of(s.1, owner),
        )
}

/// One event's entry makes one log longer.
pub(super) proof fn lemma_longer_step<B: Backend>(
    s: (Sides<B>, Sides<B>),
    at: EventRef,
    owner: LogOwner,
)
    requires
        stepped(s.0, s.1, at, owner),
    ensures
        logs_longer(s),
{
    assert forall|r: LogOwner| #[trigger] owner_in(s.0, r) implies owner_in(s.1, r) && log_of(
        s.0,
        r,
    ).is_prefix_of(log_of(s.1, r)) by {
        match r {
            LogOwner::Device(d) => assert(s.1.devices()[d as int] == s.1.devices()[d as int]),
            LogOwner::Host(j) => assert(s.1.hosts()[j as int] == s.1.hosts()[j as int]),
        }
    }
}

/// Nothing is placed yet.
pub(super) proof fn lemma_sent_none<B: Backend>(s: Sides<B>, at: Seq<RunAt>)
    ensures
        replays_sent(s, Seq::empty(), at),
{
    reveal(replays_sent);
}

/// **What was sent stays sent** as the logs grow.
pub(super) proof fn lemma_sent_kept<B: Backend>(
    s: (Sides<B>, Sides<B>),
    placed: Seq<(LogOwner, nat)>,
    at: Seq<RunAt>,
)
    requires
        replays_sent(s.0, placed, at),
        logs_longer(s),
    ensures
        replays_sent(s.1, placed, at),
{
    reveal(replays_sent);
    assert forall|n: int, i: int|
        #![trigger at[n], placed[i]]
        0 <= n < at.len() && at[n].lo <= i < at[n].hi && i < placed.len() implies {
        &&& placed[i] == placed[at[n].lo as int]
        &&& owner_in(s.1, placed[i].0) && placed[i].1 < log_of(s.1, placed[i].0).len() && log_of(
            s.1,
            placed[i].0,
        )[placed[i].1 as int] is Replay
    } by {
        assert(owner_in(s.0, placed[i].0));
        assert(log_of(s.1, placed[i].0)[placed[i].1 as int] == log_of(
            s.0,
            placed[i].0,
        )[placed[i].1 as int]);
    }
}

/// **An event that went out by itself** lies in no slice, so it breaks none.
pub(super) proof fn lemma_event_sent<B: Backend>(
    s: (Sides<B>, Sides<B>),
    placed: Seq<(LogOwner, nat)>,
    at: Seq<RunAt>,
    x: (LogOwner, nat),
)
    requires
        replays_sent(s.0, placed, at),
        logs_longer(s),
        !in_slice(at, placed.len() as int),
    ensures
        replays_sent(s.1, placed.push(x), at),
{
    lemma_sent_kept(s, placed, at);
    reveal(replays_sent);
    reveal(in_slice);
    let p2 = placed.push(x);
    assert forall|n: int, i: int|
        #![trigger at[n], p2[i]]
        0 <= n < at.len() && at[n].lo <= i < at[n].hi && i < p2.len() implies {
        &&& p2[i] == p2[at[n].lo as int]
        &&& owner_in(s.1, p2[i].0) && p2[i].1 < log_of(s.1, p2[i].0).len() && log_of(
            s.1,
            p2[i].0,
        )[p2[i].1 as int] is Replay
    } by {
        assert(i != placed.len());
        assert(p2[i] == placed[i] && p2[at[n].lo as int] == placed[at[n].lo as int]);
    }
}

// Controls: what the statement refuses.
/// **A slice sent launch by launch**: two of its events are at two places, whatever the entries
/// are.
proof fn control_slice_in_two_entries<B: Backend>(
    s: Sides<B>,
    placed: Seq<(LogOwner, nat)>,
    at: Seq<RunAt>,
    n: int,
    i: int,
)
    requires
        0 <= n < at.len(),
        at[n].lo < i < at[n].hi && i < placed.len(),
        placed[i] != placed[at[n].lo as int],
    ensures
        !replays_sent(s, placed, at),
{
    reveal(replays_sent);
}

/// A slice of one launch that went out as a launch: its entry is no replay.
proof fn control_slice_as_a_launch<B: Backend>(
    s: Sides<B>,
    placed: Seq<(LogOwner, nat)>,
    at: Seq<RunAt>,
    n: int,
)
    requires
        0 <= n < at.len(),
        at[n].lo < at[n].hi && at[n].lo < placed.len(),
        log_of(s, placed[at[n].lo as int].0)[placed[at[n].lo as int].1 as int] is Op,
    ensures
        !replays_sent(s, placed, at),
{
    reveal(replays_sent);
    if replays_sent(s, placed, at) {
        assert(at[n].lo < at[n].hi && placed[at[n].lo as int] == placed[at[n].lo as int]);
    }
}

} // verus!

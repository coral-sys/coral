//! **The batched requests of the last step** ([`RequestSlotPages::ran_batched_requests`]). A pass
//! of a network that proposes tokens runs after a step and finds the model's rows by the counts
//! that its caller tells, request after request. So the caller's counts have to be those of the
//! step: if 3 and 1 were told as 1 and 3, the second request's proposal would be made from one of
//! the first request's rows.
#[cfg(verus_keep_ghost)]
use super::takes;
use super::{RequestSlotSteps, RequestSlotPages};
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::PassPositions;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{padded, InvocationCellUse, BatchedRequestChain};
use vstd::prelude::*;

verus! {

/// **The batched requests of the last record on the list `l` that ran steps.** A record that copies
/// runs none, and neither does a number that no step has.
#[verifier::opaque]
pub open spec fn last_run_batched_requests(l: Seq<InvocationCellUse>) -> Seq<BatchedRequestChain>
    decreases l.len(),
{
    if l.len() == 0 {
        Seq::empty()
    } else if l.last().is_copy || l.last().requests.len() == 0 {
        last_run_batched_requests(l.drop_last())
    } else {
        l.last().requests
    }
}

/// `v` says of each batched request how many steps its request had before the record, and how many
/// after it.
#[verifier::opaque]
pub open spec fn progress_known(
    v: Seq<(usize, usize)>,
    requests: Seq<BatchedRequestChain>,
) -> bool {
    v.len() == requests.len() && forall|s: int|
        0 <= s < v.len() ==> (#[trigger] v[s]).0 == requests[s].old && v[s].1
            == requests[s].chain.len()
}

/// **`asked` are the batched requests `rows`, one by one**: each begins after the request's older
/// steps and counts as many batch tokens as the record ran steps of it.
#[verifier::opaque]
pub open spec fn same_requests(
    asked: Seq<PassPositions>,
    requests: Seq<BatchedRequestChain>,
) -> bool {
    asked.len() == requests.len() && forall|s: int|
        0 <= s < asked.len() ==> (#[trigger] asked[s]).old == requests[s].old && asked[s].old
            + asked[s].count == requests[s].chain.len()
}

/// Records that copy, and numbers that no step has, do not change it.
proof fn lemma_last_ran_stays(l: Seq<InvocationCellUse>, m: Seq<InvocationCellUse>)
    requires
        l.len() <= m.len() && forall|n: int| 0 <= n < l.len() ==> #[trigger] m[n] == l[n],
        forall|n: int|
            l.len() <= n < m.len() ==> (#[trigger] m[n]).is_copy || m[n].requests.len() == 0,
    ensures
        last_run_batched_requests(m) == last_run_batched_requests(l),
    decreases m.len(),
{
    if m.len() == l.len() {
        assert(m =~= l);
    } else {
        lemma_last_ran_stays(l, m.drop_last());
        reveal_with_fuel(last_run_batched_requests, 2);
    }
}

/// For each batched request of the last invocation that ran steps: how many steps its request had
/// before the invocation, and how many after it. A verdict that takes some steps back does not
/// change these. The other proofs about the pages see this as one closed fact
/// ([`LastInvocationSteps::of`]).
pub struct LastInvocationSteps {
    requests: Vec<(usize, usize)>,
}

impl LastInvocationSteps {
    /// They are of the last record on the list `l` that ran steps.
    pub(super) closed spec fn of(self, l: Seq<InvocationCellUse>) -> bool {
        progress_known(self.requests@, last_run_batched_requests(l))
    }

    /// The first `n` of the batched requests `rows` are noted, which go on from the state `p`. If
    /// the record has none, the value is still `was`.
    #[verifier::opaque]
    pub(super) closed spec fn noted(
        self,
        was: LastInvocationSteps,
        p: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        n: int,
    ) -> bool {
        if requests.len() == 0 {
            self == was
        } else {
            self.requests@.len() == n && forall|s: int|
                0 <= s < n ==> (#[trigger] self.requests@[s]).0 == p.chain(
                    requests[s].request_slot,
                ).len() && self.requests@[s].1 == self.requests@[s].0 + requests[s].new.len()
        }
    }

    /// Before the first record there are none.
    pub(super) fn none() -> (r: LastInvocationSteps)
        ensures
            r.of(Seq::empty()),
    {
        proof {
            reveal(last_run_batched_requests);
            reveal(progress_known);
        }
        LastInvocationSteps { requests: Vec::new() }
    }

    /// A record goes out. `any`: it has a batched request.
    pub(super) fn begin(
        &mut self,
        any: bool,
        Ghost(p): Ghost<RequestSlotPages>,
        Ghost(requests): Ghost<Seq<RequestSlotSteps>>,
    )
        requires
            any == (requests.len() > 0),
        ensures
            final(self).noted(*old(self), p, requests, 0),
    {
        proof {
            reveal(LastInvocationSteps::noted);
        }
        if any {
            self.requests.clear();
        }
    }

    /// Notes its batched request `i`: the request had `before` steps, and has `behind` after the
    /// record.
    pub(super) fn note(
        &mut self,
        before: usize,
        behind: usize,
        Ghost(was): Ghost<LastInvocationSteps>,
        Ghost(p): Ghost<RequestSlotPages>,
        Ghost(requests): Ghost<Seq<RequestSlotSteps>>,
        Ghost(i): Ghost<int>,
    )
        requires
            old(self).noted(was, p, requests, i) && 0 <= i < requests.len(),
            before == p.chain(requests[i].request_slot).len() && behind == before
                + requests[i].new.len(),
        ensures
            final(self).noted(was, p, requests, i + 1),
    {
        proof {
            reveal(LastInvocationSteps::noted);
        }
        self.requests.push((before, behind));
    }

    /// Records that copy, and numbers that no step has, do not change it.
    pub(super) proof fn lemma_stays(self, l: Seq<InvocationCellUse>, m: Seq<InvocationCellUse>)
        requires
            self.of(l) && l.len() <= m.len() && forall|n: int|
                0 <= n < l.len() ==> #[trigger] m[n] == l[n],
            forall|n: int|
                l.len() <= n < m.len() ==> (#[trigger] m[n]).is_copy || m[n].requests.len() == 0,
        ensures
            self.of(m),
    {
        lemma_last_ran_stays(l, m);
    }
}

impl RequestSlotPages {
    /// **After a launch these are the launch's batched requests**, as the host noted them. A launch
    /// without a batched request leaves those of the one before.
    pub(super) proof fn lemma_requests_noted(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        record: u64,
    )
        requires
            self.right() && self.log_after_launch(now.log@, requests, record)
                && now.last_steps.noted(self.last_steps, self, requests, requests.len() as int),
            forall|s: int| 0 <= s < requests.len() ==> (#[trigger] requests[s]).request_slot >= 0,
        ensures
            now.last_steps.of(now.log@.taken),
    {
        reveal(LastInvocationSteps::noted);
        let t = takes(self.all_with_pages(requests), self.sizes@);
        let (l, m) = (self.log@.taken, now.log@.taken);
        assert(m == padded(l, record - 1, t.cells).push(t) && t.requests.len() == requests.len());
        if requests.len() == 0 {
            lemma_last_ran_stays(l, m);
        } else {
            assert(last_run_batched_requests(m) == t.requests) by {
                reveal(last_run_batched_requests);
                assert(m.last() == t);
            }
            reveal(progress_known);
            let v = now.last_steps.requests@;
            assert forall|s: int| 0 <= s < v.len() implies (#[trigger] v[s]).0 == t.requests[s].old
                && v[s].1 == t.requests[s].chain.len() by {
                assert(requests[s].request_slot >= 0);
                assert(self.all_with_pages(requests)[s] == self.with_pages_of(requests[s]));
            }
        }
    }

    /// **Whether `asked` are the batched requests of the last record that ran steps**
    /// (`last_run_batched_requests`), in their order.
    pub fn ran_batched_requests(&self, asked: &[PassPositions]) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == same_requests(asked@, last_run_batched_requests(self.log().taken)),
    {
        let ghost requests = last_run_batched_requests(self.log@.taken);
        let (n, had) = (asked.len(), &self.last_steps.requests);
        proof {
            assert(progress_known(had@, requests));
            reveal(progress_known);
            reveal(same_requests);
        }
        if n != had.len() {
            return false;
        }
        let mut s: usize = 0;
        while s < n
            invariant
                s <= n == asked@.len() == had@.len() == requests.len() && requests
                    == last_run_batched_requests(self.log().taken),
                forall|i: int|
                    0 <= i < n ==> (#[trigger] had@[i]).0 == requests[i].old && had@[i].1
                        == requests[i].chain.len(),
                forall|i: int|
                    0 <= i < s ==> (#[trigger] asked@[i]).old == requests[i].old && asked@[i].old
                        + asked@[i].count == requests[i].chain.len(),
            decreases n - s,
        {
            let (r, (old, end)) = (asked[s], had[s]);
            assert(asked@[s as int] == r && had@[s as int] == (old, end));
            if r.old as u64 != old as u64 || r.old as u64 + r.count as u64 != end as u64 {
                assert(!same_requests(asked@, requests)) by {
                    reveal(same_requests);
                }
                return false;
            }
            s += 1;
        }
        true
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{PassPositions, RequestSlotPages};
    use vstd::prelude::Ghost;

    fn passes(of: &[(u32, u32)]) -> Vec<PassPositions> {
        of.iter()
            .map(|(old, count)| PassPositions {
                old: *old,
                count: *count,
            })
            .collect()
    }

    /// **The batched requests of the last step are accepted, and no others.** 3 and 1 told as 1 and
    /// 3 are refused, though the sum is the same. So is one batched request less or more, or one
    /// that begins elsewhere. The next step's batched requests take their place.
    #[test]
    fn counts_told_of_another_request_are_not_the_steps() {
        let mut p = RequestSlotPages::new(&[8], 2, 4, None, vec![4], vec![None]);
        assert!(p.ran_batched_requests(&[]) && !p.ran_batched_requests(&passes(&[(0, 0)])));
        for q in 0..2 {
            assert!(p.try_assign_request_slot(q) && p.grow(0, q));
        }
        p.launch(
            1,
            &[(1, 3), (0, 4)],
            &[3, 1],
            &mut vec![],
            Ghost::assume_new(),
        );
        assert!(p.ran_batched_requests(&passes(&[(0, 3), (0, 1)])));
        for told in [
            &[(0, 1), (0, 3)][..],
            &[(0, 3)],
            &[(0, 3), (0, 1), (0, 0)],
            &[(1, 2), (0, 1)],
            &[(0, 3), (0, 2)],
            &[],
        ] {
            assert!(!p.ran_batched_requests(&passes(told)), "{told:?}");
        }
        p.complete_records_through(1);
        assert!(p.judge_to(1, 3) && p.judge_to(0, 1));
        // A record without a batched request does not change them.
        p.launch(2, &[], &[], &mut vec![], Ghost::assume_new());
        assert!(p.ran_batched_requests(&passes(&[(0, 3), (0, 1)])));
        p.launch(3, &[(0, 5)], &[2], &mut vec![], Ghost::assume_new());
        assert!(
            p.ran_batched_requests(&passes(&[(1, 2)]))
                && !p.ran_batched_requests(&passes(&[(0, 3), (0, 1)]))
        );
    }
}

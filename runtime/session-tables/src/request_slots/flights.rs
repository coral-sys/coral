//! **The records in flight, each with the batched requests that it runs**
//! ([`UnfinishedInvocations`]): any number of them up to a depth that verified startup sets.
//!
//! An entry names its request by the request slot that it had at the launch, and never by its
//! current batch index: the batch closes up when a request ends, so by the time the tokens are back
//! that batch index may be another request's.
//!
//! **Turns.** The records are counted here, one after another: the first that goes is turn 1. The
//! session has its own number for a record ([`UnfinishedInvocation::record`]), since what it sends
//! to change the page table is a record there too.
//!
//! **When a request slot may be given to another request.** Each request slot keeps the turn of the
//! last record that has a batched request of it. Once that record is over, no record in flight has
//! one ([`UnfinishedInvocations::is_over`]): one comparison, and nothing is counted.
use vstd::prelude::*;

verus! {

/// One batched request of a launched record, as it was at the launch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LaunchedBatchedRequest {
    /// Its request's slot.
    pub request_slot: u16,
    /// Its row of the record.
    pub batch_index: u16,
    /// Its steps before the record.
    pub old: u32,
    /// The steps that the record runs of it. At least one: a request that sits out has no entry.
    pub steps: u32,
    /// How many of these give a token, the last ones.
    pub gives: u32,
    /// Where its first token lies among the record's.
    pub out: u32,
}

/// An invocation in flight.
pub struct UnfinishedInvocation {
    /// Its number in the session.
    pub record: u64,
    /// The plan that it runs.
    pub plan: u32,
    /// Its batched requests, in the order of their batch indices.
    pub requests: Vec<LaunchedBatchedRequest>,
}

/// The batched requests give their tokens one after another, from place `out` on.
// verus-lint: allow(no-new-open-spec): one line, which the writer of the list shows
#[verifier::opaque]
pub open spec fn in_turn(requests: Seq<LaunchedBatchedRequest>, out: int) -> bool {
    forall|i: int|
        0 <= i < requests.len() ==> (#[trigger] requests[i]).out == out + outputs_of_first(
            requests,
            i,
        )
}

/// The tokens that the first `n` batched requests give.
// verus-lint: allow(no-new-open-spec): a sum over the list, which its writer unfolds row by row
pub open spec fn outputs_of_first(requests: Seq<LaunchedBatchedRequest>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        outputs_of_first(requests, n - 1) + requests[n - 1].gives
    }
}

/// No two batched requests are of one request slot, each request slot is one of `request_slots`,
/// and their batch indices rise.
// verus-lint: allow(no-new-open-spec): two lines, which the writer of the list shows
#[verifier::opaque]
pub open spec fn distinct_request_slots_in_batch_order(
    requests: Seq<LaunchedBatchedRequest>,
    request_slots: nat,
) -> bool {
    &&& forall|i: int|
        0 <= i < requests.len() ==> (#[trigger] requests[i]).request_slot < request_slots
    &&& forall|i: int, j: int|
        0 <= i < j < requests.len() ==> (#[trigger] requests[i]).request_slot != (
        #[trigger] requests[j]).request_slot && requests[i].batch_index < requests[j].batch_index
}

/// Request slot `s` has a batched request in the list.
// verus-lint: allow(no-new-open-spec): one line: whether a list names a request slot
#[verifier::opaque]
pub open spec fn has_batched_request(requests: Seq<LaunchedBatchedRequest>, s: int) -> bool {
    exists|i: int| 0 <= i < requests.len() && (#[trigger] requests[i]).request_slot == s
}

/// The first `i + 1` batched requests are of the request slots of the first `i`, and of that of
/// batched request `i`.
proof fn lemma_row_next(requests: Seq<LaunchedBatchedRequest>, i: int)
    requires
        0 <= i < requests.len(),
    ensures
        forall|x: int| #[trigger]
            has_batched_request(requests.take(i + 1), x) == (has_batched_request(
                requests.take(i),
                x,
            ) || x == requests[i].request_slot),
{
    reveal(has_batched_request);
    let (a, b) = (requests.take(i), requests.take(i + 1));
    assert(b[i] == requests[i]);
    assert forall|x: int| #[trigger]
        has_batched_request(b, x) == (has_batched_request(a, x) || x
            == requests[i].request_slot) by {
        if has_batched_request(a, x) {
            let j = choose|j: int| 0 <= j < a.len() && (#[trigger] a[j]).request_slot == x;
            assert(b[j] == a[j]);
        }
        if has_batched_request(b, x) && x != requests[i].request_slot {
            let j = choose|j: int| 0 <= j < b.len() && (#[trigger] b[j]).request_slot == x;
            assert(a[j] == b[j]);
        }
    }
}

/// **The invocations in flight**, in a ring that is allocated at verified startup and does not
/// grow.
pub struct UnfinishedInvocations {
    /// One place for each record that may be in flight. The next record is written to the place
    /// after the last one.
    ring: Vec<UnfinishedInvocation>,
    /// The place of the oldest record in flight.
    first: usize,
    /// How many records are in flight.
    len: usize,
    /// The turn of the next record.
    next: u64,
    /// For each request slot, the turn of the last record that has a batched request of it. 0: none
    /// has.
    last: Vec<u64>,
}

/// `now` is `was` with one record more, whose batched requests are `them`: it has the place after
/// the newest, and the request slots that it names have its turn.
spec fn one_more(
    was: UnfinishedInvocations,
    now: UnfinishedInvocations,
    them: Seq<LaunchedBatchedRequest>,
) -> bool {
    let at = was.place(was.len as int);
    &&& now.first == was.first && now.len == was.len + 1 && now.next == was.next + 1
    &&& now.ring@.len() == was.ring@.len() && now.last@.len() == was.last@.len()
    &&& now.ring@[at].requests@ == them
    &&& forall|p: int|
        0 <= p < was.ring@.len() && p != at ==> #[trigger] now.ring@[p] == was.ring@[p]
    &&& forall|s: int|
        0 <= s < was.last@.len() ==> #[trigger] now.last@[s] == if has_batched_request(them, s) {
            was.next
        } else {
            was.last@[s]
        }
}

impl UnfinishedInvocations {
    /// The place of the `k`-th record in flight, the oldest first.
    spec fn place(&self, k: int) -> int {
        if self.first + k < self.ring@.len() {
            self.first + k
        } else {
            self.first + k - self.ring@.len()
        }
    }

    /// How many records are in flight.
    pub closed spec fn records_in_flight(&self) -> nat {
        self.len as nat
    }

    /// How many records may be in flight.
    pub closed spec fn depth(&self) -> nat {
        self.ring@.len()
    }

    /// The `k`-th record in flight, the oldest first.
    pub closed spec fn flight(&self, k: int) -> UnfinishedInvocation {
        self.ring@[self.place(k)]
    }

    /// The turn of the next record.
    pub closed spec fn next(&self) -> u64 {
        self.next
    }

    /// How many request slots there are.
    pub closed spec fn request_slots(&self) -> nat {
        self.last@.len()
    }

    /// The turn of the last record with a batched request of request slot `s`.
    pub closed spec fn last(&self, s: int) -> u64 {
        self.last@[s]
    }

    /// The turn of the oldest record in flight; without one, that of the next record.
    // verus-lint: allow(no-new-open-spec): one difference of two numbers
    pub open spec fn oldest(&self) -> int {
        self.next() - self.records_in_flight()
    }

    /// The batched requests of a record are of different request slots, and its tokens lie in their
    /// order; and each request slot knows the last record that has a batched request of it.
    pub closed spec fn inv(&self) -> bool {
        &&& 0 < self.ring@.len() < usize::MAX / 2 && self.first < self.ring@.len() && self.len
            <= self.ring@.len()
        &&& self.len < self.next
        &&& forall|k: int| 0 <= k < self.len ==> self.flight_right(k)
        &&& forall|s: int|
            0 <= s < self.last@.len() ==> #[trigger] self.last@[s] < self.next && (self.last@[s]
                >= self.oldest() ==> has_batched_request(
                self.flight(self.last@[s] - self.oldest()).requests@,
                s,
            ))
    }

    spec fn flight_right(&self, k: int) -> bool {
        let f = self.flight(k);
        &&& distinct_request_slots_in_batch_order(f.requests@, self.last@.len()) && in_turn(
            f.requests@,
            0,
        )
        &&& forall|i: int|
            0 <= i < f.requests@.len() ==> self.oldest() + k <= self.last@[(
            #[trigger] f.requests@[i]).request_slot as int]
    }

    /// A ring for `depth` records of at most `rows` batched requests each, for `request_slots`
    /// request slots.
    pub fn new(depth: usize, rows: usize, request_slots: u16) -> (r: UnfinishedInvocations)
        requires
            0 < depth < usize::MAX / 2,
        ensures
            r.inv() && r.records_in_flight() == 0 && r.depth() == depth && r.request_slots()
                == request_slots && r.next() == 1,
            forall|s: int| 0 <= s < request_slots ==> #[trigger] r.last(s) == 0,
    {
        let mut ring: Vec<UnfinishedInvocation> = Vec::with_capacity(depth);
        while ring.len() < depth
            invariant
                ring@.len() <= depth,
            decreases depth - ring@.len(),
        {
            ring.push(
                UnfinishedInvocation { record: 0, plan: 0, requests: Vec::with_capacity(rows) },
            );
        }
        let mut last: Vec<u64> = Vec::with_capacity(request_slots as usize);
        while last.len() < request_slots as usize
            invariant
                last@.len() <= request_slots && forall|s: int|
                    0 <= s < last@.len() ==> #[trigger] last@[s] == 0,
            decreases request_slots - last@.len(),
        {
            last.push(0);
        }
        UnfinishedInvocations { ring, first: 0, len: 0, next: 1, last }
    }

    /// Whether as many records are in flight as may be, or the turns have run out.
    pub fn is_full(&self) -> (b: bool)
        ensures
            b <==> self.records_in_flight() >= self.depth() || self.next() == u64::MAX,
    {
        self.len >= self.ring.len() || self.next == u64::MAX
    }

    /// How many records are in flight.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self.records_in_flight(),
    {
        self.len
    }

    /// How many request slots there are.
    pub fn request_slot_count(&self) -> (n: usize)
        ensures
            n == self.request_slots(),
    {
        self.last.len()
    }

    /// The oldest record in flight.
    pub fn oldest_flight(&self) -> (f: &UnfinishedInvocation)
        requires
            self.inv() && self.records_in_flight() > 0,
        ensures
            *f == self.flight(0) && distinct_request_slots_in_batch_order(
                f.requests@,
                self.request_slots(),
            ) && in_turn(f.requests@, 0),
    {
        assert(self.flight_right(0));
        &self.ring[self.first]
    }

    /// **No record in flight has a batched request of request slot `s`** exactly when the last one
    /// with such a request is over.
    pub proof fn lemma_over(self, s: int)
        requires
            self.inv() && 0 <= s < self.request_slots(),
        ensures
            self.last(s) < self.oldest() <==> forall|k: int|
                0 <= k < self.records_in_flight() ==> !has_batched_request(
                    (#[trigger] self.flight(k)).requests@,
                    s,
                ),
    {
        reveal(has_batched_request);
        if self.last(s) < self.oldest() {
            assert forall|k: int| 0 <= k < self.records_in_flight() implies !has_batched_request(
                (#[trigger] self.flight(k)).requests@,
                s,
            ) by {
                assert(self.flight_right(k));
            }
        } else {
            let k = self.last@[s] - self.oldest();
            assert(has_batched_request(self.flight(k).requests@, s));
        }
    }

    /// Whether the last record that went has a batched request of request slot `s`.
    pub fn is_in_newest_record(&self, s: u16) -> (b: bool)
        requires
            self.inv() && s < self.request_slots(),
        ensures
            b <==> self.last(s as int) + 1 == self.next(),
    {
        self.last[s as usize] == self.next - 1
    }

    /// **Whether no record in flight has a batched request of request slot `s`**, so that the
    /// request slot may be given to another request.
    pub fn is_over(&self, s: u16) -> (b: bool)
        requires
            self.inv() && s < self.request_slots(),
        ensures
            b <==> self.last(s as int) < self.oldest(),
            b <==> forall|k: int|
                0 <= k < self.records_in_flight() ==> !has_batched_request(
                    (#[trigger] self.flight(k)).requests@,
                    s as int,
                ),
    {
        let b = self.last[s as usize] < self.next - self.len as u64;
        proof {
            self.lemma_over(s as int);
        }
        b
    }

    /// The older records in flight are the same, each at its place.
    proof fn lemma_older_stay(was: Self, now: Self, them: Seq<LaunchedBatchedRequest>)
        requires
            was.inv() && was.len < was.ring@.len() && one_more(was, now, them),
        ensures
            forall|k: int| 0 <= k < was.len ==> #[trigger] now.flight(k) == was.flight(k),
            now.oldest() == was.oldest(),
    {
        assert forall|k: int| 0 <= k < was.len implies #[trigger] now.flight(k) == was.flight(
            k,
        ) by {
            assert(now.place(k) == was.place(k) && was.place(k) != was.place(was.len as int));
        }
    }

    /// What is said of each older record in flight holds on.
    proof fn lemma_older_right(was: Self, now: Self, them: Seq<LaunchedBatchedRequest>)
        requires
            was.inv() && was.len < was.ring@.len() && one_more(was, now, them),
        ensures
            forall|k: int| 0 <= k < was.len ==> now.flight_right(k),
    {
        Self::lemma_older_stay(was, now, them);
        assert forall|k: int| 0 <= k < was.len implies now.flight_right(k) by {
            assert(was.flight_right(k) && now.flight(k) == was.flight(k));
            let f = was.flight(k).requests@;
            assert forall|i: int| 0 <= i < f.len() implies was.oldest() + k <= now.last@[(
            #[trigger] f[i]).request_slot as int] by {
                reveal(distinct_request_slots_in_batch_order);
                assert(f[i].request_slot < was.last@.len());
            }
        }
    }

    /// And it holds of the newest: each request slot of it has its turn.
    proof fn lemma_newest_right(was: Self, now: Self, them: Seq<LaunchedBatchedRequest>)
        requires
            was.inv() && was.len < was.ring@.len() && one_more(was, now, them),
            distinct_request_slots_in_batch_order(them, was.last@.len()) && in_turn(them, 0),
        ensures
            now.flight_right(was.len as int),
    {
        assert(now.place(was.len as int) == was.place(was.len as int));
        assert forall|i: int| 0 <= i < them.len() implies now.last@[(
        #[trigger] them[i]).request_slot as int] == was.next by {
            reveal(distinct_request_slots_in_batch_order);
            reveal(has_batched_request);
            assert(has_batched_request(them, them[i].request_slot as int));
        }
    }

    /// Each request slot's last turn is that of a record that has it, if that one is in flight.
    proof fn lemma_last_named(was: Self, now: Self, them: Seq<LaunchedBatchedRequest>)
        requires
            was.inv() && was.len < was.ring@.len() && one_more(was, now, them),
        ensures
            forall|s: int|
                0 <= s < now.last@.len() ==> #[trigger] now.last@[s] < now.next && (now.last@[s]
                    >= now.oldest() ==> has_batched_request(
                    now.flight(now.last@[s] - now.oldest()).requests@,
                    s,
                )),
    {
        Self::lemma_older_stay(was, now, them);
        assert(now.flight(was.len as int).requests@ == them);
        assert forall|s: int| 0 <= s < now.last@.len() implies #[trigger] now.last@[s] < now.next
            && (now.last@[s] >= now.oldest() ==> has_batched_request(
            now.flight(now.last@[s] - now.oldest()).requests@,
            s,
        )) by {
            assert(was.last@[s] < was.next);
            if !has_batched_request(them, s) && was.last@[s] >= was.oldest() {
                assert(now.flight(was.last@[s] - was.oldest()) == was.flight(
                    was.last@[s] - was.oldest(),
                ));
            }
        }
    }

    /// **With one record more in flight, all that is said of the records holds.**
    proof fn lemma_went(was: Self, now: Self, them: Seq<LaunchedBatchedRequest>)
        requires
            was.inv() && was.len < was.ring@.len() && one_more(was, now, them),
            distinct_request_slots_in_batch_order(them, was.last@.len()) && in_turn(them, 0),
        ensures
            now.inv(),
            forall|k: int| 0 <= k < was.len ==> #[trigger] now.flight(k) == was.flight(k),
    {
        Self::lemma_older_stay(was, now, them);
        Self::lemma_older_right(was, now, them);
        Self::lemma_newest_right(was, now, them);
        Self::lemma_last_named(was, now, them);
        assert forall|k: int| 0 <= k < now.len implies now.flight_right(k) by {
            assert(k < was.len || k == was.len);
        }
    }

    /// **Record `record`, whose batched requests are `requests`, went.** It is the newest record in
    /// flight, at the next turn. `requests` is given back empty, with room for as many.
    pub fn push_launched_record(
        &mut self,
        record: u64,
        plan: u32,
        requests: &mut Vec<LaunchedBatchedRequest>,
    )
        requires
            old(self).inv() && old(self).records_in_flight() < old(self).depth() && old(self).next()
                < u64::MAX,
            distinct_request_slots_in_batch_order(old(requests)@, old(self).request_slots())
                && in_turn(old(requests)@, 0),
        ensures
            final(self).inv(),
            final(self).records_in_flight() == old(self).records_in_flight() + 1
                && final(self).depth() == old(self).depth() && final(self).request_slots() == old(
                self,
            ).request_slots(),
            final(self).next() == old(self).next() + 1,
            forall|k: int|
                0 <= k < old(self).records_in_flight() ==> #[trigger] final(self).flight(k) == old(
                    self,
                ).flight(k),
            ({
                let f = final(self).flight(old(self).records_in_flight() as int);
                f.record == record && f.plan == plan && f.requests@ == old(requests)@
            }),
            forall|s: int|
                0 <= s < old(self).request_slots() ==> #[trigger] final(self).last(s)
                    == if has_batched_request(old(requests)@, s) {
                    old(self).next()
                } else {
                    old(self).last(s)
                },
            final(requests)@.len() == 0,
    {
        let ghost (was, them) = (*self, requests@);
        assert forall|s: int| !#[trigger] has_batched_request(them.take(0), s) by {
            reveal(has_batched_request);
        }
        let n = requests.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n == requests@.len() && requests@ == them
                    && distinct_request_slots_in_batch_order(them, was.request_slots()),
                self.ring == was.ring && self.first == was.first && self.len == was.len && self.next
                    == was.next && self.last@.len() == was.last@.len(),
                forall|s: int|
                    0 <= s < was.last@.len() ==> #[trigger] self.last@[s] == if has_batched_request(
                        them.take(i as int),
                        s,
                    ) {
                        was.next
                    } else {
                        was.last@[s]
                    },
            decreases n - i,
        {
            assert(them[i as int].request_slot < was.request_slots()) by {
                reveal(distinct_request_slots_in_batch_order);
            }
            let s = requests[i].request_slot as usize;
            self.last[s] = self.next;
            proof {
                lemma_row_next(them, i as int);
            }
            i += 1;
        }
        assert(them.take(n as int) =~= them);
        let room = self.ring.len() - self.first;
        let at = if self.len < room {
            self.first + self.len
        } else {
            self.len - room
        };
        let mut spare = UnfinishedInvocation { record, plan, requests: Vec::new() };
        core::mem::swap(&mut spare.requests, requests);
        core::mem::swap(&mut self.ring[at], &mut spare);
        spare.requests.clear();
        core::mem::swap(&mut spare.requests, requests);
        self.len += 1;
        self.next += 1;
        proof {
            assert(at == was.place(was.len as int) && self.place(was.len as int) == at);
            assert(self.ring@[at as int].requests@ == them);
            Self::lemma_went(was, *self, them);
        }
    }

    /// **Takes the oldest record out of flight**: it is over.
    pub fn over(&mut self)
        requires
            old(self).inv() && old(self).records_in_flight() > 0,
        ensures
            final(self).inv(),
            final(self).records_in_flight() == old(self).records_in_flight() - 1
                && final(self).depth() == old(self).depth() && final(self).request_slots() == old(
                self,
            ).request_slots(),
            final(self).next() == old(self).next(),
            forall|k: int|
                0 <= k < final(self).records_in_flight() ==> #[trigger] final(self).flight(k)
                    == old(self).flight(k + 1),
            forall|s: int|
                0 <= s < old(self).request_slots() ==> #[trigger] final(self).last(s) == old(
                    self,
                ).last(s),
    {
        let ghost was = *self;
        self.first = if self.first + 1 < self.ring.len() {
            self.first + 1
        } else {
            0
        };
        self.len -= 1;
        proof {
            assert forall|k: int| 0 <= k < self.records_in_flight() implies #[trigger] self.flight(
                k,
            ) == was.flight(k + 1) && self.flight_right(k) by {
                assert(was.flight_right(k + 1));
                assert(self.place(k) == was.place(k + 1));
            }
            assert forall|s: int| 0 <= s < self.last@.len() implies #[trigger] self.last@[s]
                < self.next && (self.last@[s] >= self.oldest() ==> has_batched_request(
                self.flight(self.last@[s] - self.oldest()).requests@,
                s,
            )) by {
                assert(was.last@[s] < was.next);
            }
        }
    }
}

} // verus!
#[cfg(test)]
#[path = "flights_tests.rs"]
mod tests;

//! **The memory that a runtime holds, and whether a range lies in it** ([`LiveSet`]).
//!
//! A runtime tells of each allocation when it is made ([`LiveSet::hold`]) and before it goes
//! ([`LiveSet::release`]), by its device address and by what it is ([`LiveKind`]). A caller that
//! names memory by a raw address asks [`LiveSet::covers`], and says whether it means host memory.
//! The answer is yes for a range inside one allocation, or inside chunks of one reservation that
//! stand side by side: a page may lie across the border of two. `lemma_every_byte_is_live` says
//! what a yes is worth.
use vstd::prelude::*;

verus! {

/// What a live range is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LiveKind {
    /// A device buffer.
    Buffer,
    /// A mapped host allocation, by its device address.
    Host,
    /// A chunk of device memory that is mapped in the reservation beginning at `reservation`.
    Chunk {
        /// The reservation's first address.
        reservation: u64,
    },
}

/// One live range: the bytes from `start` to before `end`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LiveSpan {
    /// The first byte's address.
    pub start: u64,
    /// The address behind the last byte.
    pub end: u64,
    /// What it is.
    pub kind: LiveKind,
}

/// Every range has a byte, and they stand in the order of their first bytes.
spec fn in_order(spans: Seq<LiveSpan>) -> bool {
    &&& forall|i: int| 0 <= i < spans.len() ==> (#[trigger] spans[i]).start < spans[i].end
    &&& forall|i: int, j: int|
        0 <= i < j < spans.len() ==> (#[trigger] spans[i]).start < (#[trigger] spans[j]).start
}

/// Everything from range `i`'s first byte to before `to` is in range `i`, or, where that is a
/// chunk, in it and the chunks of its reservation that stand behind it with no byte between.
// verus-lint: allow(no-new-open-spec): what a yes of LiveSet::covers says
pub open spec fn reaches(spans: Seq<LiveSpan>, i: int, to: int) -> bool
    decreases spans.len() - i,
{
    &&& 0 <= i < spans.len()
    &&& to <= spans[i].end || {
        &&& spans[i].kind is Chunk && i + 1 < spans.len()
        &&& spans[i + 1].start == spans[i].end && spans[i + 1].kind == spans[i].kind
        &&& reaches(spans, i + 1, to)
    }
}

/// **The `n` bytes at `at` lie in memory of the kind asked for** (host memory, or a device's),
/// beginning in range `i`: the last one that begins at `at` or before.
// verus-lint: allow(no-new-open-spec): what a yes of LiveSet::covers says
pub open spec fn lies_in(spans: Seq<LiveSpan>, i: int, host: bool, at: int, n: int) -> bool {
    &&& 0 <= i < spans.len() && spans[i].start <= at
    &&& i + 1 < spans.len() ==> at < spans[i + 1].start
    &&& (spans[i].kind is Host) == host && reaches(spans, i, at + n)
}

/// `now` is `was` without the range that began at `start`, and with `new` if there is one.
// verus-lint: allow(no-new-open-spec): what LiveSet::hold and LiveSet::release leave, range by range
#[verifier::opaque]
pub open spec fn changed_at(
    was: Seq<LiveSpan>,
    now: Seq<LiveSpan>,
    start: u64,
    new: Option<LiveSpan>,
) -> bool {
    forall|x: LiveSpan| #[trigger]
        now.contains(x) <==> new == Some(x) || was.contains(x) && x.start != start
}

/// **What a yes is worth: every byte of the range is in a live range of the kind asked for.**
pub proof fn lemma_every_byte_is_live(
    spans: Seq<LiveSpan>,
    i: int,
    host: bool,
    at: int,
    n: int,
    byte: int,
)
    requires
        lies_in(spans, i, host, at, n),
        at <= byte < at + n,
    ensures
        exists|j: int|
            0 <= j < spans.len() && (#[trigger] spans[j]).start <= byte < spans[j].end && (
            spans[j].kind is Host) == host,
{
    lemma_reached(spans, i, at + n, byte);
}

/// A byte of what range `i` [`reaches`] is in a range of its kind.
proof fn lemma_reached(spans: Seq<LiveSpan>, i: int, to: int, byte: int)
    requires
        reaches(spans, i, to),
        spans[i].start <= byte < to,
    ensures
        exists|j: int|
            0 <= j < spans.len() && (#[trigger] spans[j]).start <= byte < spans[j].end
                && spans[j].kind == spans[i].kind,
    decreases spans.len() - i,
{
    if byte >= spans[i].end {
        lemma_reached(spans, i + 1, to, byte);
    }
}

/// A range is put in at place `k`, where none begins at its own first byte.
proof fn lemma_put_in(was: Seq<LiveSpan>, k: int, new: LiveSpan)
    requires
        in_order(was) && new.start < new.end && 0 <= k <= was.len(),
        forall|i: int| 0 <= i < k ==> (#[trigger] was[i]).start < new.start,
        forall|i: int| k <= i < was.len() ==> (#[trigger] was[i]).start > new.start,
    ensures
        in_order(was.insert(k, new)),
        changed_at(was, was.insert(k, new), new.start, Some(new)),
{
    reveal(changed_at);
    let now = was.insert(k, new);
    assert(forall|i: int| 0 <= i < k ==> #[trigger] now[i] == was[i]);
    assert(now[k] == new);
    assert(forall|i: int| k < i < now.len() ==> #[trigger] now[i] == was[i - 1]);
    assert forall|x: LiveSpan| #[trigger] now.contains(x) implies Some(new) == Some(x)
        || was.contains(x) && x.start != new.start by {
        let i = choose|i: int| 0 <= i < now.len() && now[i] == x;
        if i < k {
            assert(was[i] == x);
        } else if i > k {
            assert(was[i - 1] == x);
        }
    }
    assert forall|x: LiveSpan| was.contains(x) implies #[trigger] now.contains(x) by {
        let i = choose|i: int| 0 <= i < was.len() && was[i] == x;
        if i < k {
            assert(now[i] == x);
        } else {
            assert(now[i + 1] == x);
        }
    }
}

/// The first `k` ranges begin at `start` or before and the others behind it, the last of the first
/// not at `start`: then none begins there, and taking that one away changes nothing.
proof fn lemma_none_begins(spans: Seq<LiveSpan>, k: int, start: u64)
    requires
        in_order(spans) && 0 <= k <= spans.len(),
        forall|i: int| k <= i < spans.len() ==> (#[trigger] spans[i]).start > start,
        k > 0 ==> spans[k - 1].start < start,
    ensures
        changed_at(spans, spans, start, None),
        forall|x: LiveSpan| #[trigger] spans.contains(x) ==> x.start != start,
{
    reveal(changed_at);
    assert forall|x: LiveSpan| #[trigger] spans.contains(x) implies x.start != start by {
        let i = choose|i: int| 0 <= i < spans.len() && spans[i] == x;
        if i < k - 1 {
            assert(spans[i].start < spans[k - 1].start);
        }
    }
}

/// The range at place `k` is taken out.
proof fn lemma_taken_out(was: Seq<LiveSpan>, k: int)
    requires
        in_order(was) && 0 <= k < was.len(),
    ensures
        in_order(was.remove(k)),
        changed_at(was, was.remove(k), was[k].start, None),
{
    reveal(changed_at);
    let now = was.remove(k);
    assert(forall|i: int| 0 <= i < k ==> #[trigger] now[i] == was[i]);
    assert(forall|i: int| k <= i < now.len() ==> #[trigger] now[i] == was[i + 1]);
    assert forall|x: LiveSpan| #[trigger] now.contains(x) implies was.contains(x) && x.start
        != was[k].start by {
        let i = choose|i: int| 0 <= i < now.len() && now[i] == x;
        if i < k {
            assert(was[i] == x);
        } else {
            assert(was[i + 1] == x);
        }
    }
    assert forall|x: LiveSpan|
        was.contains(x) && x.start != was[k].start implies #[trigger] now.contains(x) by {
        let i = choose|i: int| 0 <= i < was.len() && was[i] == x;
        if i < k {
            assert(now[i] == x);
        } else {
            assert(now[i - 1] == x);
        }
    }
}

/// In order, range `i` begins at `i` or later.
proof fn lemma_begins_late(spans: Seq<LiveSpan>, i: int)
    requires
        in_order(spans) && 0 <= i < spans.len(),
    ensures
        i <= spans[i].start,
    decreases i,
{
    if i > 0 {
        lemma_begins_late(spans, i - 1);
        assert(spans[i - 1].start < spans[i].start);
    }
}

/// Ranges in order, cut in two: those before the cut in `low`, those behind it in `high`, the last
/// one first. A change moves the cut to its place, so changes near each other are cheap whichever
/// way their addresses run.
struct Spans {
    low: Vec<LiveSpan>,
    high: Vec<LiveSpan>,
}

impl Spans {
    /// All of them.
    spec fn view(&self) -> Seq<LiveSpan> {
        self.low@ + Seq::new(self.high@.len(), |i: int| self.high@[self.high@.len() - 1 - i])
    }

    /// None.
    fn none() -> (r: Spans)
        ensures
            r.view() == Seq::<LiveSpan>::empty(),
    {
        let r = Spans { low: Vec::new(), high: Vec::new() };
        proof {
            assert(r.view() =~= Seq::<LiveSpan>::empty());
        }
        r
    }

    /// How many.
    fn len(&self) -> (n: u64)
        requires
            in_order(self.view()),
        ensures
            n == self.view().len(),
    {
        proof {
            let last = self.view().len() - 1;
            if last >= 0 {
                lemma_begins_late(self.view(), last);
                assert(self.view()[last].start < self.view()[last].end);
            }
        }
        self.low.len() as u64 + self.high.len() as u64
    }

    /// Range `i`.
    #[allow(clippy::cast_possible_truncation, reason = "Verus proves that both places are below a Vec's length, so they fit")]
    fn at(&self, i: u64) -> (x: LiveSpan)
        requires
            i < self.view().len(),
        ensures
            x == self.view()[i as int],
    {
        let low = self.low.len() as u64;
        if i < low {
            self.low[i as usize]
        } else {
            self.high[self.high.len() - 1 - (i - low) as usize]
        }
    }

    /// Moves the cut behind the first `k`.
    fn cut_at(&mut self, k: u64)
        requires
            k <= old(self).view().len(),
        ensures
            final(self).view() == old(self).view() && final(self).low@.len() == k,
    {
        while self.low.len() as u64 > k
            invariant
                self.view() == old(self).view(),
            decreases self.low@.len(),
        {
            let ghost was = self.view();
            if let Some(x) = self.low.pop() {
                self.high.push(x);
            }
            proof {
                assert(self.view() =~= was);
            }
        }
        while (self.low.len() as u64) < k
            invariant
                self.view() == old(self).view() && k <= self.view().len() && self.low@.len() <= k,
            decreases k - self.low@.len(),
        {
            let ghost was = self.view();
            if let Some(x) = self.high.pop() {
                self.low.push(x);
            }
            proof {
                assert(self.view() =~= was);
            }
        }
    }

    /// Puts `x` in at place `k`.
    fn insert(&mut self, k: u64, x: LiveSpan)
        requires
            k <= old(self).view().len(),
        ensures
            final(self).view() == old(self).view().insert(k as int, x),
    {
        self.cut_at(k);
        self.low.push(x);
        proof {
            assert(self.view() =~= old(self).view().insert(k as int, x));
        }
    }

    /// Takes out the last one before place `k`.
    fn take_before(&mut self, k: u64)
        requires
            0 < k <= old(self).view().len(),
        ensures
            final(self).view() == old(self).view().remove(k - 1),
    {
        self.cut_at(k);
        self.low.pop();
        proof {
            assert(self.view() =~= old(self).view().remove(k - 1));
        }
    }
}

/// **The live allocations of one runtime**, in the order of their addresses. That two of them never
/// share a byte is the vendor's to give: nothing here asks it.
pub struct LiveSet {
    spans: Spans,
}

impl LiveSet {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        in_order(self.spans.view())
    }

    /// The live ranges, in the order of their addresses.
    pub closed spec fn view(&self) -> Seq<LiveSpan> {
        self.spans.view()
    }

    /// No memory yet.
    #[allow(clippy::new_without_default, reason = "a type with an invariant has no Default: lint rule capability-hygiene")]
    pub fn new() -> (r: LiveSet)
        ensures
            r.view() == Seq::<LiveSpan>::empty(),
    {
        LiveSet { spans: Spans::none() }
    }

    /// How many ranges begin at `at` or before.
    fn begun(&self, at: u64) -> (k: u64)
        ensures
            in_order(self.view()) && k <= self.view().len(),
            forall|i: int| 0 <= i < k ==> (#[trigger] self.view()[i]).start <= at,
            forall|i: int| k <= i < self.view().len() ==> (#[trigger] self.view()[i]).start > at,
    {
        proof {
            use_type_invariant(self);
        }
        let (mut lo, mut hi) = (0u64, self.spans.len());
        while lo < hi
            invariant
                in_order(self.view()) && lo <= hi <= self.view().len(),
                forall|i: int| 0 <= i < lo ==> (#[trigger] self.view()[i]).start <= at,
                forall|i: int|
                    hi <= i < self.view().len() ==> (#[trigger] self.view()[i]).start > at,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            if self.spans.at(mid).start <= at {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// **Records the allocation of `len` bytes at `start`**, in the place of one that began there.
    /// Nothing is recorded for no bytes, or for a range that passes the top of the address space,
    /// which no call can then name.
    pub fn hold(&mut self, start: u64, len: u64, kind: LiveKind)
        ensures
            if len > 0 && start + len <= u64::MAX {
                changed_at(
                    old(self).view(),
                    final(self).view(),
                    start,
                    Some(LiveSpan { start, end: (start + len) as u64, kind }),
                )
            } else {
                final(self).view() == old(self).view()
            },
    {
        if len == 0 || len > u64::MAX - start {
            return;
        }
        let new = LiveSpan { start, end: start + len, kind };
        self.release(start);
        let k = self.begun(start);
        let mut spans = Spans::none();
        proof {
            reveal(changed_at);
            let was = self.view();
            assert forall|i: int| 0 <= i < k implies (#[trigger] was[i]).start < start by {
                assert(was.contains(was[i]));
            }
            lemma_put_in(was, k as int, new);
        }
        core::mem::swap(&mut self.spans, &mut spans);
        spans.insert(k, new);
        core::mem::swap(&mut self.spans, &mut spans);
    }

    /// **Forgets the allocation that begins at `start`**, and says whether there was one. No other
    /// changes.
    pub fn release(&mut self, start: u64) -> (r: bool)
        ensures
            changed_at(old(self).view(), final(self).view(), start, None),
            r == (exists|x: LiveSpan| #[trigger] old(self).view().contains(x) && x.start == start),
            !r ==> final(self).view() == old(self).view(),
    {
        let k = self.begun(start);
        if k == 0 || self.spans.at(k - 1).start != start {
            proof {
                lemma_none_begins(self.view(), k as int, start);
            }
            return false;
        }
        let mut spans = Spans::none();
        proof {
            assert(self.view().contains(self.view()[k - 1]));
            lemma_taken_out(self.view(), k - 1);
        }
        core::mem::swap(&mut self.spans, &mut spans);
        spans.take_before(k);
        core::mem::swap(&mut self.spans, &mut spans);
        true
    }

    /// **Whether the `n` bytes at `at` lie in live memory of the kind asked for** (`lies_in`): host
    /// memory (`host`) or a device's. If so, whether they lie in mapped chunks.
    pub fn covers(&self, host: bool, at: u64, n: u64) -> (r: Option<bool>)
        ensures
            r is Some <==> at + n <= u64::MAX && exists|i: int|
                lies_in(self.view(), i, host, at as int, n as int),
            r matches Some(chunk) ==> forall|i: int| #[trigger]
                lies_in(self.view(), i, host, at as int, n as int) ==> chunk == (
                self.view()[i].kind is Chunk),
    {
        if n > u64::MAX - at {
            return None;
        }
        let to = at + n;
        let k = self.begun(at);
        if k == 0 {
            return None;
        }
        let first = k - 1;
        let ghost all = self.view();
        proof {
            assert forall|i: int| #[trigger] lies_in(all, i, host, at as int, n as int) implies i
                == first by {
                if i < first {
                    assert(all[i + 1].start <= at);
                }
            }
        }
        let (is_host, chunk) = match self.spans.at(first).kind {
            LiveKind::Buffer => (false, false),
            LiveKind::Host => (true, false),
            LiveKind::Chunk { .. } => (false, true),
        };
        if is_host != host {
            return None;
        }
        let count = self.spans.len();
        let mut i = first;
        while chunk && self.spans.at(i).end < to
            invariant
                all == self.view() && in_order(all) && first <= i < count && count == all.len(),
                to == at + n && lies_in(all, first as int, host, at as int, n as int) == reaches(
                    all,
                    first as int,
                    to as int,
                ),
                forall|j: int| #[trigger] lies_in(all, j, host, at as int, n as int) ==> j == first,
                chunk == (all[i as int].kind is Chunk) && all[i as int].kind
                    == all[first as int].kind,
                reaches(all, first as int, to as int) == reaches(all, i as int, to as int),
            decreases all.len() - i,
        {
            if i + 1 >= count || self.spans.at(i + 1).start != self.spans.at(i).end || !same_kind(
                self.spans.at(i + 1).kind,
                self.spans.at(i).kind,
            ) {
                return None;
            }
            i += 1;
        }
        if to <= self.spans.at(i).end {
            proof {
                assert(lies_in(all, first as int, host, at as int, n as int));
            }
            Some(chunk)
        } else {
            None
        }
    }

    /// **Where the one range around byte `at` ends**, for memory of the kind asked for that is no
    /// mapped chunk. `None`: there is no such range.
    pub fn end_around(&self, host: bool, at: u64) -> (r: Option<u64>)
        ensures
            r matches Some(end) ==> at < end && exists|i: int|
                0 <= i < self.view().len() && (#[trigger] self.view()[i]).start <= at
                    && self.view()[i].end == end && !(self.view()[i].kind is Chunk) && (
                self.view()[i].kind is Host) == host,
    {
        let k = self.begun(at);
        if k == 0 {
            return None;
        }
        let x = self.spans.at(k - 1);
        let fits = match x.kind {
            LiveKind::Buffer => !host,
            LiveKind::Host => host,
            LiveKind::Chunk { .. } => false,
        };
        if fits && at < x.end {
            proof {
                assert(self.view()[k - 1] == x);
            }
            Some(x.end)
        } else {
            None
        }
    }
}

/// Whether both are the same kind, chunks of the same reservation.
fn same_kind(a: LiveKind, b: LiveKind) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (LiveKind::Buffer, LiveKind::Buffer) | (LiveKind::Host, LiveKind::Host) => true,
        (LiveKind::Chunk { reservation: a }, LiveKind::Chunk { reservation: b }) => a == b,
        (LiveKind::Buffer, LiveKind::Host | LiveKind::Chunk { .. })
        | (LiveKind::Host, LiveKind::Buffer | LiveKind::Chunk { .. })
        | (LiveKind::Chunk { .. }, LiveKind::Buffer | LiveKind::Host) => false,
    }
}

} // verus!

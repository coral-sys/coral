//! **A record's work list** ([`WorkList`]): one entry for each event of its plan, of which the
//! compiled code holds only those that no captured graph replays.
//!
//! The runner sends a slice of the list as one replay and reads none of its entries, so they are
//! not made. The whole list, `view`, is a ghost value; every statement about a record is about it.
//! `holds_unsliced_events` says that the entries held and the slices are the whole list: each event
//! is in exactly one of the two.
//!
//! The runner walks both in order. `at_place` is where it stands: the next event, the next slice
//! and the next entry held.
use super::runs_at::RunAt;
use super::EventWork;
use vstd::prelude::*;

verus! {

/// A record's work list. `view` is the whole list, one entry an event, and is ghost.
pub struct WorkList<'a> {
    /// How many events the whole list has.
    len: usize,
    /// The entries of the events in no slice, in order, each with its index in the whole list.
    own: Vec<(usize, EventWork<'a>)>,
    /// The whole list.
    all: Ghost<Seq<EventWork<'a>>>,
}

impl<'a> View for WorkList<'a> {
    type V = Seq<EventWork<'a>>;

    closed spec fn view(&self) -> Seq<EventWork<'a>> {
        self.all@
    }
}

/// Event `i` lies in one of the slices `at`.
#[verifier::opaque]
pub open spec fn in_slice(at: Seq<RunAt>, i: int) -> bool {
    exists|n: int| 0 <= n < at.len() && (#[trigger] at[n]).lo <= i < at[n].hi
}

/// **`w` holds the entry of every event outside the slices `at`**, once and in order, and of no
/// other. The slices are in order and hold only launches.
#[verifier::opaque]
pub open spec fn holds_unsliced_events(w: WorkList, at: Seq<RunAt>) -> bool {
    let all = w@;
    let own = w.spec_unsliced_entries();
    &&& w.spec_stored_len() == all.len()
    &&& forall|n: int| 0 <= n < at.len() ==> (#[trigger] at[n]).lo < at[n].hi <= all.len()
    &&& forall|n: int| 0 <= n && n + 1 < at.len() ==> (#[trigger] at[n]).hi <= at[n + 1].lo
    &&& forall|i: int| 0 <= i < all.len() && in_slice(at, i) ==> (#[trigger] all[i]).work is Launch
    &&& forall|a: int, b: int|
        0 <= a < b < own.len() ==> (#[trigger] own[a]).0 < (#[trigger] own[b]).0
    &&& forall|j: int|
        0 <= j < own.len() ==> (#[trigger] own[j]).0 < all.len() && own[j].1 == all[own[j].0 as int]
            && !in_slice(at, own[j].0 as int)
    &&& forall|i: int|
        0 <= i < all.len() && !in_slice(at, i) ==> exists|j: int|
            0 <= j < own.len() && (#[trigger] own[j]).0 == i
}

/// **Where a walk over the list stands** before event `p.0`: slice `p.1` and entry `p.2` are the
/// first that do not lie before it.
#[verifier::opaque]
pub open spec fn at_place(w: WorkList, at: Seq<RunAt>, p: (int, int, int)) -> bool {
    let own = w.spec_unsliced_entries();
    &&& 0 <= p.0 <= w@.len() && 0 <= p.1 <= at.len() && 0 <= p.2 <= own.len()
    &&& forall|n: int| 0 <= n < p.1 ==> (#[trigger] at[n]).hi <= p.0
    &&& forall|n: int| p.1 <= n < at.len() ==> p.0 <= (#[trigger] at[n]).lo
    &&& forall|j: int| 0 <= j < p.2 ==> (#[trigger] own[j]).0 < p.0
    &&& forall|j: int| p.2 <= j < own.len() ==> p.0 <= (#[trigger] own[j]).0
}

impl<'a> WorkList<'a> {
    /// The entries held, each with its index in the whole list.
    pub closed spec fn spec_unsliced_entries(&self) -> Seq<(usize, EventWork<'a>)> {
        self.own@
    }

    /// The length that the compiled code knows.
    pub closed spec fn spec_stored_len(&self) -> usize {
        self.len
    }

    /// A list of no event, with room for `room` entries.
    pub fn new(room: usize) -> (r: Self)
        ensures
            r@.len() == 0,
            holds_unsliced_events(r, Seq::empty()),
    {
        let r = WorkList { len: 0, own: Vec::with_capacity(room), all: Ghost(Seq::empty()) };
        proof {
            reveal(holds_unsliced_events);
        }
        r
    }

    /// The next event is one that runs by itself, and `w` is its entry.
    pub fn push(&mut self, w: EventWork<'a>, at: Ghost<Seq<RunAt>>)
        requires
            holds_unsliced_events(*old(self), at@),
            old(self)@.len() < usize::MAX,
        ensures
            final(self)@ == old(self)@.push(w),
            holds_unsliced_events(*final(self), at@),
    {
        let ghost was = *self;
        proof {
            lemma_rest_len(was, at@);
        }
        self.own.push((self.len, w));
        self.len += 1;
        self.all = Ghost(self.all@.push(w));
        proof {
            lemma_pushed(was, *self, w, at@);
        }
    }

    /// The next events are those of slice `a`, which one graph replays. `ws` are their entries.
    pub fn skip(&mut self, a: &RunAt, ws: Ghost<Seq<EventWork<'a>>>, at: Ghost<Seq<RunAt>>)
        requires
            holds_unsliced_events(*old(self), at@),
            a.lo == old(self)@.len() && a.lo < a.hi && ws@.len() == a.hi - a.lo,
            forall|i: int| 0 <= i < ws@.len() ==> (#[trigger] ws@[i]).work is Launch,
        ensures
            final(self)@ == old(self)@ + ws@,
            holds_unsliced_events(*final(self), at@.push(*a)),
    {
        let ghost was = *self;
        self.len = a.hi;
        self.all = Ghost(self.all@ + ws@);
        proof {
            lemma_left_out(was, *self, *a, ws@, at@);
        }
    }

    /// How many events the list has.
    pub fn len(&self) -> (n: usize)
        ensures
            n == self.spec_stored_len(),
    {
        self.len
    }

    /// Whether it has none.
    pub fn is_empty(&self) -> (r: bool)
        ensures
            r == (self.spec_stored_len() == 0),
    {
        self.len == 0
    }

    /// The entries held, in order, each with its index in the whole list.
    pub fn own(&self) -> (r: &[(usize, EventWork<'a>)])
        ensures
            r@ == self.spec_unsliced_entries(),
    {
        self.own.as_slice()
    }
}

// ---------------------------------------------------------------- One step of making it
/// What `push` leaves: `now` is `was` with the next event's entry `w`.
proof fn lemma_pushed<'a>(was: WorkList<'a>, now: WorkList<'a>, w: EventWork<'a>, at: Seq<RunAt>)
    requires
        holds_unsliced_events(was, at),
        now.len == was.len + 1 && now.own@ == was.own@.push((was.len, w)) && now.all@
            == was.all@.push(w),
    ensures
        now@ == was@.push(w),
        holds_unsliced_events(now, at),
{
    reveal(holds_unsliced_events);
    let own = now.spec_unsliced_entries();
    let old_own = was.spec_unsliced_entries();
    let n = was@.len() as int;
    assert(!in_slice(at, n)) by {
        reveal(in_slice);
    }
    assert forall|i: int| 0 <= i < now@.len() && in_slice(at, i) implies (
    #[trigger] now@[i]).work is Launch by {
        assert(i < n && was@[i].work is Launch);
    }
    assert forall|j: int| 0 <= j < own.len() implies (#[trigger] own[j]).0 < now@.len() && own[j].1
        == now@[own[j].0 as int] && !in_slice(at, own[j].0 as int) by {
        if j < old_own.len() {
            assert(own[j] == old_own[j]);
        }
    }
    assert forall|a: int, b: int| 0 <= a < b < own.len() implies (#[trigger] own[a]).0 < (
    #[trigger] own[b]).0 by {
        assert(own[a] == old_own[a]);
        if b < old_own.len() {
            assert(own[b] == old_own[b]);
        }
    }
    assert forall|i: int| 0 <= i < now@.len() && !in_slice(at, i) implies exists|j: int|
        0 <= j < own.len() && (#[trigger] own[j]).0 == i by {
        if i == n {
            assert(own[old_own.len() as int].0 == i);
        } else {
            let j = choose|j: int| 0 <= j < old_own.len() && (#[trigger] old_own[j]).0 == i;
            assert(own[j].0 == i);
        }
    }
}

/// An event lies in one of the slices with `a` after them when it lies in one of them or in `a`.
proof fn lemma_one_slice_more(at: Seq<RunAt>, a: RunAt, i: int)
    ensures
        in_slice(at.push(a), i) == (in_slice(at, i) || a.lo <= i < a.hi),
{
    reveal(in_slice);
    let more = at.push(a);
    if in_slice(at, i) {
        let n = choose|n: int| 0 <= n < at.len() && (#[trigger] at[n]).lo <= i < at[n].hi;
        assert(more[n].lo <= i < more[n].hi);
    }
    if a.lo <= i < a.hi {
        assert(more[at.len() as int].lo <= i < more[at.len() as int].hi);
    }
    if in_slice(more, i) {
        let n = choose|n: int| 0 <= n < more.len() && (#[trigger] more[n]).lo <= i < more[n].hi;
        if n < at.len() {
            assert(at[n].lo <= i < at[n].hi);
        }
    }
}

/// What `skip` leaves: `now` is `was` with the events `ws` of slice `a`, and no entry more.
proof fn lemma_left_out<'a>(
    was: WorkList<'a>,
    now: WorkList<'a>,
    a: RunAt,
    ws: Seq<EventWork<'a>>,
    at: Seq<RunAt>,
)
    requires
        holds_unsliced_events(was, at),
        a.lo == was@.len() && a.lo < a.hi && ws.len() == a.hi - a.lo,
        forall|i: int| 0 <= i < ws.len() ==> (#[trigger] ws[i]).work is Launch,
        now.len == a.hi && now.own@ == was.own@ && now.all@ == was.all@ + ws,
    ensures
        now@ == was@ + ws,
        holds_unsliced_events(now, at.push(a)),
{
    reveal(holds_unsliced_events);
    let more = at.push(a);
    assert(forall|n: int| 0 <= n < at.len() ==> #[trigger] more[n] == at[n]);
    assert(more[at.len() as int] == a);
    assert forall|i: int| #[trigger] in_slice(more, i) == (in_slice(at, i) || a.lo <= i < a.hi) by {
        lemma_one_slice_more(at, a, i);
    }
    let own = now.spec_unsliced_entries();
    assert(own == was.spec_unsliced_entries());
    assert forall|i: int| 0 <= i < now@.len() && in_slice(more, i) implies (
    #[trigger] now@[i]).work is Launch by {
        if i < was@.len() {
            assert(now@[i] == was@[i]);
        } else {
            assert(now@[i] == ws[i - was@.len()]);
        }
    }
    assert forall|j: int| 0 <= j < own.len() implies (#[trigger] own[j]).0 < now@.len() && own[j].1
        == now@[own[j].0 as int] && !in_slice(more, own[j].0 as int) by {
        assert(own[j].0 < was@.len() && !in_slice(at, own[j].0 as int));
    }
    assert forall|i: int| 0 <= i < now@.len() && !in_slice(more, i) implies exists|j: int|
        0 <= j < own.len() && (#[trigger] own[j]).0 == i by {
        assert(i < was@.len() && !in_slice(at, i));
        assert(was@[i] == was@[i]);
    }
}

// ---------------------------------------------------------------- What a reader of the list takes
// from it
/// The compiled code's length is the whole list's.
pub proof fn lemma_rest_len(w: WorkList, at: Seq<RunAt>)
    requires
        holds_unsliced_events(w, at),
    ensures
        w.spec_stored_len() == w@.len(),
{
    reveal(holds_unsliced_events);
}

/// An entry held is its event's in the whole list, and no slice has that event.
pub proof fn lemma_rest_entry(w: WorkList, at: Seq<RunAt>, j: int)
    requires
        holds_unsliced_events(w, at),
        0 <= j < w.spec_unsliced_entries().len(),
    ensures
        w.spec_unsliced_entries()[j].0 < w@.len(),
        w.spec_unsliced_entries()[j].1 == w@[w.spec_unsliced_entries()[j].0 as int],
        !in_slice(at, w.spec_unsliced_entries()[j].0 as int),
        forall|k: int|
            0 <= k < j ==> (#[trigger] w.spec_unsliced_entries()[k]).0
                < w.spec_unsliced_entries()[j].0,
        forall|k: int|
            j < k < w.spec_unsliced_entries().len() ==> w.spec_unsliced_entries()[j].0 < (
            #[trigger] w.spec_unsliced_entries()[k]).0,
{
    reveal(holds_unsliced_events);
}

/// An event without an entry is a launch of some slice.
pub proof fn lemma_rest_slice(w: WorkList, at: Seq<RunAt>, i: int)
    requires
        holds_unsliced_events(w, at),
        0 <= i < w@.len(),
        forall|j: int|
            0 <= j < w.spec_unsliced_entries().len() ==> (#[trigger] w.spec_unsliced_entries()[j]).0
                != i,
    ensures
        in_slice(at, i),
        w@[i].work is Launch,
{
    reveal(holds_unsliced_events);
}

/// Slice `a` ends before slice `b` starts.
pub proof fn lemma_slices_order(at: Seq<RunAt>, a: int, b: int)
    requires
        forall|n: int| 0 <= n < at.len() ==> (#[trigger] at[n]).lo < at[n].hi,
        forall|n: int| 0 <= n && n + 1 < at.len() ==> (#[trigger] at[n]).hi <= at[n + 1].lo,
        0 <= a < b < at.len(),
    ensures
        at[a].hi <= at[b].lo,
    decreases b - a,
{
    if a + 1 < b {
        lemma_slices_order(at, a, b - 1);
        assert(at[b - 1].hi <= at[(b - 1) + 1].lo);
    }
}

/// The walk starts before the first event.
pub proof fn lemma_place_start(w: WorkList, at: Seq<RunAt>)
    ensures
        at_place(w, at, (0, 0, 0)),
{
    reveal(at_place);
}

/// **The next event is no slice's start: the next entry is its**, and the walk goes on after both.
pub proof fn lemma_place_entry(w: WorkList, at: Seq<RunAt>, p: (int, int, int))
    requires
        holds_unsliced_events(w, at),
        at_place(w, at, p),
        p.0 < w@.len(),
        p.1 < at.len() ==> at[p.1].lo != p.0,
    ensures
        p.2 < w.spec_unsliced_entries().len() && w.spec_unsliced_entries()[p.2].0 == p.0,
        at_place(w, at, (p.0 + 1, p.1, p.2 + 1)),
{
    reveal(holds_unsliced_events);
    reveal(at_place);
    let own = w.spec_unsliced_entries();
    assert forall|n: int| p.1 <= n < at.len() implies p.0 + 1 <= (#[trigger] at[n]).lo by {
        assert(at[p.1].lo > p.0);
        if n > p.1 {
            lemma_slices_order(at, p.1, n);
        }
    }
    assert(!in_slice(at, p.0)) by {
        reveal(in_slice);
    }
    let j = choose|j: int| 0 <= j < own.len() && (#[trigger] own[j]).0 == p.0;
    assert(own[p.2].0 >= p.0);
    assert(j == p.2);
}

/// **The next event starts slice `p.1`**: the walk goes on after the slice, and no entry is passed.
pub proof fn lemma_place_slice(w: WorkList, at: Seq<RunAt>, p: (int, int, int))
    requires
        holds_unsliced_events(w, at),
        at_place(w, at, p),
        p.1 < at.len() && at[p.1].lo == p.0,
    ensures
        at_place(w, at, (at[p.1].hi as int, p.1 + 1, p.2)),
{
    reveal(holds_unsliced_events);
    reveal(at_place);
    let (own, hi) = (w.spec_unsliced_entries(), at[p.1].hi);
    assert forall|n: int| p.1 + 1 <= n < at.len() implies hi <= (#[trigger] at[n]).lo by {
        lemma_slices_order(at, p.1, n);
    }
    assert forall|n: int| 0 <= n < p.1 + 1 implies (#[trigger] at[n]).hi <= hi by {}
    assert forall|j: int| p.2 <= j < own.len() implies hi <= (#[trigger] own[j]).0 by {
        assert(!in_slice(at, own[j].0 as int));
        reveal(in_slice);
        assert(!(at[p.1].lo <= own[j].0 < at[p.1].hi));
    }
}

// Controls: what `holds_unsliced_events` refuses.
/// A list without the entry of an event that no slice has.
proof fn lemma_entry_left_out(w: WorkList, at: Seq<RunAt>, i: int)
    requires
        0 <= i < w@.len() && !in_slice(at, i),
        forall|j: int|
            0 <= j < w.spec_unsliced_entries().len() ==> (#[trigger] w.spec_unsliced_entries()[j]).0
                != i,
    ensures
        !holds_unsliced_events(w, at),
{
    reveal(holds_unsliced_events);
}

/// A list that left out slice `n`, handed on with slices of which none has that slice's first
/// event.
proof fn lemma_slice_not_named(w: WorkList, at: Seq<RunAt>, n: int, fewer: Seq<RunAt>)
    requires
        holds_unsliced_events(w, at),
        0 <= n < at.len(),
        !in_slice(fewer, at[n].lo as int),
    ensures
        !holds_unsliced_events(w, fewer),
{
    let i = at[n].lo as int;
    assert(i < w@.len() && forall|j: int|
        0 <= j < w.spec_unsliced_entries().len() ==> (#[trigger] w.spec_unsliced_entries()[j]).0
            != i) by {
        reveal(holds_unsliced_events);
        reveal(in_slice);
        assert(at[n].lo <= i < at[n].hi);
        assert(in_slice(at, i));
    }
    lemma_entry_left_out(w, fewer, i);
}

/// A slice over an event that is no launch, such as a fill.
proof fn lemma_slice_with_a_fill(w: WorkList, at: Seq<RunAt>, i: int)
    requires
        0 <= i < w@.len() && in_slice(at, i),
        !(w@[i].work is Launch),
    ensures
        !holds_unsliced_events(w, at),
{
    reveal(holds_unsliced_events);
}

} // verus!

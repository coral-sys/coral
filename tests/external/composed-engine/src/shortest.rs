//! **Who runs next: the shortest request that waits** ([`ShortestFirst`]). A request's length is
//! the most rows that it can come to, its prompt and its answer together; of two of one length the
//! one that came first goes first.
//!
//! What is proved is each single choice. **Nothing here says that everybody gets a turn, and it is
//! not so**: a long request waits for as long as shorter ones keep coming.
use vstd::prelude::*;

verus! {

/// A request that waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waiting {
    /// Its number. The numbers rise in the order in which the session lets requests in.
    pub number: u64,
    /// The most rows that it can come to.
    pub rows: u64,
}

/// `a` goes before `b`, or they are one: it is shorter, or as long and not later.
pub open spec fn goes_before(a: Waiting, b: Waiting) -> bool {
    a.rows < b.rows || a.rows == b.rows && a.number <= b.number
}

/// `now` is `was` without its entry `i`, which is `w`.
pub open spec fn taken_out(was: Seq<Waiting>, i: int, w: Waiting, now: Seq<Waiting>) -> bool {
    0 <= i < was.len() && was[i] == w && now == was.remove(i)
}

/// [`goes_before`] as running code.
fn is_before(a: &Waiting, b: &Waiting) -> (yes: bool)
    ensures
        yes == goes_before(*a, *b),
{
    a.rows < b.rows || a.rows == b.rows && a.number <= b.number
}

/// The requests that wait, in the order in which they came.
pub struct ShortestFirst {
    line: Vec<Waiting>,
}

impl View for ShortestFirst {
    type V = Seq<Waiting>;

    closed spec fn view(&self) -> Seq<Waiting> {
        self.line@
    }
}

impl ShortestFirst {
    /// Nobody waits.
    pub fn empty() -> (s: Self)
        ensures
            s@.len() == 0,
    {
        ShortestFirst { line: Vec::new() }
    }

    /// `w` waits too.
    pub fn come(&mut self, w: Waiting)
        ensures
            final(self)@ == old(self)@.push(w),
    {
        self.line.push(w);
    }

    /// **The one that runs next**: one of those that wait, and none that waits goes before it. It
    /// waits no more, and all others still do. `None`: nobody waits.
    #[allow(clippy::let_and_return, reason = "for the proof: the answer has a name in it")]
    pub fn take_next(&mut self) -> (r: Option<Waiting>)
        ensures
            r is None <==> old(self)@.len() == 0,
            r is None ==> final(self)@ == old(self)@,
            r matches Some(w) ==> exists|i: int| #[trigger]
                taken_out(old(self)@, i, w, final(self)@),
            r matches Some(w) ==> forall|j: int|
                0 <= j < old(self)@.len() ==> goes_before(w, #[trigger] old(self)@[j]),
    {
        if self.line.is_empty() {
            return None;
        }
        let mut first: usize = 0;
        let mut i: usize = 1;
        while i < self.line.len()
            invariant
                first < i <= self.line@.len(),
                self.line@ == old(self).line@,
                forall|j: int|
                    0 <= j < i ==> goes_before(self.line@[first as int], #[trigger] self.line@[j]),
            decreases self.line@.len() - i,
        {
            if is_before(&self.line[i], &self.line[first]) {
                first = i;
            }
            i += 1;
        }
        let w = self.line.remove(first);
        assert(taken_out(old(self)@, first as int, w, self@));
        let next = Some(w);
        // The promise speaks of what the option holds, and the solver looks for the witness beside
        // that term, not beside `w`.
        assert(next->0 == w);
        assert(taken_out(old(self)@, first as int, next->0, self@));
        next
    }

    /// Request `number` waits no more: its client left. Whether it was there.
    pub fn leave(&mut self, number: u64) -> (there: bool)
        ensures
            there ==> exists|i: int, w: Waiting| #[trigger]
                taken_out(old(self)@, i, w, final(self)@) && w.number == number,
            !there ==> final(self)@ == old(self)@ && forall|j: int|
                0 <= j < old(self)@.len() ==> (#[trigger] old(self)@[j]).number != number,
    {
        let mut i: usize = 0;
        while i < self.line.len()
            invariant
                i <= self.line@.len(),
                self.line@ == old(self).line@,
                forall|j: int| 0 <= j < i ==> (#[trigger] self.line@[j]).number != number,
            decreases self.line@.len() - i,
        {
            if self.line[i].number == number {
                let w = self.line.remove(i);
                assert(taken_out(old(self)@, i as int, w, self@));
                return true;
            }
            i += 1;
        }
        false
    }
}

} // verus!

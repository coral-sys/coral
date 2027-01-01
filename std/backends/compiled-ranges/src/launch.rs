//! **The ranges of one launch, held against each other** ([`LaunchRanges`]). An array that a
//! program takes for good, and each new one that it gives, has to share no byte with any other
//! range of its launch.
//!
//! A launch has thousands of ranges, so they are not compared pair by pair. Nearly each of them
//! lies inside one piece of the map, and pieces share no byte. So a range marks its piece, and two
//! meet only where a mark is already. The few that lie in no single piece, as those that nothing
//! was laid over, are held against each other one by one, and so is one whose piece is marked: a
//! mark alone refuses nothing.
use super::answers::Owned;
use super::RangeMap;
use vstd::prelude::*;

verus! {

/// One range of a launch.
#[derive(Clone, Copy, Debug)]
pub struct LaunchRange {
    /// Its first address.
    pub at: u64,
    /// Its bytes.
    pub len: u64,
    /// Whether it must share no byte with another.
    pub alone: bool,
}

/// Two ranges share a byte.
// verus-lint: allow(no-new-open-spec): what LaunchRanges::add answers, which its caller has to see
pub open spec fn share(a: LaunchRange, b: LaunchRange) -> bool {
    a.at < b.at + b.len && b.at < a.at + a.len
}

/// Two ranges share a byte, and one of them must not.
// verus-lint: allow(no-new-open-spec): what LaunchRanges::add answers, which its caller has to see
pub open spec fn clash(a: LaunchRange, b: LaunchRange) -> bool {
    (a.alone || b.alone) && share(a, b)
}

/// Who has marked a piece.
#[derive(Clone, Copy, Debug)]
enum Mark {
    Nobody,
    /// Ranges that may share it.
    Shared,
    /// One that must be alone, at least.
    Alone,
}

/// What a range was found to be.
#[derive(Clone, Copy, Debug)]
pub struct RangeAdded {
    /// The place of one that it clashes with. Then it was not added.
    pub clash: Option<usize>,
    /// The array that all its bytes belong to, if they lie in one piece of it. `None` says nothing.
    pub of: Option<Owned>,
}

/// The ranges of one launch so far.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read by Verus only"))]
pub struct LaunchRanges<'a> {
    map: &'a RangeMap,
    /// By the pieces of the map.
    marks: Vec<Mark>,
    all: Vec<LaunchRange>,
    /// The places of those that lie in no single piece.
    loose: Vec<usize>,
    /// The piece behind the last one that a range was found in: where the next range is looked for
    /// first. Nothing rests on it.
    near: usize,
    /// The piece that each lies in.
    piece: Ghost<Seq<Option<int>>>,
}

impl<'a> LaunchRanges<'a> {
    /// The ranges, in the order in which they were added.
    pub closed spec fn view(&self) -> Seq<LaunchRange> {
        self.all@
    }

    /// The map that they are ranges of.
    pub closed spec fn map(&self) -> RangeMap {
        *self.map
    }

    /// Where range `i` lies: in a piece that has its mark, or among the loose ones.
    spec fn placed(&self, i: int) -> bool {
        let one = self.all@[i];
        match self.piece@[i] {
            Some(p) => 0 <= p < self.marks@.len() && self.map.pieces.holds(
                p,
                one.at as int,
                one.at + one.len,
            ) && !(self.marks@[p] is Nobody) && (one.alone ==> self.marks@[p] is Alone),
            None => self.loose@.contains(i as usize),
        }
    }

    /// Its own order, which every value has that [`new`](Self::new) made.
    pub closed spec fn wf(&self) -> bool {
        &&& self.map.pieces.wf()
        &&& self.marks@.len() == self.map.pieces.many()
        &&& self.piece@.len() == self.all@.len()
        &&& forall|k: int|
            0 <= k < self.loose@.len() ==> (#[trigger] self.loose@[k]) < self.all@.len()
        &&& forall|i: int|
            0 <= i < self.all@.len() ==> (#[trigger] self.all@[i]).at + self.all@[i].len <= u64::MAX
                && self.placed(i)
    }

    /// No range yet.
    pub fn new(map: &'a RangeMap) -> (r: Self)
        ensures
            r.wf() && r@ == Seq::<LaunchRange>::empty() && r.map() == *map,
    {
        proof {
            use_type_invariant(map);
        }
        let n = map.pieces.count();
        let mut marks: Vec<Mark> = Vec::with_capacity(n);
        while marks.len() < n
            invariant
                marks@.len() <= n,
            decreases n - marks@.len(),
        {
            marks.push(Mark::Nobody);
        }
        LaunchRanges {
            map,
            marks,
            all: Vec::new(),
            loose: Vec::new(),
            near: 0,
            piece: Ghost(Seq::empty()),
        }
    }

    /// The first of all ranges that `one` clashes with.
    fn clash_of_all(&self, one: LaunchRange) -> (r: Option<usize>)
        requires
            self.wf(),
            one.at + one.len <= u64::MAX,
        ensures
            r matches Some(i) ==> i < self.all@.len() && clash(self.all@[i as int], one),
            r is None ==> forall|i: int|
                0 <= i < self.all@.len() ==> !clash(#[trigger] self.all@[i], one),
    {
        let mut i: usize = 0;
        while i < self.all.len()
            invariant
                i <= self.all@.len(),
                self.wf(),
                one.at + one.len <= u64::MAX,
                forall|k: int| 0 <= k < i ==> !clash(#[trigger] self.all@[k], one),
            decreases self.all@.len() - i,
        {
            if clashes(self.all[i], one) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// The first of the loose ranges that `one` clashes with.
    fn clash_of_loose(&self, one: LaunchRange) -> (r: Option<usize>)
        requires
            self.wf(),
            one.at + one.len <= u64::MAX,
        ensures
            r matches Some(i) ==> i < self.all@.len() && clash(self.all@[i as int], one),
            r is None ==> forall|i: usize| #[trigger]
                self.loose@.contains(i) ==> !clash(self.all@[i as int], one),
    {
        let mut k: usize = 0;
        while k < self.loose.len()
            invariant
                k <= self.loose@.len(),
                self.wf(),
                one.at + one.len <= u64::MAX,
                forall|j: int|
                    0 <= j < k ==> !clash(self.all@[#[trigger] self.loose@[j] as int], one),
            decreases self.loose@.len() - k,
        {
            let i = self.loose[k];
            if clashes(self.all[i], one) {
                return Some(i);
            }
            k += 1;
        }
        None
    }

    /// The piece that has all the `len` bytes from address `at` on, and its array.
    fn found(&self, at: u64, len: u64) -> (r: (Option<usize>, Option<Owned>))
        requires
            self.wf(),
            at + len <= u64::MAX,
        ensures
            r.0 matches Some(p) ==> p < self.marks@.len() && self.map.pieces.holds(
                p as int,
                at as int,
                at + len,
            ),
            r.1 matches Some(of) ==> len > 0 && of.at <= at && at + len <= of.at + of.len && forall|
                a: int,
            |
                at <= a < at + len ==> #[trigger] self.map()@.of.contains_key(a)
                    && self.map()@.of[a] == of,
    {
        if len == 0 {
            return (None, None);
        }
        match self.map.pieces.holding(at, at + len, self.near) {
            Some((p, of)) => {
                proof {
                    assert forall|a: int|
                        at <= a < at + len implies #[trigger] self.map()@.of.contains_key(a)
                        && self.map()@.of[a] == of by {
                        assert(self.map.pieces@.contains_key(a));
                    }
                    assert(self.map()@.of.contains_key(at as int));
                    assert(self.map()@.of.contains_key(at + len - 1));
                    self.map.pieces.lemma_in(at as int);
                    self.map.pieces.lemma_in(at + len - 1);
                }
                (Some(p), Some(of))
            },
            None => (None, None),
        }
    }

    /// **Adds the `len` bytes from address `at` on.** `alone`: it must share no byte with another,
    /// before it or behind it.
    pub fn add(&mut self, at: u64, len: u64, alone: bool) -> (r: RangeAdded)
        requires
            old(self).wf(),
            at + len <= u64::MAX,
        ensures
            final(self).wf() && final(self).map() == old(self).map(),
            ({
                let (had, one) = (old(self)@, LaunchRange { at, len, alone });
                match r.clash {
                    Some(i) => final(self)@ == had && i < had.len() && clash(had[i as int], one),
                    None => final(self)@ == had.push(one) && forall|i: int|
                        0 <= i < had.len() ==> !clash(#[trigger] had[i], one),
                }
            }),
            r.of matches Some(of) ==> len > 0 && of.at <= at && at + len <= of.at + of.len
                && forall|a: int|
                at <= a < at + len ==> #[trigger] old(self).map()@.of.contains_key(a) && old(
                    self,
                ).map()@.of[a] == of,
    {
        let (lies, of) = self.found(at, len);
        if let Some(p) = lies {
            self.near = p.saturating_add(1);
        }
        let ghost map = self.map()@;
        let clash = self.put(LaunchRange { at, len, alone }, lies);
        proof {
            assert(map == old(self).map()@);
        }
        RangeAdded { clash, of }
    }

    /// Adds a range that lies in piece `lies`, or in no single one, if it clashes with none. Else
    /// it gives the place of one that it clashes with.
    fn put(&mut self, one: LaunchRange, lies: Option<usize>) -> (r: Option<usize>)
        requires
            old(self).wf(),
            one.at + one.len <= u64::MAX,
            lies matches Some(p) ==> p < old(self).marks@.len() && old(self).map.pieces.holds(
                p as int,
                one.at as int,
                one.at + one.len,
            ),
        ensures
            final(self).wf() && final(self).map() == old(self).map(),
            match r {
                Some(i) => final(self)@ == old(self)@ && i < old(self)@.len() && clash(
                    old(self)@[i as int],
                    one,
                ),
                None => final(self)@ == old(self)@.push(one) && forall|i: int|
                    0 <= i < old(self)@.len() ==> !clash(#[trigger] old(self)@[i], one),
            },
    {
        let alone = one.alone;
        let free = match lies {
            Some(p) => match self.marks[p] {
                Mark::Nobody => true,
                Mark::Shared => !alone,
                Mark::Alone => false,
            },
            None => false,
        };
        let hit = if free {
            self.clash_of_loose(one)
        } else {
            self.clash_of_all(one)
        };
        if hit.is_some() {
            return hit;
        }
        let many = self.all.len();
        let ghost had = *self;
        proof {
            assert(many == had.all@.len());
            assert forall|i: int| 0 <= i < had.all@.len() implies !clash(
                #[trigger] had.all@[i],
                one,
            ) by {
                assert(had.all@[i].at + had.all@[i].len <= u64::MAX);
                assert(had.placed(i));
                if free {
                    let p = lies->0 as int;
                    match had.piece@[i] {
                        Some(q) => {
                            if q != p {
                                had.map.pieces.lemma_apart(
                                    q,
                                    had.all@[i].at as int,
                                    had.all@[i].at + had.all@[i].len,
                                    p,
                                    one.at as int,
                                    one.at + one.len,
                                );
                            }
                        },
                        None => {
                            let k = i as usize;
                            assert(k == i && had.loose@.contains(k));
                        },
                    }
                }
            }
        }
        match lies {
            Some(p) => {
                let mark = match self.marks[p] {
                    Mark::Alone => Mark::Alone,
                    _ => if alone {
                        Mark::Alone
                    } else {
                        Mark::Shared
                    },
                };
                self.marks.set(p, mark);
                proof {
                    self.piece@ = self.piece@.push(Some(p as int));
                }
            },
            None => {
                self.loose.push(many);
                proof {
                    self.piece@ = self.piece@.push(None);
                }
            },
        }
        self.all.push(one);
        proof {
            let n = had.all@.len() as int;
            if lies is None {
                assert(self.loose@[had.loose@.len() as int] == n);
            }
            assert forall|i: int| 0 <= i <= n implies (#[trigger] self.all@[i]).at
                + self.all@[i].len <= u64::MAX && self.placed(i) by {
                if i < n {
                    assert(self.all@[i] == had.all@[i] && had.placed(i));
                    if had.piece@[i] is None {
                        if lies is None {
                            lemma_still_there(had.loose@, many, i as usize);
                        }
                    }
                }
            }
        }
        None
    }
}

/// A place that is in a list is there with one more behind it.
proof fn lemma_still_there(l: Seq<usize>, more: usize, i: usize)
    requires
        l.contains(i),
    ensures
        l.push(more).contains(i),
{
    let k = choose|k: int| 0 <= k < l.len() && l[k] == i;
    assert(l.push(more)[k] == i);
}

fn clashes(a: LaunchRange, b: LaunchRange) -> (r: bool)
    requires
        a.at + a.len <= u64::MAX,
        b.at + b.len <= u64::MAX,
    ensures
        r == clash(a, b),
{
    (a.alone || b.alone) && a.at < b.at + b.len && b.at < a.at + a.len
}

} // verus!

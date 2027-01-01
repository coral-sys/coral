//! **A list that keeps its first entries and, behind them, only those that are not its usual one**
//! (`Places`). It is read as the whole list. The derived graph's tables are such lists: a slice of
//! a weight has its place behind the number of the operator that cuts it, so between two slices lie
//! as many places as the model has operators there, and nothing stands in them.
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The entry at place `i` of a list whose first entries are `own`, where `far` names the others by
/// their places and `rest` stands at every other one.
pub closed spec fn entry_at<T>(own: Seq<T>, far: Seq<(u64, T)>, rest: T, i: int) -> T {
    if i < own.len() {
        own[i]
    } else {
        named_at(far, rest, i)
    }
}

/// The entry that `far` names at place `i`, or `rest` where it names none.
spec fn named_at<T>(far: Seq<(u64, T)>, rest: T, i: int) -> T
    decreases far.len(),
{
    if far.len() == 0 {
        rest
    } else if far.last().0 == i {
        far.last().1
    } else {
        named_at(far.drop_last(), rest, i)
    }
}

/// A list by its first entries and, behind them, those that are not `rest`.
pub struct Places<T> {
    own: Vec<T>,
    /// By place, in order; each behind `own` and before `len`.
    far: Vec<(u64, T)>,
    rest: T,
    len: u64,
}

impl<T> View for Places<T> {
    type V = Seq<T>;

    /// The whole list.
    closed spec fn view(&self) -> Seq<T> {
        Seq::new(self.len as nat, |i: int| entry_at(self.own@, self.far@, self.rest, i))
    }
}

impl<T> Places<T> {
    /// The places of `far` are in order, behind `own` and before the end.
    #[verifier::type_invariant]
    pub closed spec fn in_order(self) -> bool {
        &&& self.own@.len() <= self.len
        &&& forall|k: int|
            0 <= k < self.far@.len() ==> self.own@.len() <= (#[trigger] self.far@[k]).0 < self.len
        &&& forall|k: int, l: int|
            0 <= k < l < self.far@.len() ==> (#[trigger] self.far@[k]).0 < (
            #[trigger] self.far@[l]).0
    }

    /// What stands at a place of which nothing is kept.
    pub closed spec fn rest(self) -> T {
        self.rest
    }

    /// What is kept: a place and its entry.
    pub closed spec fn kept(self) -> Seq<(u64, T)> {
        Seq::new(
            self.own@.len() + self.far@.len(),
            |k: int|
                if k < self.own@.len() {
                    (k as u64, self.own@[k])
                } else {
                    self.far@[k - self.own@.len()]
                },
        )
    }

    /// The list `own`, all of it kept; `rest` is what may be left out behind it.
    pub fn of(own: Vec<T>, rest: T) -> (r: Places<T>)
        ensures
            r@ == own@,
            r.rest() == rest,
    {
        let len = own.len() as u64;
        let r = Places { own, far: Vec::new(), rest, len };
        assert(r@ =~= own@);
        r
    }

    /// How many places the list has.
    #[allow(clippy::len_without_is_empty, reason = "no reader asks for an empty list")]
    pub fn len(&self) -> (n: u64)
        ensures
            n == self@.len(),
    {
        self.len
    }

    /// How many of them are kept.
    pub fn kept_len(&self) -> (n: u64)
        ensures
            self.in_order(),
            n == self.kept().len(),
            n <= self@.len(),
    {
        proof {
            use_type_invariant(self);
            lemma_far_fits(self.own@.len() as int, self.far@, self.len as int);
        }
        self.own.len() as u64 + self.far.len() as u64
    }

    /// What stands at a place of which nothing is kept, for a list whose entries are copied.
    pub fn usual(&self) -> (x: T) where T: Copy
        ensures
            x == self.rest(),
    {
        self.rest
    }

    /// The same, looked at.
    pub fn usual_one(&self) -> (x: &T)
        ensures
            *x == self.rest(),
    {
        &self.rest
    }

    /// The list with one more place, which has `x`; none where a number for it does not exist.
    pub fn push(self, x: T) -> (r: Option<Places<T>>)
        ensures
            r matches Some(r) ==> r.rest() == self.rest() && r@ == self@.push(x),
    {
        proof {
            use_type_invariant(&self);
        }
        if self.len == u64::MAX {
            return None;
        }
        let ghost was = self;
        let len = self.len;
        let mut far = self.far;
        far.push((len, x));
        let r = Places { own: self.own, far, rest: self.rest, len: len + 1 };
        proof {
            assert forall|i: int| 0 <= i < len + 1 implies #[trigger] r@[i] == was@.push(x)[i] by {
                lemma_entry_pushed(was.own@, was.far@, was.rest, (len, x), i);
            }
            assert(r@ =~= was@.push(x));
        }
        Some(r)
    }

    /// The same with the usual entry: nothing is kept for it.
    pub fn skip(self) -> (r: Option<Places<T>>)
        ensures
            r matches Some(r) ==> r.rest() == self.rest() && r@ == self@.push(self.rest()),
    {
        proof {
            use_type_invariant(&self);
        }
        if self.len == u64::MAX {
            return None;
        }
        let ghost was = self;
        let r = Places { own: self.own, far: self.far, rest: self.rest, len: self.len + 1 };
        proof {
            lemma_usual_behind(was.far@, was.rest, was.len as int);
            assert(r@ =~= was@.push(was.rest));
        }
        Some(r)
    }

    /// The entry at place `i`, if the list has the place.
    pub fn get(&self, i: u64) -> (x: Option<&T>)
        ensures
            i < self@.len() ==> x == Some(&self@[i as int]),
            i >= self@.len() ==> x is None,
    {
        proof {
            use_type_invariant(self);
        }
        if i >= self.len {
            return None;
        }
        if i < self.own.len() as u64 {
            return Some(&self.own[i as usize]);
        }
        let k = self.first_from(i);
        if k < self.far.len() && self.far[k].0 == i {
            proof {
                lemma_entry_named(self.own@, self.far@, self.rest, k as int);
            }
            Some(&self.far[k].1)
        } else {
            proof {
                if self@[i as int] != self.rest {
                    let l = lemma_named_at(self.far@, self.rest, i as int);
                    assert(l >= k && self.far@[k as int].0 <= self.far@[l].0);
                }
            }
            Some(&self.rest)
        }
    }

    /// How many of the kept entries stand before place `i`.
    pub closed spec fn before(self, i: int) -> int {
        if i < self.own@.len() {
            i
        } else {
            self.own@.len() + named_before(self.far@, i)
        }
    }

    /// `before`, computed.
    pub fn rank(&self, i: u64) -> (n: u64)
        ensures
            n == self.before(i as int),
    {
        if i < self.own.len() as u64 {
            return i;
        }
        let k = self.first_from(i);
        proof {
            use_type_invariant(self);
            lemma_far_fits(self.own@.len() as int, self.far@, self.len as int);
            lemma_named_before(self.far@, i as int, k as int);
        }
        self.own.len() as u64 + k as u64
    }

    /// The first of `far` at place `i` or behind it.
    fn first_from(&self, i: u64) -> (k: usize)
        ensures
            k <= self.far@.len(),
            forall|l: int| 0 <= l < k ==> (#[trigger] self.far@[l]).0 < i,
            forall|l: int| k <= l < self.far@.len() ==> (#[trigger] self.far@[l]).0 >= i,
    {
        proof {
            use_type_invariant(self);
        }
        let (mut lo, mut hi) = (0usize, self.far.len());
        while lo < hi
            invariant
                lo <= hi <= self.far@.len(),
                forall|k: int, l: int|
                    0 <= k < l < self.far@.len() ==> (#[trigger] self.far@[k]).0 < (
                    #[trigger] self.far@[l]).0,
                forall|l: int| 0 <= l < lo ==> (#[trigger] self.far@[l]).0 < i,
                forall|l: int| hi <= l < self.far@.len() ==> (#[trigger] self.far@[l]).0 >= i,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            if self.far[mid].0 < i {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Kept entry `k`, with its place.
    pub fn kept_at(&self, k: u64) -> (r: (u64, &T))
        requires
            k < self.kept().len(),
        ensures
            r.0 == self.kept()[k as int].0 && *r.1 == self.kept()[k as int].1,
            r.0 < self@.len() && self@[r.0 as int] == *r.1,
    {
        proof {
            use_type_invariant(self);
        }
        let n = self.own.len() as u64;
        if k < n {
            assert(self.kept()[k as int] == (k, self.own@[k as int]));
            (k, &self.own[k as usize])
        } else {
            assert(self.far@.len() == self.far.len());
            let at = (k - n) as usize;
            assert(at == k - n && self.kept()[k as int] == self.far@[at as int]);
            proof {
                lemma_entry_named(self.own@, self.far@, self.rest, at as int);
            }
            (self.far[at].0, &self.far[at].1)
        }
    }

    /// The number of the kept entry that stands at place `i`, where it is not the usual one.
    pub proof fn lemma_kept(&self, i: int) -> (k: int)
        requires
            0 <= i < self@.len(),
            self@[i] != self.rest(),
        ensures
            0 <= k < self.kept().len(),
            self.kept()[k] == (i as u64, self@[i]),
    {
        assert(self.own@.len() == self.own.len());
        if i < self.own@.len() {
            i
        } else {
            self.own@.len() + lemma_named_at(self.far@, self.rest, i)
        }
    }
}

/// Behind all that `far` names stands the usual entry.
proof fn lemma_usual_behind<T>(far: Seq<(u64, T)>, rest: T, i: int)
    requires
        forall|k: int| 0 <= k < far.len() ==> (#[trigger] far[k]).0 < i,
    ensures
        named_at(far, rest, i) == rest,
{
    if named_at(far, rest, i) != rest {
        let k = lemma_named_at(far, rest, i);
        assert(far[k].0 < i);
    }
}

/// The places of `far` are different ones between `own` and `len`, so they are no more than these.
proof fn lemma_far_fits<T>(own: int, far: Seq<(u64, T)>, len: int)
    requires
        0 <= own <= len,
        forall|k: int| 0 <= k < far.len() ==> own <= (#[trigger] far[k]).0 < len,
        forall|k: int, l: int|
            0 <= k < l < far.len() ==> (#[trigger] far[k]).0 < (#[trigger] far[l]).0,
    ensures
        own + far.len() <= len,
    decreases far.len(),
{
    if far.len() > 0 {
        let less = far.drop_last();
        assert(far.last() == far[far.len() - 1]);
        assert forall|k: int| 0 <= k < less.len() implies own <= (#[trigger] less[k]).0
            < far.last().0 by {
            assert(less[k] == far[k]);
        }
        assert forall|k: int, l: int| 0 <= k < l < less.len() implies (#[trigger] less[k]).0 < (
        #[trigger] less[l]).0 by {
            assert(less[k] == far[k] && less[l] == far[l]);
        }
        lemma_far_fits(own, less, far.last().0 as int);
    }
}

/// How many of `far`, which is in order, lie before place `i`.
spec fn named_before<T>(far: Seq<(u64, T)>, i: int) -> int
    decreases far.len(),
{
    if far.len() == 0 {
        0
    } else if far.last().0 < i {
        far.len() as int
    } else {
        named_before(far.drop_last(), i)
    }
}

/// It is the number of the first at `i` or behind it.
proof fn lemma_named_before<T>(far: Seq<(u64, T)>, i: int, k: int)
    requires
        0 <= k <= far.len(),
        forall|l: int| 0 <= l < k ==> (#[trigger] far[l]).0 < i,
        forall|l: int| k <= l < far.len() ==> (#[trigger] far[l]).0 >= i,
    ensures
        named_before(far, i) == k,
    decreases far.len(),
{
    if k < far.len() {
        assert(far.last() == far[far.len() - 1]);
        assert forall|l: int| 0 <= l < far.drop_last().len() implies far.drop_last()[l]
            == far[l] by {}
        lemma_named_before(far.drop_last(), i, k);
    } else if k > 0 {
        assert(far.last() == far[k - 1]);
    }
}

/// The entry that `far` names at its place.
proof fn lemma_entry_named<T>(own: Seq<T>, far: Seq<(u64, T)>, rest: T, k: int)
    requires
        0 <= k < far.len(),
        own.len() <= far[k].0,
        forall|k: int, l: int|
            0 <= k < l < far.len() ==> (#[trigger] far[k]).0 < (#[trigger] far[l]).0,
    ensures
        entry_at(own, far, rest, far[k].0 as int) == far[k].1,
    decreases far.len(),
{
    assert(far.last() == far[far.len() - 1]);
    if k < far.len() - 1 {
        let less = far.drop_last();
        assert forall|k: int, l: int| 0 <= k < l < less.len() implies (#[trigger] less[k]).0 < (
        #[trigger] less[l]).0 by {
            assert(less[k] == far[k] && less[l] == far[l]);
        }
        assert(less[k] == far[k]);
        lemma_entry_named(own, less, rest, k);
    }
}

/// The place at which `far` names `i`, if the entry there is not the usual one.
proof fn lemma_named_at<T>(far: Seq<(u64, T)>, rest: T, i: int) -> (k: int)
    requires
        named_at(far, rest, i) != rest,
    ensures
        0 <= k < far.len(),
        far[k].0 == i,
        far[k].1 == named_at(far, rest, i),
    decreases far.len(),
{
    assert(far.last() == far[far.len() - 1]);
    if far.last().0 == i {
        far.len() - 1
    } else {
        let k = lemma_named_at(far.drop_last(), rest, i);
        assert(far.drop_last()[k] == far[k]);
        k
    }
}

/// One more name behind all others changes no entry before it.
proof fn lemma_entry_pushed<T>(own: Seq<T>, far: Seq<(u64, T)>, rest: T, x: (u64, T), i: int)
    requires
        own.len() <= x.0,
    ensures
        entry_at(own, far.push(x), rest, i) == if i == x.0 {
            x.1
        } else {
            entry_at(own, far, rest, i)
        },
{
    assert(far.push(x).drop_last() =~= far);
}

} // verus!

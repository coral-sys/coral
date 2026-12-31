//! **Does call `a` end before call `b` starts?** The one answer for everything that orders calls on
//! a device: the lanes that submit them, and the check of a captured graph.
//!
//! Calls are listed in the order in which they are handed over. A call runs on a lane, after every
//! earlier call of that lane, and it may wait for earlier calls of other lanes. `before` follows
//! that as far as it goes, also through a third lane.
//!
//! Each call keeps a **clock**: for each lane, how many of that lane's calls end before it. A lane
//! runs its calls one after the other, so those are the lane's first ones, and one number says
//! which. So `is_before` is a single comparison, exact both ways.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// A call: its lane, and the calls it waits for, by their number in the list.
pub struct LaneCall {
    /// Its lane.
    pub lane: usize,
    /// The calls it waits for.
    pub after: Vec<usize>,
}

impl LaneCall {
    /// It says that it waits for call `a`.
    #[verifier::opaque]
    pub open spec fn waits_for(self, a: int) -> bool {
        exists|k: int| 0 <= k < self.after@.len() && #[trigger] self.after@[k] == a
    }

    /// It can follow `n` calls on `lanes` lanes: its lane is one of them, and it waits only for
    /// calls among those `n`.
    #[verifier::opaque]
    pub open spec fn fits(self, lanes: nat, n: int) -> bool {
        self.lane < lanes && forall|k: int|
            0 <= k < self.after@.len() ==> #[trigger] self.after@[k] < n
    }
}

/// Call `b` starts after call `a` by its own lane or by its own wait.
// verus-lint: allow(no-new-open-spec): one step, which whoever asks for an edge has to show as it stands here
pub open spec fn directly_before(l: Seq<LaneCall>, a: int, b: int) -> bool {
    0 <= a < b < l.len() && (l[a].lane == l[b].lane || l[b].waits_for(a))
}

/// **Call `a` ends before call `b` starts**, over any number of steps.
#[verifier::opaque]
pub open spec fn before(l: Seq<LaneCall>, a: int, b: int) -> bool
    decreases b - a,
{
    directly_before(l, a, b) || exists|m: int|
        a < m < b && before(l, a, m) && #[trigger] directly_before(l, m, b)
}

/// What ends before another starts stands before it in the list.
pub proof fn lemma_before_later(l: Seq<LaneCall>, a: int, b: int)
    requires
        before(l, a, b),
    ensures
        0 <= a < b < l.len(),
    decreases b - a,
{
    reveal(before);
    if !directly_before(l, a, b) {
        let m = choose|m: int| a < m < b && before(l, a, m) && #[trigger] directly_before(l, m, b);
        lemma_before_later(l, a, m);
    }
}

/// **What ends before another starts ends before all that starts behind that one.**
pub proof fn lemma_before_through(l: Seq<LaneCall>, a: int, m: int, b: int)
    requires
        before(l, a, m) && before(l, m, b),
    ensures
        before(l, a, b),
    decreases b - m,
{
    lemma_before_later(l, a, m);
    lemma_before_later(l, m, b);
    reveal(before);
    if !directly_before(l, m, b) {
        let k = choose|k: int| m < k < b && before(l, m, k) && #[trigger] directly_before(l, k, b);
        lemma_before_through(l, a, m, k);
    }
}

/// How many of the first `n` calls are on lane `x`.
pub closed spec fn on_lane(l: Seq<LaneCall>, x: int, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        on_lane(l, x, n - 1) + if l[n - 1].lane == x {
            1nat
        } else {
            0nat
        }
    }
}

/// The clock `c` has call `a`: it counts more of the lane of `a` than stand there before `a`.
pub closed spec fn has_call(l: Seq<LaneCall>, c: Seq<usize>, a: int) -> bool {
    on_lane(l, l[a].lane as int, a) < c[l[a].lane as int]
}

/// **`c` is the clock of call `b`**: it counts every call before `b` in the list that ends before
/// `b` starts, and it counts no call that is not there.
#[verifier::opaque]
pub open spec fn is_clock(l: Seq<LaneCall>, b: int, c: Seq<usize>) -> bool {
    &&& forall|x: int| 0 <= x < c.len() ==> #[trigger] c[x] <= on_lane(l, x, b)
    &&& forall|a: int| 0 <= a < b ==> (#[trigger] has_call(l, c, a) <==> before(l, a, b))
}

/// The calls handed over so far, each with its clock.
pub struct LaneOrder {
    calls: Vec<LaneCall>,
    /// The clocks, one after the other: a number a lane.
    clocks: Vec<usize>,
    /// How many calls of its lane stand before each call.
    places: Vec<usize>,
    /// How many calls each lane has.
    sizes: Vec<usize>,
    /// The last call of each lane that has one.
    last: Vec<usize>,
}

impl LaneOrder {
    /// The calls, in the order in which they are handed over.
    pub closed spec fn view(&self) -> Seq<LaneCall> {
        self.calls@
    }

    /// The number of lanes.
    pub closed spec fn lanes(&self) -> nat {
        self.sizes@.len()
    }

    /// Where the clock of call `i` begins.
    spec fn begin(&self, i: int) -> int {
        i * self.lanes()
    }

    /// The clock of call `i`.
    spec fn clock(&self, i: int) -> Seq<usize> {
        self.clocks@.subrange(self.begin(i), self.begin(i) + self.lanes())
    }

    /// Every call fits where it stands, and what is kept beside the calls is right.
    pub closed spec fn wf(&self) -> bool {
        let l = self.calls@;
        &&& self.clocks@.len() == l.len() * self.lanes() && self.places@.len() == l.len()
            && self.last@.len() == self.lanes()
        &&& forall|i: int| 0 <= i < l.len() ==> (#[trigger] l[i]).fits(self.lanes(), i)
        &&& forall|i: int|
            0 <= i < l.len() ==> #[trigger] self.places@[i] == on_lane(l, l[i].lane as int, i)
        &&& forall|i: int| 0 <= i < l.len() ==> is_clock(l, i, #[trigger] self.clock(i))
        &&& forall|x: int|
            0 <= x < self.lanes() ==> #[trigger] self.sizes@[x] == on_lane(l, x, l.len() as int)
        &&& forall|x: int|
            0 <= x < self.lanes() && self.sizes@[x] > 0 ==> is_last(
                l,
                x,
                (#[trigger] self.last@[x]) as int,
            )
    }

    /// No call yet, on `lanes` lanes.
    pub fn new(lanes: usize) -> (r: LaneOrder)
        ensures
            r.wf() && r.lanes() == lanes && r.view() == Seq::<LaneCall>::empty(),
    {
        LaneOrder {
            calls: Vec::new(),
            clocks: Vec::new(),
            places: Vec::new(),
            sizes: vec![0; lanes],
            last: vec![0; lanes],
        }
    }

    /// **`n` calls on one lane**, so each after all those before it.
    pub fn one_lane(n: usize) -> (r: LaneOrder)
        ensures
            r.wf() && r.lanes() == 1 && r.view().len() == n,
            forall|a: int, b: int| #[trigger] before(r.view(), a, b) <==> 0 <= a < b < n,
    {
        let mut r = LaneOrder::new(1);
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n && r.wf() && r.lanes() == 1 && r.view().len() == i && forall|k: int|
                    0 <= k < i ==> (#[trigger] r.view()[k]).lane == 0,
            decreases n - i,
        {
            let e = LaneCall { lane: 0, after: Vec::new() };
            assert(e.fits(1, i as int)) by {
                reveal(LaneCall::fits);
            }
            let c = r.clock_for(&e);
            r.add(e, c);
            i += 1;
        }
        proof {
            let l = r.view();
            assert forall|a: int, b: int| #[trigger] before(l, a, b) <==> 0 <= a < b < n by {
                if before(l, a, b) {
                    lemma_before_later(l, a, b);
                }
                if 0 <= a < b < n {
                    assert(l[a].lane == 0 && l[b].lane == 0);
                    assert(directly_before(l, a, b));
                    reveal(before);
                }
            }
        }
        r
    }

    /// The calls, in the order in which they are handed over.
    pub fn calls(&self) -> (r: &[LaneCall])
        ensures
            r@ == self.view(),
    {
        self.calls.as_slice()
    }

    /// **Whether call `a` ends before call `b` starts.** One compare, exact both ways.
    pub fn is_before(&self, a: usize, b: usize) -> (r: bool)
        requires
            self.wf() && a < self.view().len() && b < self.view().len(),
        ensures
            r <==> before(self.view(), a as int, b as int),
    {
        proof {
            self.lemma_is_before(a as int, b as int);
        }
        self.places[a] < self.clocks[b * self.sizes.len() + self.calls[a].lane]
    }

    /// **The clock that `e` would have** as the next call. The order stays as it is.
    pub fn clock_for(&self, e: &LaneCall) -> (c: Vec<usize>)
        requires
            self.wf() && e.fits(self.lanes(), self.view().len() as int),
        ensures
            c@.len() == self.lanes() && is_clock(
                self.view().push(*e),
                self.view().len() as int,
                c@,
            ),
    {
        let mut c: Vec<usize> = vec![0; self.sizes.len()];
        proof {
            reveal(LaneCall::fits);
            reveal(LaneOrder::has_first);
        }
        if self.sizes[e.lane] > 0 {
            self.follow(&mut c, self.last[e.lane]);
        }
        let mut k: usize = 0;
        while k < e.after.len()
            invariant
                self.wf() && e.fits(self.lanes(), self.view().len() as int),
                k <= e.after@.len() && c@.len() == self.lanes() && self.has_first(*e, c@, k as int),
            decreases e.after@.len() - k,
        {
            proof {
                reveal(LaneCall::fits);
                reveal(LaneOrder::has_first);
            }
            let ghost c0 = c@;
            self.follow(&mut c, e.after[k]);
            proof {
                self.lemma_one_more(*e, c0, c@, k as int);
            }
            k += 1;
        }
        proof {
            self.lemma_next_clock(*e, c@);
        }
        c
    }

    /// `e` is handed over, with its clock.
    pub fn add(&mut self, e: LaneCall, c: Vec<usize>)
        requires
            old(self).wf() && e.fits(old(self).lanes(), old(self).view().len() as int),
            c@.len() == old(self).lanes() && is_clock(
                old(self).view().push(e),
                old(self).view().len() as int,
                c@,
            ),
        ensures
            final(self).wf() && final(self).lanes() == old(self).lanes() && final(self).view()
                == old(self).view().push(e),
    {
        proof {
            reveal(LaneCall::fits);
            lemma_on_lane(self.calls@, e.lane as int, 0, self.calls@.len() as int);
        }
        let ghost (was, call, clock) = (*self, e, c@);
        let (n, x, mut c) = (self.calls.len(), e.lane, c);
        let place = self.sizes[x];
        self.calls.push(e);
        self.clocks.append(&mut c);
        self.places.push(place);
        assert(self.calls.len() == n + 1);
        self.sizes.set(x, place + 1);
        self.last.set(x, n);
        proof {
            self.lemma_added(was, call, clock);
        }
    }

    /// `c` takes in call `m` and all that ends before it.
    fn follow(&self, c: &mut Vec<usize>, m: usize)
        requires
            self.wf() && m < self.view().len() && old(c)@.len() == self.lanes(),
            counts_calls(self.view(), old(c)@),
        ensures
            final(c)@.len() == self.lanes() && counts_calls(self.view(), final(c)@),
            forall|a: int|
                0 <= a < self.view().len() ==> (#[trigger] has_call(self.view(), final(c)@, a)
                    <==> has_call(self.view(), old(c)@, a) || at_or_before(
                    self.view(),
                    a,
                    m as int,
                )),
    {
        proof {
            self.lemma_clock_at(m as int);
        }
        let ghost (c0, d) = (c@, self.clock(m as int));
        let lanes = self.sizes.len();
        let first = m * lanes;
        let mut x: usize = 0;
        while x < lanes
            invariant
                x <= lanes && lanes == self.lanes() && c@.len() == lanes && c0.len() == lanes,
                first == self.begin(m as int) && first + lanes <= self.clocks@.len() <= usize::MAX
                    && d == self.clock(m as int),
                forall|y: int|
                    0 <= y < lanes ==> #[trigger] c@[y] == if y < x && c0[y] < d[y] {
                        d[y]
                    } else {
                        c0[y]
                    },
            decreases lanes - x,
        {
            let known = self.clocks[first + x];
            if c[x] < known {
                c.set(x, known);
            }
            x += 1;
        }
        let (lane, place) = (self.calls[m].lane, self.places[m]);
        if c[lane] <= place {
            c.set(lane, place + 1);
        }
        proof {
            self.lemma_followed(c0, c@, m as int);
        }
    }

    /// `c` has the calls up to the last one of the lane of `e`, and up to each of its first `k`
    /// waits.
    #[verifier::opaque]
    spec fn has_first(&self, e: LaneCall, c: Seq<usize>, k: int) -> bool {
        counts_calls(self.calls@, c) && forall|a: int|
            0 <= a < self.calls@.len() ==> (#[trigger] has_call(self.calls@, c, a)
                <==> self.by_lane(e.lane as int, a) || by_wait(self.calls@, e, a, k))
    }

    /// Call `a` ends before a next call of lane `x` starts, by that lane alone.
    spec fn by_lane(&self, x: int, a: int) -> bool {
        self.sizes@[x] > 0 && at_or_before(self.calls@, a, self.last@[x] as int)
    }

    /// Where the clock of call `m` lies, and that a count has room for one more: the list of the
    /// calls has.
    proof fn lemma_clock_at(&self, m: int)
        requires
            self.wf() && 0 <= m < self.calls@.len(),
        ensures
            0 <= self.begin(m) && self.begin(m) + self.lanes() <= self.clocks@.len() <= usize::MAX,
            self.clock(m).len() == self.lanes() && self.calls@[m].lane < self.lanes()
                && self.places@[m] <= m < usize::MAX,
            forall|x: int|
                0 <= x < self.lanes() ==> self.clocks@[self.begin(m) + x] == #[trigger] self.clock(
                    m,
                )[x],
    {
        let (w, n) = (self.lanes() as int, self.calls@.len() as int);
        lemma_mul_nonnegative(m, w);
        lemma_mul_inequality(m + 1, n, w);
        lemma_mul_is_distributive_add_other_way(w, m, 1);
        assert(self.calls@[m].fits(self.lanes(), m));
        reveal(LaneCall::fits);
        lemma_on_lane(self.calls@, self.calls@[m].lane as int, 0, m);
        assert(self.calls.len() == n && self.clocks.len() == self.clocks@.len());
    }

    /// The compare says it.
    proof fn lemma_is_before(&self, a: int, b: int)
        requires
            self.wf() && 0 <= a < self.calls@.len() && 0 <= b < self.calls@.len(),
        ensures
            self.calls@[a].lane < self.lanes() && 0 <= self.begin(b) && self.begin(b) + self.lanes()
                <= self.clocks@.len() <= usize::MAX,
            self.places@[a] < self.clocks@[self.begin(b) + self.calls@[a].lane] <==> before(
                self.calls@,
                a,
                b,
            ),
    {
        let l = self.calls@;
        self.lemma_clock_at(a);
        self.lemma_clock_at(b);
        let (x, d) = (l[a].lane as int, self.clock(b));
        assert(is_clock(l, b, d) && d[x] == self.clocks@[self.begin(b) + x]);
        reveal(is_clock);
        if a >= b {
            lemma_on_lane(l, x, b, a);
            reveal(before);
        } else {
            assert(has_call(l, d, a) <==> before(l, a, b));
        }
    }

    /// One wait more.
    proof fn lemma_one_more(&self, e: LaneCall, c0: Seq<usize>, c: Seq<usize>, k: int)
        requires
            0 <= k < e.after@.len() && self.has_first(e, c0, k) && counts_calls(self.calls@, c),
            forall|a: int|
                0 <= a < self.calls@.len() ==> (#[trigger] has_call(self.calls@, c, a)
                    <==> has_call(self.calls@, c0, a) || at_or_before(
                    self.calls@,
                    a,
                    e.after@[k] as int,
                )),
        ensures
            self.has_first(e, c, k + 1),
    {
        reveal(LaneOrder::has_first);
    }

    /// A clock with a bound for each lane has what the clock of `m` has, and `m`.
    proof fn lemma_followed(&self, c0: Seq<usize>, c: Seq<usize>, m: int)
        requires
            self.wf() && 0 <= m < self.calls@.len() && c0.len() == self.lanes() && c.len()
                == self.lanes(),
            counts_calls(self.calls@, c0),
            forall|y: int|
                0 <= y < c.len() ==> #[trigger] c[y] == ({
                    let most = if c0[y] < self.clock(m)[y] {
                        self.clock(m)[y] as int
                    } else {
                        c0[y] as int
                    };
                    if y == self.calls@[m].lane && most <= self.places@[m] {
                        self.places@[m] + 1
                    } else {
                        most
                    }
                }),
        ensures
            counts_calls(self.calls@, c),
            forall|a: int|
                0 <= a < self.calls@.len() ==> (#[trigger] has_call(self.calls@, c, a)
                    <==> has_call(self.calls@, c0, a) || at_or_before(self.calls@, a, m)),
    {
        let (l, d, lane) = (self.calls@, self.clock(m), self.calls@[m].lane as int);
        self.lemma_clock_at(m);
        assert(is_clock(l, m, d));
        reveal(is_clock);
        assert forall|y: int| 0 <= y < c.len() implies #[trigger] c[y] <= on_lane(
            l,
            y,
            l.len() as int,
        ) by {
            lemma_on_lane(l, y, m, l.len() as int);
            assert(c0[y] <= on_lane(l, y, l.len() as int) && d[y] <= on_lane(l, y, m));
        }
        assert forall|a: int| 0 <= a < l.len() implies (#[trigger] has_call(l, c, a) <==> has_call(
            l,
            c0,
            a,
        ) || at_or_before(l, a, m)) by {
            let y = l[a].lane as int;
            self.lemma_clock_at(a);
            reveal(before);
            if a < m {
                lemma_on_lane(l, y, a, m);
                assert(has_call(l, d, a) <==> before(l, a, m));
                assert(y == lane ==> directly_before(l, a, m));
            } else {
                lemma_on_lane(l, y, m, a);
                assert(d[y] <= on_lane(l, y, m));
            }
        }
    }

    /// A clock that has the calls up to the last one of the lane and up to each wait is that of the
    /// next call.
    proof fn lemma_next_clock(&self, e: LaneCall, c: Seq<usize>)
        requires
            self.wf() && e.fits(self.lanes(), self.calls@.len() as int) && c.len() == self.lanes(),
            self.has_first(e, c, e.after@.len() as int),
        ensures
            is_clock(self.calls@.push(e), self.calls@.len() as int, c),
    {
        let (l, l2, b) = (self.calls@, self.calls@.push(e), self.calls@.len() as int);
        reveal(LaneOrder::has_first);
        assert forall|y: int| 0 <= y < c.len() implies #[trigger] c[y] <= on_lane(l2, y, b) by {
            lemma_on_lane_same(l, l2, y, b);
        }
        assert forall|a: int| 0 <= a < b implies (#[trigger] has_call(l2, c, a) <==> before(
            l2,
            a,
            b,
        )) by {
            assert(l2[a] == l[a]);
            lemma_on_lane_same(l, l2, l[a].lane as int, a);
            assert(has_call(l2, c, a) <==> has_call(l, c, a));
            self.lemma_next_before(e, a);
        }
        reveal(is_clock);
    }

    /// What ends before the next call: all up to the last call of its lane, and all up to each call
    /// it waits for.
    proof fn lemma_next_before(&self, e: LaneCall, a: int)
        requires
            self.wf() && e.fits(self.lanes(), self.calls@.len() as int) && 0 <= a
                < self.calls@.len(),
        ensures
            before(self.calls@.push(e), a, self.calls@.len() as int) <==> self.by_lane(
                e.lane as int,
                a,
            ) || by_wait(self.calls@, e, a, e.after@.len() as int),
    {
        let (l, l2, b, x) = (
            self.calls@,
            self.calls@.push(e),
            self.calls@.len() as int,
            e.lane as int,
        );
        reveal(before);
        reveal(LaneCall::waits_for);
        reveal(LaneCall::fits);
        assert(l2[a] == l[a] && l2[b] == e);
        if self.by_lane(x, a) || by_wait(l, e, a, e.after@.len() as int) {
            let m = if self.by_lane(x, a) {
                self.last@[x] as int
            } else {
                e.after@[choose|j: int|
                    0 <= j < e.after@.len() && #[trigger] at_or_before(
                        l,
                        a,
                        e.after@[j] as int,
                    )] as int
            };
            assert(at_or_before(l, a, m) && 0 <= m < b && l2[m] == l[m]);
            assert(directly_before(l2, m, b));
            if a != m {
                lemma_before_same(l, e, a, m);
            }
        }
        if before(l2, a, b) {
            // The step into `b`: from `a` itself, or from `m` that comes after it.
            let m = if directly_before(l2, a, b) {
                a
            } else {
                choose|m: int| a < m < b && before(l2, a, m) && #[trigger] directly_before(l2, m, b)
            };
            assert(directly_before(l2, m, b) && l2[m] == l[m]);
            if a != m {
                lemma_before_same(l, e, a, m);
            }
            assert(at_or_before(l, a, m));
            if l[m].lane == x {
                lemma_on_lane(l, x, m, b);
                let z = self.last@[x] as int;
                assert(is_last(l, x, z));
                if m != z {
                    assert(directly_before(l, m, z));
                    assert(before(l, a, z));
                }
                assert(self.by_lane(x, a));
            } else {
                let j = choose|j: int| 0 <= j < e.after@.len() && #[trigger] e.after@[j] == m;
                assert(at_or_before(l, a, e.after@[j] as int));
            }
        }
    }

    /// What is kept beside the calls is right with one call more.
    proof fn lemma_added(&self, was: LaneOrder, e: LaneCall, c: Seq<usize>)
        requires
            was.wf() && e.fits(was.lanes(), was.calls@.len() as int) && c.len() == was.lanes(),
            is_clock(was.calls@.push(e), was.calls@.len() as int, c),
            self.calls@ == was.calls@.push(e) && self.clocks@ == was.clocks@ + c,
            self.places@ == was.places@.push(was.sizes@[e.lane as int]),
            self.sizes@.len() == was.lanes() && self.last@.len() == was.lanes(),
            forall|y: int|
                0 <= y < was.lanes() ==> #[trigger] self.sizes@[y] == was.sizes@[y] + if y
                    == e.lane {
                    1int
                } else {
                    0int
                },
            forall|y: int|
                0 <= y < was.lanes() ==> #[trigger] self.last@[y] == if y == e.lane {
                    was.calls@.len() as int
                } else {
                    was.last@[y] as int
                },
        ensures
            self.wf(),
    {
        let (l, l2, n, w) = (was.calls@, self.calls@, was.calls@.len() as int, was.lanes() as int);
        reveal(LaneCall::fits);
        lemma_mul_is_distributive_add_other_way(w, n, 1);
        assert(l2[n] == e && forall|i: int| 0 <= i < n ==> l2[i] == l[i]);
        assert forall|y: int, i: int| 0 <= i <= n implies #[trigger] on_lane(l2, y, i) == on_lane(
            l,
            y,
            i,
        ) by {
            lemma_on_lane_same(l, l2, y, i);
        }
        assert forall|i: int| 0 <= i < l2.len() implies (#[trigger] l2[i]).fits(
            self.lanes(),
            i,
        ) by {
            assert(i < n ==> l[i].fits(self.lanes(), i));
        }
        assert forall|i: int| 0 <= i < l2.len() implies #[trigger] self.places@[i] == on_lane(
            l2,
            l2[i].lane as int,
            i,
        ) by {}
        assert forall|i: int| 0 <= i < l2.len() implies is_clock(
            l2,
            i,
            #[trigger] self.clock(i),
        ) by {
            if i < n {
                was.lemma_clock_at(i);
                assert(self.clock(i) =~= was.clock(i));
                lemma_clock_same(l, e, i, was.clock(i));
            } else {
                assert(self.clock(n) =~= c);
            }
        }
        assert forall|y: int| 0 <= y < self.lanes() implies #[trigger] self.sizes@[y] == on_lane(
            l2,
            y,
            l2.len() as int,
        ) by {
            assert(on_lane(l2, y, n + 1) == on_lane(l2, y, n) + if l2[n].lane == y {
                1nat
            } else {
                0nat
            });
        }
        assert forall|y: int| 0 <= y < self.lanes() && self.sizes@[y] > 0 implies is_last(
            l2,
            y,
            (#[trigger] self.last@[y]) as int,
        ) by {
            if y != e.lane {
                assert(is_last(l, y, was.last@[y] as int));
            }
        }
    }
}

/// Call `a` is one of the first `k` calls that `e` waits for, or ends before one.
spec fn by_wait(l: Seq<LaneCall>, e: LaneCall, a: int, k: int) -> bool {
    exists|j: int| 0 <= j < k && #[trigger] at_or_before(l, a, e.after@[j] as int)
}

/// Call `a` is call `m` or ends before it.
spec fn at_or_before(l: Seq<LaneCall>, a: int, m: int) -> bool {
    a == m || before(l, a, m)
}

/// `c` counts no call that is not there.
spec fn counts_calls(l: Seq<LaneCall>, c: Seq<usize>) -> bool {
    forall|x: int| 0 <= x < c.len() ==> #[trigger] c[x] <= on_lane(l, x, l.len() as int)
}

/// `z` is the last call of lane `x`.
spec fn is_last(l: Seq<LaneCall>, x: int, z: int) -> bool {
    0 <= z < l.len() && l[z].lane == x && forall|i: int|
        z < i < l.len() ==> (#[trigger] l[i]).lane != x
}

/// A longer part of the list has no fewer calls of a lane, and more if one of them stands at `a`.
proof fn lemma_on_lane(l: Seq<LaneCall>, x: int, a: int, n: int)
    requires
        0 <= a <= n,
    ensures
        on_lane(l, x, a) <= on_lane(l, x, n) <= n,
        a < n && l[a].lane == x ==> on_lane(l, x, a) < on_lane(l, x, n),
    decreases n,
{
    if a < n {
        lemma_on_lane(l, x, a, n - 1);
    } else if n > 0 {
        lemma_on_lane(l, x, a - 1, n - 1);
    }
}

/// The count reads the lanes of the first `n` calls alone.
proof fn lemma_on_lane_same(l: Seq<LaneCall>, l2: Seq<LaneCall>, x: int, n: int)
    requires
        forall|i: int| 0 <= i < n ==> #[trigger] l2[i] == l[i],
    ensures
        on_lane(l2, x, n) == on_lane(l, x, n),
    decreases n,
{
    if n > 0 {
        lemma_on_lane_same(l, l2, x, n - 1);
        assert(l2[n - 1] == l[n - 1]);
    }
}

/// A call more changes nothing between the calls that are there.
proof fn lemma_before_same(l: Seq<LaneCall>, e: LaneCall, a: int, b: int)
    requires
        0 <= a && 0 <= b < l.len(),
    ensures
        before(l.push(e), a, b) <==> before(l, a, b),
    decreases b - a,
{
    let l2 = l.push(e);
    reveal(before);
    assert(forall|i: int| 0 <= i < l.len() ==> l2[i] == l[i]);
    assert forall|m: int| a <= m < b implies directly_before(l2, m, b)
        == #[trigger] directly_before(l, m, b) by {}
    assert forall|m: int| a < m < b implies before(l2, a, m) == before(l, a, m) && directly_before(
        l2,
        m,
        b,
    ) == #[trigger] directly_before(l, m, b) by {
        lemma_before_same(l, e, a, m);
    }
    if before(l2, a, b) && !directly_before(l2, a, b) {
        let m = choose|m: int|
            a < m < b && before(l2, a, m) && #[trigger] directly_before(l2, m, b);
        assert(directly_before(l, m, b));
    }
    if before(l, a, b) && !directly_before(l, a, b) {
        let m = choose|m: int| a < m < b && before(l, a, m) && #[trigger] directly_before(l, m, b);
        assert(directly_before(l2, m, b));
    }
    assert(a < b ==> directly_before(l2, a, b) == directly_before(l, a, b));
}

/// So a clock stays one.
proof fn lemma_clock_same(l: Seq<LaneCall>, e: LaneCall, b: int, c: Seq<usize>)
    requires
        0 <= b < l.len() && is_clock(l, b, c),
    ensures
        is_clock(l.push(e), b, c),
{
    let l2 = l.push(e);
    reveal(is_clock);
    assert forall|x: int| 0 <= x < c.len() implies #[trigger] c[x] <= on_lane(l2, x, b) by {
        lemma_on_lane_same(l, l2, x, b);
    }
    assert forall|a: int| 0 <= a < b implies (#[trigger] has_call(l2, c, a) <==> before(
        l2,
        a,
        b,
    )) by {
        assert(l2[a] == l[a]);
        lemma_on_lane_same(l, l2, l[a].lane as int, a);
        lemma_before_same(l, e, a, b);
        assert(has_call(l, c, a) <==> before(l, a, b));
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// The order of `calls`: the lane of each, and the calls it waits for.
    fn order(lanes: usize, calls: &[(usize, Vec<usize>)]) -> LaneOrder {
        let mut all = LaneOrder::new(lanes);
        for (lane, after) in calls {
            let next = LaneCall {
                lane: *lane,
                after: after.clone(),
            };
            let clock = all.clock_for(&next);
            all.add(next, clock);
        }
        all
    }

    /// Two lanes: 0 and 3 on the first, 1, 2 and 4 on the second. Call 2 waits for 0, and call 3
    /// for 1.
    #[test]
    fn five_calls_on_two_lanes() {
        let all = order(
            2,
            &[
                (0, vec![]),
                (1, vec![]),
                (1, vec![0]),
                (0, vec![1]),
                (1, vec![]),
            ],
        );
        let says: Vec<Vec<usize>> = (0..5)
            .map(|b| (0..5).filter(|a| all.is_before(*a, b)).collect())
            .collect();
        assert_eq!(
            says,
            [vec![], vec![], vec![0, 1], vec![0, 1], vec![0, 1, 2]]
        );
        assert_eq!(
            all.calls().iter().map(|c| c.lane).collect::<Vec<_>>(),
            [0, 1, 1, 0, 1]
        );
    }

    /// Every list of four calls on three lanes, with every choice of waits, against a walk over
    /// single steps.
    #[test]
    fn every_list_of_four_calls_agrees_with_a_walk() {
        const N: usize = 4;
        let mut lists: Vec<Vec<(usize, Vec<usize>)>> = vec![vec![]];
        for i in 0..N {
            let longer = |l: &Vec<(usize, Vec<usize>)>| -> Vec<_> {
                let calls = (0..3).flat_map(|lane| (0..1usize << i).map(move |w| (lane, w)));
                let one = |(lane, w): (usize, usize)| {
                    (lane, (0..i).filter(|a| w >> a & 1 == 1).collect::<Vec<_>>())
                };
                calls
                    .map(|c| l.iter().cloned().chain([one(c)]).collect())
                    .collect()
            };
            lists = lists.iter().flat_map(longer).collect();
        }
        assert_eq!(lists.len(), 81 * 64);
        for l in &lists {
            let all = order(3, l);
            let step = |a: usize, b: usize| a < b && (l[a].0 == l[b].0 || l[b].1.contains(&a));
            for a in 0..N {
                // Whether `a` ends before call 0, 1, .. starts.
                let mut ends = vec![false; a + 1];
                for b in a + 1..N {
                    ends.push(step(a, b) || (a + 1..b).any(|m| ends[m] && step(m, b)));
                }
                for (b, want) in ends.iter().enumerate() {
                    assert_eq!(all.is_before(a, b), *want, "{a} and {b} of {l:?}");
                }
            }
        }
    }
}

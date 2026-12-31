//! **The earlier events of a run that each event meets** (`meets_earlier`): what a recorded graph
//! has to keep in order, asked once a graph at the start of a server.
//!
//! A pair that meets (the core's `events_meet`) is never missing; a pair too many costs time alone.
//! A test of each pair would compare the tiles and facts of some 100,000 pairs a graph. Here each
//! event is put down once as numbers: the tiles that it reads and writes, and the facts that it
//! leaves and asks, where equal facts have one number (`FactNumbers`). Behind each number stand the
//! events that have it, so an event looks only at those that it shares a number with. Two
//! collectives meet without a tile: each event that may be a part of one writes one tile more,
//! behind the last of the plan.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::ptr_arg,
    reason = "the lists are Vecs, and their views are what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::accessed_listed::lemma_access_listed;
use crate::int_pass::int_fact_eq;
use crate::lists::*;
#[cfg(verus_keep_ghost)]
use crate::order::has;
#[cfg(verus_keep_ghost)]
use crate::order::lemma_has_push;
use crate::tiles::*;
use crate::touch::*;
use coral_collections::nested_lists::NestedLists;
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::*;
use coral_plan_ir::place::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Who has a number
/// The four lists of an event.
enum NumberList {
    /// The tiles that it reads.
    Reads,
    /// The tiles that it writes.
    Writes,
    /// The facts that it leaves.
    Leaves,
    /// The facts that it asks.
    Asks,
}

/// One of the four lists of event `x`.
spec fn column(x: EventNumbers, c: NumberList) -> Seq<usize> {
    match c {
        NumberList::Reads => x.reads@,
        NumberList::Writes => x.writes@,
        NumberList::Leaves => x.leaves@,
        NumberList::Asks => x.asks@,
    }
}

/// Behind number `t` of `p` stands each of the first `n` events of `s` whose list `c` has `t`.
#[verifier::opaque]
spec fn posted(p: NestedLists<usize>, s: Seq<EventNumbers>, c: NumberList, n: int) -> bool {
    forall|a: int, t: int|
        #![trigger has(column(s[a], c), t)]
        0 <= a < n && has(column(s[a], c), t) ==> 0 <= t < p@.len() && has(p@[t], a)
}

/// Only events before `n` stand there.
#[verifier::opaque]
spec fn posted_below(p: NestedLists<usize>, n: int) -> bool {
    forall|t: int| 0 <= t < p@.len() ==> tiles_below(#[trigger] p@[t], n)
}

/// Where a list has a number.
proof fn lemma_has_at(l: Seq<usize>, t: int) -> (i: int)
    requires
        has(l, t),
    ensures
        0 <= i < l.len() && l[i] == t,
{
    reveal(has);
    choose|i: int| 0 <= i < l.len() && #[trigger] l[i] == t
}

/// Who stood there stands there still, and event `b` stands behind each number of its list `l`.
proof fn lemma_posted_one(
    p0: NestedLists<usize>,
    p: NestedLists<usize>,
    s: Seq<EventNumbers>,
    c: NumberList,
    b: int,
)
    requires
        0 <= b < s.len(),
        p@.len() == p0@.len(),
        posted(p0, s, c, b),
        tiles_below(column(s[b], c), p@.len() as int),
        forall|t: int, a: int| 0 <= t < p@.len() && #[trigger] has(p0@[t], a) ==> has(p@[t], a),
        forall|k: int|
            0 <= k < column(s[b], c).len() ==> has(p@[#[trigger] column(s[b], c)[k] as int], b),
    ensures
        posted(p, s, c, b + 1),
{
    reveal(posted);
    assert forall|a: int, t: int|
        #![trigger has(column(s[a], c), t)]
        0 <= a < b + 1 && has(column(s[a], c), t) implies 0 <= t < p@.len() && has(p@[t], a) by {
        if a < b {
            assert(has(p0@[t], a));
        } else {
            let k = lemma_has_at(column(s[b], c), t);
            reveal(tiles_below);
            assert(has(p@[column(s[b], c)[k] as int], b));
        }
    }
}

/// Event `b`, whose list is `l`, stands behind each of its numbers.
fn post(
    p: &mut NestedLists<usize>,
    l: &Vec<usize>,
    b: usize,
    Ghost(s): Ghost<Seq<EventNumbers>>,
    Ghost(c): Ghost<NumberList>,
)
    requires
        b < s.len(),
        l@ == column(s[b as int], c),
        tiles_below(l@, old(p)@.len() as int),
        posted(*old(p), s, c, b as int),
        posted_below(*old(p), b as int),
    ensures
        final(p)@.len() == old(p)@.len(),
        posted(*final(p), s, c, b + 1),
        posted_below(*final(p), b + 1),
{
    let ghost p0 = *p;
    proof {
        lemma_below_on(*p, b as int);
    }
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            p@.len() == p0@.len(),
            tiles_below(l@, p0@.len() as int),
            posted_below(*p, b + 1),
            forall|t: int, a: int|
                0 <= t < p0@.len() && #[trigger] has(p0@[t], a) ==> has(p@[t], a),
            forall|k: int| 0 <= k < i ==> has(p@[#[trigger] l@[k] as int], b as int),
        decreases l@.len() - i,
    {
        let t = l[i];
        proof {
            reveal(tiles_below);
        }
        let ghost p1 = *p;
        let _pushed = p.push(t, b);
        proof {
            lemma_pushed(p1, *p, t as int, b);
        }
        i += 1;
    }
    proof {
        lemma_posted_one(p0, *p, s, c, b as int);
    }
}

/// Events before `n` are events before `n + 1`.
proof fn lemma_below_on(p: NestedLists<usize>, n: int)
    requires
        posted_below(p, n),
    ensures
        posted_below(p, n + 1),
{
    reveal(posted_below);
    reveal(tiles_below);
}

/// Event `b` is put behind number `t`, and nobody goes.
proof fn lemma_pushed(p1: NestedLists<usize>, p: NestedLists<usize>, t: int, b: usize)
    requires
        0 <= t < p1@.len(),
        p@ == p1@.update(t, p1@[t].push(b)),
        posted_below(p1, b + 1),
    ensures
        p@.len() == p1@.len(),
        posted_below(p, b + 1),
        has(p@[t], b as int),
        forall|u: int, a: int| 0 <= u < p@.len() && #[trigger] has(p1@[u], a) ==> has(p@[u], a),
{
    lemma_has_push(p1@[t], b, b as int);
    assert forall|u: int, a: int| 0 <= u < p@.len() && #[trigger] has(p1@[u], a) implies has(
        p@[u],
        a,
    ) by {
        if u == t {
            lemma_has_push(p1@[u], b, a);
        }
    }
    reveal(posted_below);
    reveal(tiles_below);
    assert(tiles_below(p1@[t], b + 1));
}

/// Event `b`'s list is `l`: every event that stands behind one of its numbers is marked in `row`.
fn mark(p: &NestedLists<usize>, l: &Vec<usize>, row: &mut Vec<bool>, steps: &mut u64)
    requires
        posted_below(*p, old(row)@.len() as int),
    ensures
        marks_stay(old(row)@, final(row)@),
        all_marked(*p, l@, final(row)@),
{
    let ghost r0 = row@;
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            row@.len() == r0.len(),
            posted_below(*p, r0.len() as int),
            forall|a: int| 0 <= a < r0.len() && r0[a] ==> #[trigger] row@[a],
            forall|k: int, a: int|
                #![trigger l@[k], has(p@[l@[k] as int], a)]
                0 <= k < i && l@[k] < p@.len() && has(p@[l@[k] as int], a) ==> 0 <= a < row@.len()
                    && row@[a],
        decreases l@.len() - i,
    {
        if let Some(s) = p.list(l[i]) {
            let ghost r1 = row@;
            coral_graph_ir::steps::count(steps, s.len() as u64);
            assert(tiles_below(s@, r0.len() as int)) by {
                reveal(posted_below);
            }
            let mut k: usize = 0;
            while k < s.len()
                invariant
                    k <= s@.len(),
                    row@.len() == r0.len() == r1.len(),
                    tiles_below(s@, r0.len() as int),
                    forall|a: int| 0 <= a < r1.len() && r1[a] ==> #[trigger] row@[a],
                    forall|x: int| 0 <= x < k ==> row@[#[trigger] s@[x] as int],
                decreases s@.len() - k,
            {
                assert(s@[k as int] < row@.len()) by {
                    reveal(tiles_below);
                }
                let a = s[k];
                row.set(a, true);
                k += 1;
            }
            assert forall|a: int| #[trigger] has(s@, a) implies 0 <= a < row@.len() && row@[a] by {
                reveal(tiles_below);
                let x = lemma_has_at(s@, a);
                assert(row@[s@[x] as int]);
            }
        }
        i += 1;
    }
    proof {
        reveal(all_marked);
    }
    assert forall|t: int, a: int|
        #![trigger has(l@, t), has(p@[t], a)]
        has(l@, t) && 0 <= t < p@.len() && has(p@[t], a) implies 0 <= a < row@.len() && row@[a] by {
        let k = lemma_has_at(l@, t);
        assert(has(p@[l@[k] as int], a));
    }
}

/// The numbers of `ts`, each once. `stamp[t] == id`: `t` is there already.
fn each_once(ts: &Vec<usize>, stamp: &mut Vec<usize>, id: usize) -> (r: Vec<usize>)
    requires
        tiles_below(ts@, old(stamp)@.len() as int),
        tiles_below(old(stamp)@, id as int),
    ensures
        final(stamp)@.len() == old(stamp)@.len(),
        tiles_below(final(stamp)@, id + 1),
        tiles_below(r@, old(stamp)@.len() as int),
        grows(ts@, r@),
{
    proof {
        reveal(tiles_below);
    }
    let ghost n = stamp@.len();
    let mut r: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            stamp@.len() == n,
            forall|k: int| 0 <= k < ts@.len() ==> #[trigger] ts@[k] < n,
            forall|k: int| 0 <= k < n ==> #[trigger] stamp@[k] <= id,
            forall|k: int| 0 <= k < r@.len() ==> #[trigger] r@[k] < n,
            forall|t: int| 0 <= t < n && #[trigger] stamp@[t] == id ==> has(r@, t),
            forall|k: int| 0 <= k < i ==> has(r@, #[trigger] ts@[k] as int),
        decreases ts@.len() - i,
    {
        let t = ts[i];
        if stamp[t] != id {
            let ghost r0 = r@;
            stamp.set(t, id);
            r.push(t);
            proof {
                lemma_has_push(r0, t, t as int);
                assert forall|x: int| #[trigger] has(r0, x) implies has(r@, x) by {
                    lemma_has_push(r0, t, x);
                }
                assert forall|x: int| 0 <= x < n && #[trigger] stamp@[x] == id implies has(
                    r@,
                    x,
                ) by {}
                assert forall|k: int| 0 <= k < i + 1 implies has(r@, #[trigger] ts@[k] as int) by {
                    if k < i {
                        assert(has(r0, ts@[k] as int));
                    }
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(grows);
        assert forall|t: int| #[trigger] has(ts@, t) implies has(r@, t) by {
            let k = lemma_has_at(ts@, t);
            assert(has(r@, ts@[k] as int));
        }
    }
    r
}

// ---------------------------------------------------------------- One number for equal facts
/// The term of a fact that says where it belongs: what it concludes, or its value.
// verus-lint: allow(no-new-open-spec): one field of a fact, by its form
pub open spec fn fact_term(a: MemAssert) -> Affine {
    match a {
        MemAssert::AllHold { conclusion, .. } => conclusion,
        MemAssert::Distinct { value, .. } => value,
        MemAssert::Apart { left, .. } => left.value,
        MemAssert::Stores { target, .. } => target.group,
    }
}

/// The group of a fact among `n`: the buffer of its term's first word, or the last group. Equal
/// facts are of one.
#[verifier::opaque]
pub open spec fn fact_group(a: MemAssert, n: int) -> int {
    let ws = fact_term(a).words;
    if ws.len() > 0 && ws[0].1.buffer.0 < n - 1 {
        ws[0].1.buffer.0 as int
    } else {
        n - 1
    }
}

/// `fact_group`, computed.
fn find_group(a: &AssertData, n: usize) -> (r: usize)
    requires
        n > 0,
        !(a.den() is Stores),
    ensures
        r < n,
        r == fact_group(a.den(), n as int),
{
    proof {
        reveal(fact_group);
        reveal(AssertData::den);
    }
    let t: &AffineData = match a {
        AssertData::AllHold { conclusion, .. } => conclusion,
        AssertData::Distinct { value, .. } => value,
        AssertData::Apart { left, .. } => &left.value,
        AssertData::Stores { target, .. } => &target.group,
    };
    assert(t.den() == fact_term(a.den()));
    if t.words.len() > 0 {
        assert(t.den().words[0] == (t.words@[0].0 as int, t.words@[0].1.den()));
        let b = t.words[0].1.buffer.0;
        if b < (n - 1) as u64 {
            return b as usize;
        }
    } else {
        assert(t.den().words.len() == 0);
    }
    n - 1
}

/// The different facts of a run, and by group their numbers.
struct FactNumbers<'a> {
    facts: Vec<&'a AssertData>,
    groups: NestedLists<usize>,
}

/// The facts by number.
spec fn facts_den(s: Seq<&AssertData>) -> Seq<MemAssert> {
    s.map_values(|a: &AssertData| a.den())
}

impl<'a> FactNumbers<'a> {
    /// No fact has two numbers, and each is found in its group.
    #[verifier::opaque]
    spec fn wf(self) -> bool {
        let s = facts_den(self.facts@);
        &&& self.groups@.len() > 0
        &&& forall|i: int, j: int| 0 <= i < j < s.len() ==> #[trigger] s[i] != #[trigger] s[j]
        &&& forall|i: int|
            0 <= i < s.len() ==> 0 <= fact_group(#[trigger] s[i], self.groups@.len() as int)
                < self.groups@.len() && has(
                self.groups@[fact_group(s[i], self.groups@.len() as int)],
                i,
            )
        &&& posted_below(self.groups, s.len() as int)
    }

    /// The number of fact `a`, a new one if no equal fact has any.
    fn number_of(&mut self, a: &'a AssertData, steps: &mut u64) -> (r: usize)
        requires
            old(self).wf(),
            !(a.den() is Stores),
        ensures
            final(self).wf(),
            facts_den(old(self).facts@).is_prefix_of(facts_den(final(self).facts@)),
            r < final(self).facts@.len(),
            facts_den(final(self).facts@)[r as int] == a.den(),
    {
        let ghost (s0, g0, groups) = (facts_den(self.facts@), self.groups@, self.groups);
        proof {
            reveal(FactNumbers::wf);
        }
        let g = find_group(a, self.groups.lists());
        let ghost own = g0[g as int];
        if let Some(s) = self.groups.list(g) {
            assert(tiles_below(own, s0.len() as int)) by {
                reveal(posted_below);
            }
            let mut i: usize = 0;
            while i < s.len()
                invariant
                    i <= s@.len(),
                    s@ == own,
                    tiles_below(s@, self.facts@.len() as int),
                    s0 == facts_den(self.facts@),
                    self.wf(),
                    *self == *old(self),
                    !(a.den() is Stores),
                    forall|k: int| 0 <= k < i ==> s0[#[trigger] s@[k] as int] != a.den(),
                decreases s@.len() - i,
            {
                assert(s@[i as int] < self.facts@.len()) by {
                    reveal(tiles_below);
                }
                coral_graph_ir::steps::count(steps, 1);
                let n = s[i];
                assert(s0[n as int] == self.facts@[n as int].den());
                if int_fact_eq(a, self.facts[n]) {
                    return n;
                }
                i += 1;
            }
            assert forall|j: int| 0 <= j < s0.len() implies #[trigger] s0[j] != a.den() by {
                if s0[j] == a.den() {
                    assert(has(own, j));
                    let k = lemma_has_at(own, j);
                    assert(s0[s@[k] as int] != a.den());
                }
            }
        }
        let n = self.facts.len();
        self.facts.push(a);
        let _pushed = self.groups.push(g, n);
        proof {
            let s1 = facts_den(self.facts@);
            assert(s1 =~= s0.push(a.den()));
            assert(self.groups@ == g0.update(g as int, own.push(n)));
            assert(posted_below(self.groups, s1.len() as int)) by {
                reveal(posted_below);
                reveal(tiles_below);
                assert(posted_below(groups, n as int) && tiles_below(groups@[g as int], n as int));
            }
            lemma_has_push(own, n, n as int);
            assert forall|i: int| 0 <= i < s1.len() implies 0 <= fact_group(
                #[trigger] s1[i],
                g0.len() as int,
            ) < g0.len() && has(self.groups@[fact_group(s1[i], g0.len() as int)], i) by {
                if i < n {
                    assert(s1[i] == s0[i]);
                    let h = fact_group(s0[i], g0.len() as int);
                    assert(has(g0[h], i));
                    if h == g {
                        lemma_has_push(own, n, i);
                    }
                }
            }
        }
        n
    }
}

/// `n` is in `l` and is the number of fact `a`.
spec fn is_number(l: Seq<usize>, all: Seq<MemAssert>, n: int, a: MemAssert) -> bool {
    0 <= n < all.len() && has(l, n) && all[n] == a
}

spec fn has_number(l: Seq<usize>, all: Seq<MemAssert>, a: MemAssert) -> bool {
    exists|n: int| #[trigger] is_number(l, all, n, a)
}

/// Each fact of `s` has its number in `l`.
#[verifier::opaque]
spec fn numbered(l: Seq<usize>, s: Seq<MemAssert>, all: Seq<MemAssert>) -> bool {
    forall|g: int| 0 <= g < s.len() ==> has_number(l, all, #[trigger] s[g])
}

/// It stays so when more facts get numbers.
proof fn lemma_numbered_on(l: Seq<usize>, s: Seq<MemAssert>, a: Seq<MemAssert>, b: Seq<MemAssert>)
    requires
        numbered(l, s, a),
        a.is_prefix_of(b),
    ensures
        numbered(l, s, b),
{
    reveal(numbered);
    assert forall|g: int| 0 <= g < s.len() implies has_number(l, b, #[trigger] s[g]) by {
        assert(has_number(l, a, s[g]));
        let n = choose|n: int| #[trigger] is_number(l, a, n, s[g]);
        assert(b[n] == a[n]);
        assert(is_number(l, b, n, s[g]));
    }
}

/// The numbers of the facts `s`, of which none is a `Stores`.
fn number_facts<'a>(all: &mut FactNumbers<'a>, s: &'a Vec<AssertData>, steps: &mut u64) -> (l: Vec<
    usize,
>)
    requires
        old(all).wf(),
        forall|g: int| 0 <= g < s@.len() ==> !((#[trigger] s@[g]).den() is Stores),
    ensures
        final(all).wf(),
        facts_den(old(all).facts@).is_prefix_of(facts_den(final(all).facts@)),
        numbered(l@, asserts_den(s@), facts_den(final(all).facts@)),
        tiles_below(l@, final(all).facts@.len() as int),
{
    let mut l: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    proof {
        reveal(tiles_below);
    }
    while i < s.len()
        invariant
            i <= s@.len(),
            l@.len() == i,
            all.wf(),
            facts_den(old(all).facts@).is_prefix_of(facts_den(all.facts@)),
            forall|g: int| 0 <= g < s@.len() ==> !((#[trigger] s@[g]).den() is Stores),
            forall|k: int| 0 <= k < i ==> #[trigger] l@[k] < all.facts@.len(),
            forall|k: int|
                0 <= k < i ==> facts_den(all.facts@)[#[trigger] l@[k] as int] == s@[k].den(),
        decreases s@.len() - i,
    {
        let ghost before = facts_den(all.facts@);
        assert(!(s@[i as int].den() is Stores));
        let n = all.number_of(&s[i], steps);
        proof {
            let after = facts_den(all.facts@);
            assert forall|k: int| 0 <= k < i implies after[#[trigger] l@[k] as int]
                == s@[k].den() by {
                assert(after[l@[k] as int] == before[l@[k] as int]);
            }
        }
        l.push(n);
        i += 1;
    }
    proof {
        reveal(numbered);
        reveal(tiles_below);
        let d = facts_den(all.facts@);
        assert forall|g: int| 0 <= g < asserts_den(s@).len() implies has_number(
            l@,
            d,
            #[trigger] asserts_den(s@)[g],
        ) by {
            reveal(has);
            assert(d[l@[g] as int] == s@[g].den());
            assert(has(l@, l@[g] as int));
            assert(is_number(l@, d, l@[g] as int, asserts_den(s@)[g]));
        }
    }
    l
}

// ---------------------------------------------------------------- An event as numbers
/// One event as numbers.
struct EventNumbers {
    reads: Vec<usize>,
    writes: Vec<usize>,
    leaves: Vec<usize>,
    asks: Vec<usize>,
}

/// Event `e` may be a part of a collective: it has several launches, or its one launch names a
/// communicator.
spec fn calls_together(e: EventData) -> bool {
    e.launches@.len() > 1 || (e.launches@.len() == 1 && e.launches@[0].comm is Some)
}

/// The numbers `x` say all of event `e` that `events_meet` reads: each tile of a buffer that it
/// accesses or stores into, the tile `nt` of collectives, and each fact.
#[verifier::opaque]
spec fn says_event(
    f: FrameData,
    nt: int,
    x: EventNumbers,
    e: EventData,
    all: Seq<MemAssert>,
) -> bool {
    &&& forall|b: BufferId| #[trigger]
        event_accesses(e.den(), b) ==> run_listed(f, x.reads@, b.0 as int) || run_listed(
            f,
            x.writes@,
            b.0 as int,
        )
    &&& forall|b: BufferId| #[trigger]
        event_writes_buffer(e.den(), b) ==> run_listed(f, x.writes@, b.0 as int)
    &&& calls_together(e) ==> has(x.writes@, nt)
    &&& numbered(x.leaves@, asserts_den(e.int_post@), all)
    &&& numbered(x.asks@, asserts_den(e.int_pre@), all)
}

/// The two events have a tile that one of them writes, or a fact that one leaves and the other
/// asks.
#[verifier::opaque]
spec fn share_number(x: EventNumbers, y: EventNumbers) -> bool {
    ||| exists|t: int| #[trigger] has(x.writes@, t) && has(y.reads@, t)
    ||| exists|t: int| #[trigger] has(x.writes@, t) && has(y.writes@, t)
    ||| exists|t: int| #[trigger] has(x.reads@, t) && has(y.writes@, t)
    ||| exists|t: int| #[trigger] has(x.leaves@, t) && has(y.asks@, t)
    ||| exists|t: int| #[trigger] has(x.asks@, t) && has(y.leaves@, t)
}

/// Two buffers with a tile in common, each named whole by a list: a tile is in both lists.
proof fn lemma_common_tile(f: FrameData, b: BufferId, b2: BufferId, l: Seq<usize>, l2: Seq<usize>)
    requires
        tiles_meet(f.den(), b, b2),
        run_listed(f, l, b.0 as int),
        run_listed(f, l2, b2.0 as int),
    ensures
        exists|t: int| #[trigger] has(l, t) && has(l2, t),
{
    reveal(tiles_meet);
    reveal(FrameData::den);
    reveal(run_listed);
    let (x, y) = (f.buffers@[b.0 as int], f.buffers@[b2.0 as int]);
    assert(f.den().buffers[b] == x.den() && f.den().buffers[b2] == y.den());
    let k = if x.first < y.first {
        y.first as int
    } else {
        x.first as int
    };
    assert(tile_no(f, b.0 as int, k) == tile_no(f, b2.0 as int, k));
    assert(has(l, tile_no(f, b.0 as int, k)));
    assert(has(l2, tile_no(f, b2.0 as int, k)));
}

/// One event stores where the other accesses: they share a tile that the first writes.
proof fn lemma_store_shares(
    f: FrameData,
    x: EventNumbers,
    y: EventNumbers,
    e: EventData,
    e2: EventData,
    nt: int,
    all: Seq<MemAssert>,
)
    requires
        says_event(f, nt, x, e, all),
        says_event(f, nt, y, e2, all),
        stores_where_read(f.den(), e.den(), e2.den()),
    ensures
        exists|t: int| #[trigger] has(x.writes@, t) && (has(y.reads@, t) || has(y.writes@, t)),
{
    reveal(stores_where_read);
    reveal(says_event);
    let (b, b2) = choose|b: BufferId, b2: BufferId|
        event_writes_buffer(e.den(), b) && event_accesses(e2.den(), b2) && #[trigger] tiles_meet(
            f.den(),
            b,
            b2,
        );
    if run_listed(f, y.reads@, b2.0 as int) {
        lemma_common_tile(f, b, b2, x.writes@, y.reads@);
    } else {
        lemma_common_tile(f, b, b2, x.writes@, y.writes@);
    }
}

/// One event leaves a fact that the other asks: it has one number in both.
proof fn lemma_fact_shares(
    a: AtomicEvent,
    b: AtomicEvent,
    l: Seq<usize>,
    l2: Seq<usize>,
    all: Seq<MemAssert>,
)
    requires
        hands_a_fact(a, b),
        numbered(l, a.int_post, all),
        numbered(l2, b.int_pre, all),
        forall|i: int, j: int| 0 <= i < j < all.len() ==> #[trigger] all[i] != #[trigger] all[j],
    ensures
        exists|t: int| #[trigger] has(l, t) && has(l2, t),
{
    reveal(hands_a_fact);
    reveal(numbered);
    let (g, i) = choose|g: int, i: int|
        0 <= g < a.int_post.len() && 0 <= i < b.int_pre.len() && #[trigger] a.int_post[g]
            == #[trigger] b.int_pre[i];
    assert(has_number(l, all, a.int_post[g]) && has_number(l2, all, b.int_pre[i]));
    let n = choose|n: int| #[trigger] is_number(l, all, n, a.int_post[g]);
    let m = choose|m: int| #[trigger] is_number(l2, all, m, b.int_pre[i]);
    assert(n == m) by {
        if n < m {
            assert(all[n] != all[m]);
        } else if m < n {
            assert(all[m] != all[n]);
        }
    }
}

/// Two events of several launches each, or on one communicator, may each be a part of a collective.
proof fn lemma_calls_together(e: EventData, e2: EventData)
    requires
        (e.den().launches.len() > 1 && e2.den().launches.len() > 1) || (event_comm(e.den()) is Some
            && event_comm(e.den()) == event_comm(e2.den())),
    ensures
        calls_together(e) && calls_together(e2),
{
    reveal(LaunchData::den);
    coral_plan_ir::facts::lemma_event_den(e);
    coral_plan_ir::facts::lemma_event_den(e2);
}

/// **Two events that meet share a number.**
proof fn lemma_meet_shares(
    f: FrameData,
    x: EventNumbers,
    y: EventNumbers,
    e: EventData,
    e2: EventData,
    nt: int,
    all: Seq<MemAssert>,
)
    requires
        says_event(f, nt, x, e, all),
        says_event(f, nt, y, e2, all),
        forall|i: int, j: int| 0 <= i < j < all.len() ==> #[trigger] all[i] != #[trigger] all[j],
        events_meet(f.den(), e.den(), e2.den()),
    ensures
        share_number(x, y),
{
    reveal(events_meet);
    reveal(share_number);
    coral_plan_ir::facts::lemma_event_den(e);
    coral_plan_ir::facts::lemma_event_den(e2);
    let (a, b) = (e.den(), e2.den());
    if stores_where_read(f.den(), a, b) {
        lemma_store_shares(f, x, y, e, e2, nt, all);
    } else if stores_where_read(f.den(), b, a) {
        lemma_store_shares(f, y, x, e2, e, nt, all);
        let t = choose|t: int| #[trigger]
            has(y.writes@, t) && (has(x.reads@, t) || has(x.writes@, t));
        assert(has(x.reads@, t) || has(x.writes@, t));
    } else if hands_a_fact(a, b) {
        assert(numbered(x.leaves@, a.int_post, all) && numbered(y.asks@, b.int_pre, all)) by {
            reveal(says_event);
        }
        lemma_fact_shares(a, b, x.leaves@, y.asks@, all);
    } else if hands_a_fact(b, a) {
        assert(numbered(y.leaves@, b.int_post, all) && numbered(x.asks@, a.int_pre, all)) by {
            reveal(says_event);
        }
        lemma_fact_shares(b, a, y.leaves@, x.asks@, all);
        let t = choose|t: int| #[trigger] has(y.leaves@, t) && has(x.asks@, t);
        assert(has(x.asks@, t));
    } else {
        lemma_calls_together(e, e2);
        assert(has(x.writes@, nt) && has(y.writes@, nt)) by {
            reveal(says_event);
        }
    }
}

/// No fact of an event with lists is a `Stores`.
proof fn lemma_no_stores(f: FrameData, ts: Seq<usize>, s: Seq<AssertData>)
    requires
        asserts_listed(f, ts, s),
    ensures
        forall|g: int| 0 <= g < s.len() ==> !((#[trigger] s[g]).den() is Stores),
{
    reveal(asserts_listed);
    reveal(AssertData::den);
    assert forall|g: int| 0 <= g < s.len() implies !((#[trigger] s[g]).den() is Stores) by {
        assert(assert_listed(f, ts, s[g]));
    }
}

/// Event `e` as numbers; `None` where its lists cannot be made. `id` is a stamp that no event
/// before had, and the two lists take one each.
fn number_event<'a>(
    f: &FrameData,
    t: &Tiles,
    e: &'a EventData,
    all: &mut FactNumbers<'a>,
    at: (&mut Vec<usize>, usize),
    steps: &mut u64,
) -> (r: Option<EventNumbers>)
    requires
        tiles_ok(*f, *t),
        t.nt < usize::MAX,
        old(all).wf(),
        old(at.0)@.len() == t.nt,
        tiles_below(old(at.0)@, at.1 as int),
        at.1 < usize::MAX - 1,
    ensures
        final(all).wf(),
        facts_den(old(all).facts@).is_prefix_of(facts_den(final(all).facts@)),
        final(at.0)@.len() == t.nt,
        tiles_below(final(at.0)@, at.1 + 2),
        r matches Some(x) ==> {
            &&& says_event(*f, t.nt as int, x, *e, facts_den(final(all).facts@))
            &&& tiles_below(x.reads@, t.nt + 1) && tiles_below(x.writes@, t.nt + 1)
            &&& tiles_below(x.leaves@, final(all).facts@.len() as int)
            &&& tiles_below(x.asks@, final(all).facts@.len() as int)
        },
{
    let (stamp, id) = at;
    let a = match event_lists(f, t, e, steps) {
        Some(a) => a,
        None => {
            proof {
                reveal(tiles_below);
            }
            return None;
        },
    };
    let reads = each_once(&a.reads, stamp, id);
    let mut writes = each_once(&a.writes, stamp, id + 1);
    let ghost own = writes@;
    if e.launches.len() > 1 || (e.launches.len() == 1 && e.launches[0].comm.is_some()) {
        writes.push(t.nt);
    }
    proof {
        lemma_has_push(own, t.nt, t.nt as int);
        assert(grows(a.writes@, writes@)) by {
            reveal(grows);
            assert forall|k: int| #[trigger] has(a.writes@, k) implies has(writes@, k) by {
                lemma_has_push(own, t.nt, k);
            }
        }
        assert(asserts_listed(*f, a.reads@, e.int_pre@) && asserts_listed(
            *f,
            a.reads@,
            e.int_post@,
        )) by {
            reveal(names_all);
        }
        lemma_no_stores(*f, a.reads@, e.int_pre@);
        lemma_no_stores(*f, a.reads@, e.int_post@);
        reveal(tiles_below);
    }
    let leaves = number_facts(all, &e.int_post, steps);
    let ghost mid = facts_den(all.facts@);
    let asks = number_facts(all, &e.int_pre, steps);
    let x = EventNumbers { reads, writes, leaves, asks };
    proof {
        let last = facts_den(all.facts@);
        lemma_numbered_on(x.leaves@, asserts_den(e.int_post@), mid, last);
        assert(says_event(*f, t.nt as int, x, *e, last)) by {
            reveal(says_event);
            assert forall|b: BufferId| #[trigger] event_accesses(e.den(), b) implies run_listed(
                *f,
                x.reads@,
                b.0 as int,
            ) || run_listed(*f, x.writes@, b.0 as int) by {
                lemma_access_listed(*f, a.reads@, a.writes@, *e, b);
                if run_listed(*f, a.reads@, b.0 as int) {
                    lemma_run_grows(*f, a.reads@, x.reads@, b.0 as int);
                } else {
                    lemma_run_grows(*f, a.writes@, x.writes@, b.0 as int);
                }
            }
            assert forall|b: BufferId| #[trigger]
                event_writes_buffer(e.den(), b) implies run_listed(*f, x.writes@, b.0 as int) by {
                crate::meet_tiles::lemma_written_accessed(e.den(), b);
                lemma_access_listed(*f, a.reads@, a.writes@, *e, b);
                lemma_run_grows(*f, a.writes@, x.writes@, b.0 as int);
            }
        }
        assert(mid.len() <= last.len());
        reveal(tiles_below);
    }
    Some(x)
}

// ---------------------------------------------------------------- The run
/// Event `x`, a unit and its event, is one of the plan's data.
// verus-lint: allow(no-new-open-spec): three index bounds, unfolded where the event is read
pub open spec fn in_data(d: DeploymentData, q: int, x: (usize, usize)) -> bool {
    let p = d.plans@[q];
    &&& x.0 < p.units@.len()
    &&& p.units@[x.0 as int].contract.0 < d.contracts@.len()
    &&& x.1 < d.contracts@[p.units@[x.0 as int].contract.0 as int].events@.len()
}

/// The data's event.
// verus-lint: allow(no-new-open-spec): one index read of the plan data
pub open spec fn data_event(d: DeploymentData, q: int, x: (usize, usize)) -> EventData {
    d.contracts@[d.plans@[q].units@[x.0 as int].contract.0 as int].events@[x.1 as int]
}

proof fn lemma_data_event(d: DeploymentData, q: int, x: (usize, usize))
    requires
        0 <= q < d.plans@.len(),
        in_data(d, q, x),
    ensures
        contract_of(d.den(), q as nat, x.0 as int).events[x.1 as int] == data_event(d, q, x).den(),
        d.den().plans[q].frame == d.plans@[q].frame.den(),
{
    reveal(PlanData::den);
    reveal(ContractData::den);
    let g = d.den();
    let u = d.plans@[q].units@[x.0 as int];
    assert(g.plans[q] == d.plans@[q].den());
    assert(g.plans[q].units[x.0 as int] == u.den());
    let c = ContractId(u.contract.0 as nat);
    assert(g.contracts.contains_key(c));
    assert(g.contracts[c] == d.contracts@[c.0 as int].den());
}

/// Of a run of events of plan `q`: every earlier one that `evs[b]` meets is in list `b`.
#[verifier::opaque]
pub open spec fn names_met(
    d: DeploymentData,
    q: nat,
    evs: Seq<(usize, usize)>,
    r: Ragged<usize>,
) -> bool {
    forall|a: int, b: int|
        #![trigger evs[a], evs[b]]
        0 <= a < b < evs.len() && plan_event(d.den(), q, evs[a].0 as int, evs[a].1 as int)
            && plan_event(d.den(), q, evs[b].0 as int, evs[b].1 as int) && events_meet(
            d.den().plans[q as int].frame,
            contract_of(d.den(), q, evs[a].0 as int).events[evs[a].1 as int],
            contract_of(d.den(), q, evs[b].0 as int).events[evs[b].1 as int],
        ) ==> r@[b].contains(a as usize)
}

/// Every list names only earlier events.
#[verifier::opaque]
pub open spec fn names_earlier(r: Ragged<usize>) -> bool {
    forall|b: int, k: int| 0 <= b < r@.len() && 0 <= k < r@[b].len() ==> #[trigger] r@[b][k] < b
}

/// One list more, whose events are all before it.
proof fn lemma_names_earlier_on(r: Ragged<usize>, r2: Ragged<usize>, l: Seq<usize>)
    requires
        names_earlier(r),
        r2@ == r@.push(l),
        forall|k: int| 0 <= k < l.len() ==> #[trigger] l[k] < r@.len(),
    ensures
        names_earlier(r2),
{
    reveal(names_earlier);
}

/// What a list has it keeps when it grows.
proof fn lemma_push_keeps(s: Seq<usize>, v: usize, x: usize)
    requires
        s.contains(x),
    ensures
        s.push(v).contains(x),
{
    let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
    assert(s.push(v)[k] == x);
}

/// The marked events, rising.
fn marked(row: &Vec<bool>) -> (r: Vec<usize>)
    ensures
        forall|k: int| 0 <= k < r@.len() ==> #[trigger] r@[k] < row@.len(),
        forall|a: int| 0 <= a < row@.len() && #[trigger] row@[a] ==> r@.contains(a as usize),
{
    let mut r: Vec<usize> = Vec::new();
    let mut a: usize = 0;
    while a < row.len()
        invariant
            a <= row@.len(),
            forall|k: int| 0 <= k < r@.len() ==> #[trigger] r@[k] < a,
            forall|x: int| 0 <= x < a && #[trigger] row@[x] ==> r@.contains(x as usize),
        decreases row@.len() - a,
    {
        if row[a] {
            let ghost r0 = r@;
            r.push(a);
            proof {
                assert(r@[r0.len() as int] == a);
                assert forall|x: usize| #[trigger] r0.contains(x) implies r@.contains(x) by {
                    lemma_push_keeps(r0, a, x);
                }
            }
        }
        a += 1;
    }
    r
}

/// Every list names every earlier event: the answer where a plan's lists cannot be made, and what a
/// run that has to stay in one line keeps in order.
pub fn all_earlier(n: usize) -> (r: Ragged<usize>)
    ensures
        r@.len() == n,
        names_earlier(r),
        forall|a: usize, b: int| a < b < n ==> #[trigger] r@[b].contains(a),
{
    let mut r: Ragged<usize> = Ragged::new();
    let mut b: usize = 0;
    proof {
        reveal(names_earlier);
    }
    while b < n
        invariant
            b <= n,
            r@.len() == b,
            names_earlier(r),
            forall|a: usize, c: int| a < c < b ==> #[trigger] r@[c].contains(a),
        decreases n - b,
    {
        let row = vec![true; b];
        let l = marked(&row);
        assert forall|a: usize| a < b implies #[trigger] l@.contains(a) by {
            assert(row@[a as int]);
        }
        let ghost r0 = r;
        r.push_row(l.as_slice());
        proof {
            lemma_names_earlier_on(r0, r, l@);
        }
        b += 1;
    }
    r
}

/// What the lists are made from: each event of the run as numbers.
struct RunNumbers {
    events: Vec<EventNumbers>,
    tiles: usize,
    facts: usize,
}

/// The run as numbers; `None` where an event is not of the plan, or its lists cannot be made.
fn number_run(d: &DeploymentData, q: usize, evs: &[(usize, usize)], steps: &mut u64) -> (r: Option<
    (RunNumbers, Ghost<Seq<MemAssert>>),
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some((x, all)) ==> {
            &&& x.events@.len() == evs@.len()
            &&& forall|i: int, j: int|
                0 <= i < j < all@.len() ==> #[trigger] all@[i] != #[trigger] all@[j]
            &&& forall|a: int|
                0 <= a < evs@.len() ==> in_data(*d, q as int, #[trigger] evs@[a]) && says_event(
                    d.plans@[q as int].frame,
                    x.tiles - 1,
                    x.events@[a],
                    data_event(*d, q as int, evs@[a]),
                    all@,
                )
            &&& run_below(x)
        },
{
    let p = &d.plans[q];
    let f = &p.frame;
    let t = match tile_bases(f) {
        Some((bases, nt)) => Tiles { bases, nt },
        None => return None,
    };
    if t.nt == usize::MAX || evs.len() >= usize::MAX / 2 - 1 || f.buffers.len() == usize::MAX {
        return None;
    }
    assert(tiles_ok(*f, t)) by {
        reveal(tiles_ok);
    }
    let mut stamp: Vec<usize> = vec![0; t.nt];
    let mut all = FactNumbers {
        facts: Vec::new(),
        groups: NestedLists::with_lists(f.buffers.len() + 1),
    };
    proof {
        assert(tiles_below(stamp@, 1)) by {
            reveal(tiles_below);
        }
        assert(all.wf()) by {
            reveal(FactNumbers::wf);
            reveal(posted_below);
            reveal(tiles_below);
        }
    }
    let mut events: Vec<EventNumbers> = Vec::new();
    let mut a: usize = 0;
    while a < evs.len()
        invariant
            a <= evs@.len() < usize::MAX / 2 - 1,
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            *f == p.frame,
            tiles_ok(*f, t),
            t.nt < usize::MAX,
            stamp@.len() == t.nt,
            tiles_below(stamp@, 2 * a + 1),
            all.wf(),
            events@.len() == a,
            forall|k: int|
                0 <= k < a ==> in_data(*d, q as int, #[trigger] evs@[k]) && says_event(
                    *f,
                    t.nt as int,
                    events@[k],
                    data_event(*d, q as int, evs@[k]),
                    facts_den(all.facts@),
                ),
            forall|k: int|
                0 <= k < a ==> event_below(
                    #[trigger] events@[k],
                    t.nt + 1,
                    all.facts@.len() as int,
                ),
        decreases evs@.len() - a,
    {
        let (u, j) = evs[a];
        if u >= p.units.len() {
            return None;
        }
        let c = p.units[u].contract.0;
        if c >= d.contracts.len() as u64 || j >= d.contracts[c as usize].events.len() {
            return None;
        }
        let e = &d.contracts[c as usize].events[j];
        let ghost before = facts_den(all.facts@);
        let x = match number_event(f, &t, e, &mut all, (&mut stamp, 2 * a + 1), steps) {
            Some(x) => x,
            None => return None,
        };
        proof {
            let after = facts_den(all.facts@);
            assert(before.len() <= after.len());
            assert forall|k: int| 0 <= k < a implies in_data(*d, q as int, #[trigger] evs@[k])
                && says_event(
                *f,
                t.nt as int,
                events@[k],
                data_event(*d, q as int, evs@[k]),
                after,
            ) by {
                let old_e = data_event(*d, q as int, evs@[k]);
                reveal(says_event);
                lemma_numbered_on(events@[k].leaves@, asserts_den(old_e.int_post@), before, after);
                lemma_numbered_on(events@[k].asks@, asserts_den(old_e.int_pre@), before, after);
            }
            assert forall|k: int| 0 <= k < a implies event_below(
                #[trigger] events@[k],
                t.nt + 1,
                all.facts@.len() as int,
            ) by {
                reveal(tiles_below);
            }
        }
        events.push(x);
        a += 1;
    }
    let facts = all.facts.len();
    proof {
        reveal(FactNumbers::wf);
    }
    Some((RunNumbers { events, tiles: t.nt + 1, facts }, Ghost(facts_den(all.facts@))))
}

/// Every number of an event is one of the run's: below `nt` a tile's, below `nf` a fact's.
spec fn event_below(x: EventNumbers, nt: int, nf: int) -> bool {
    &&& tiles_below(x.reads@, nt) && tiles_below(x.writes@, nt)
    &&& tiles_below(x.leaves@, nf) && tiles_below(x.asks@, nf)
}

spec fn run_below(x: RunNumbers) -> bool {
    &&& x.tiles > 0
    &&& forall|a: int|
        0 <= a < x.events@.len() ==> event_below(
            #[trigger] x.events@[a],
            x.tiles as int,
            x.facts as int,
        )
}

/// Lists of which none is there yet.
proof fn lemma_none_posted(p: NestedLists<usize>, s: Seq<EventNumbers>, c: NumberList)
    requires
        forall|t: int| 0 <= t < p@.len() ==> (#[trigger] p@[t]).len() == 0,
    ensures
        posted(p, s, c, 0),
        posted_below(p, 0),
{
    reveal(posted);
    reveal(posted_below);
    reveal(tiles_below);
}

/// Every event that stands behind a number of the list `l` is marked.
#[verifier::opaque]
spec fn all_marked(p: NestedLists<usize>, l: Seq<usize>, row: Seq<bool>) -> bool {
    forall|t: int, a: int|
        #![trigger has(l, t), has(p@[t], a)]
        has(l, t) && 0 <= t < p@.len() && has(p@[t], a) ==> 0 <= a < row.len() && row[a]
}

/// The list `c` of event `at.0` and the list `l` have number `at.1` in common, so that event is
/// marked.
proof fn lemma_marked(
    p: NestedLists<usize>,
    s: Seq<EventNumbers>,
    c: NumberList,
    n: int,
    l: Seq<usize>,
    at: (int, int),
    row: Seq<bool>,
)
    requires
        posted(p, s, c, n),
        0 <= at.0 < n,
        has(column(s[at.0], c), at.1) && has(l, at.1),
        all_marked(p, l, row),
    ensures
        0 <= at.0 < row.len() && row[at.0],
{
    let (a, t) = at;
    reveal(posted);
    reveal(all_marked);
    assert(has(p@[t], a));
    assert(has(l, t));
}

/// The events behind each number, in four lists of lists.
struct Behind {
    readers: NestedLists<usize>,
    writers: NestedLists<usize>,
    leavers: NestedLists<usize>,
    askers: NestedLists<usize>,
}

/// The first `n` events of `s` stand behind their numbers, and nobody else.
spec fn all_behind(k: Behind, s: Seq<EventNumbers>, n: int) -> bool {
    &&& posted(k.readers, s, NumberList::Reads, n) && posted_below(k.readers, n)
    &&& posted(k.writers, s, NumberList::Writes, n) && posted_below(k.writers, n)
    &&& posted(k.leavers, s, NumberList::Leaves, n) && posted_below(k.leavers, n)
    &&& posted(k.askers, s, NumberList::Asks, n) && posted_below(k.askers, n)
}

/// What is marked stays so.
spec fn marks_stay(row: Seq<bool>, row2: Seq<bool>) -> bool {
    &&& row2.len() == row.len()
    &&& forall|a: int| 0 <= a < row.len() && row[a] ==> #[trigger] row2[a]
}

/// **An earlier event with a number in common is marked**, by the one of the five questions that
/// the number is of.
proof fn lemma_row_right(
    k: Behind,
    s: Seq<EventNumbers>,
    b: int,
    rows: (Seq<bool>, Seq<bool>, Seq<bool>, Seq<bool>, Seq<bool>),
)
    requires
        0 <= b < s.len(),
        all_behind(k, s, b),
        all_marked(k.writers, s[b].reads@, rows.0),
        all_marked(k.writers, s[b].writes@, rows.1),
        all_marked(k.readers, s[b].writes@, rows.2),
        all_marked(k.leavers, s[b].asks@, rows.3),
        all_marked(k.askers, s[b].leaves@, rows.4),
        rows.0.len() == b,
        marks_stay(rows.0, rows.1) && marks_stay(rows.1, rows.2) && marks_stay(rows.2, rows.3)
            && marks_stay(rows.3, rows.4),
    ensures
        forall|a: int| 0 <= a < b && #[trigger] share_number(s[a], s[b]) ==> rows.4[a],
{
    assert forall|a: int| 0 <= a < b && #[trigger] share_number(s[a], s[b]) implies rows.4[a] by {
        reveal(share_number);
        let (x, y) = (s[a], s[b]);
        if exists|t: int| #[trigger] has(x.writes@, t) && has(y.reads@, t) {
            let t = choose|t: int| #[trigger] has(x.writes@, t) && has(y.reads@, t);
            lemma_marked(k.writers, s, NumberList::Writes, b, y.reads@, (a, t), rows.0);
        } else if exists|t: int| #[trigger] has(x.writes@, t) && has(y.writes@, t) {
            let t = choose|t: int| #[trigger] has(x.writes@, t) && has(y.writes@, t);
            lemma_marked(k.writers, s, NumberList::Writes, b, y.writes@, (a, t), rows.1);
        } else if exists|t: int| #[trigger] has(x.reads@, t) && has(y.writes@, t) {
            let t = choose|t: int| #[trigger] has(x.reads@, t) && has(y.writes@, t);
            lemma_marked(k.readers, s, NumberList::Reads, b, y.writes@, (a, t), rows.2);
        } else if exists|t: int| #[trigger] has(x.leaves@, t) && has(y.asks@, t) {
            let t = choose|t: int| #[trigger] has(x.leaves@, t) && has(y.asks@, t);
            lemma_marked(k.leavers, s, NumberList::Leaves, b, y.asks@, (a, t), rows.3);
        } else {
            let t = choose|t: int| #[trigger] has(x.asks@, t) && has(y.leaves@, t);
            lemma_marked(k.askers, s, NumberList::Asks, b, y.leaves@, (a, t), rows.4);
        }
        assert(rows.0[a] ==> rows.1[a]);
        assert(rows.1[a] ==> rows.2[a]);
        assert(rows.2[a] ==> rows.3[a]);
        assert(rows.3[a] ==> rows.4[a]);
    }
}

/// The lists of a run that is given as numbers.
fn lists_of(x: &RunNumbers, steps: &mut u64) -> (r: Ragged<usize>)
    requires
        run_below(*x),
    ensures
        r@.len() == x.events@.len(),
        names_earlier(r),
        forall|a: int, b: int|
            0 <= a < b < x.events@.len() && #[trigger] share_number(x.events@[a], x.events@[b])
                ==> r@[b].contains(a as usize),
{
    let ghost s = x.events@;
    let mut k = Behind {
        readers: NestedLists::with_lists(x.tiles),
        writers: NestedLists::with_lists(x.tiles),
        leavers: NestedLists::with_lists(x.facts),
        askers: NestedLists::with_lists(x.facts),
    };
    proof {
        lemma_none_posted(k.readers, s, NumberList::Reads);
        lemma_none_posted(k.writers, s, NumberList::Writes);
        lemma_none_posted(k.leavers, s, NumberList::Leaves);
        lemma_none_posted(k.askers, s, NumberList::Asks);
        reveal(names_earlier);
    }
    let mut r: Ragged<usize> = Ragged::new();
    let mut b: usize = 0;
    while b < x.events.len()
        invariant
            b <= x.events@.len(),
            run_below(*x),
            s == x.events@,
            k.readers@.len() == x.tiles && k.writers@.len() == x.tiles,
            k.leavers@.len() == x.facts && k.askers@.len() == x.facts,
            all_behind(k, s, b as int),
            r@.len() == b,
            names_earlier(r),
            forall|a: int, c: int|
                0 <= a < c < b && #[trigger] share_number(s[a], s[c]) ==> r@[c].contains(
                    a as usize,
                ),
        decreases x.events@.len() - b,
    {
        let e = &x.events[b];
        assert(event_below(s[b as int], x.tiles as int, x.facts as int));
        let mut row: Vec<bool> = vec![false; b];
        mark(&k.writers, &e.reads, &mut row, steps);
        let ghost r1 = row@;
        mark(&k.writers, &e.writes, &mut row, steps);
        let ghost r2 = row@;
        mark(&k.readers, &e.writes, &mut row, steps);
        let ghost r3 = row@;
        mark(&k.leavers, &e.asks, &mut row, steps);
        let ghost r4 = row@;
        mark(&k.askers, &e.leaves, &mut row, steps);
        let l = marked(&row);
        let ghost r0 = r;
        r.push_row(l.as_slice());
        proof {
            lemma_row_right(k, s, b as int, (r1, r2, r3, r4, row@));
            lemma_names_earlier_on(r0, r, l@);
        }
        post(&mut k.readers, &e.reads, b, Ghost(s), Ghost(NumberList::Reads));
        post(&mut k.writers, &e.writes, b, Ghost(s), Ghost(NumberList::Writes));
        post(&mut k.leavers, &e.leaves, b, Ghost(s), Ghost(NumberList::Leaves));
        post(&mut k.askers, &e.asks, b, Ghost(s), Ghost(NumberList::Asks));
        b += 1;
    }
    r
}

/// **Of a run of events of plan `q`, a unit and its event each: the earlier ones that each meets**,
/// rising. None that it meets is missing (`names_met`). Where an event is not of the plan, or the
/// plan's lists cannot be made, each event is given every earlier one.
pub fn meets_earlier(d: &DeploymentData, q: usize, evs: &[(usize, usize)]) -> (r: Ragged<usize>)
    requires
        q < d.plans@.len(),
    ensures
        r@.len() == evs@.len(),
        names_earlier(r),
        names_met(*d, q as nat, evs@, r),
{
    let mut steps: u64 = 0;
    let (x, all) = match number_run(d, q, evs, &mut steps) {
        Some(x) => x,
        None => {
            proof {
                reveal(names_met);
            }
            return all_earlier(evs.len());
        },
    };
    let r = lists_of(&x, &mut steps);
    proof {
        reveal(names_met);
        let (qi, g, f) = (q as int, d.den(), d.plans@[q as int].frame);
        assert forall|a: int, b: int|
            #![trigger evs@[a], evs@[b]]
            0 <= a < b < evs@.len() && plan_event(g, q as nat, evs@[a].0 as int, evs@[a].1 as int)
                && plan_event(g, q as nat, evs@[b].0 as int, evs@[b].1 as int) && events_meet(
                g.plans[qi].frame,
                contract_of(g, q as nat, evs@[a].0 as int).events[evs@[a].1 as int],
                contract_of(g, q as nat, evs@[b].0 as int).events[evs@[b].1 as int],
            ) implies r@[b].contains(a as usize) by {
            lemma_data_event(*d, qi, evs@[a]);
            lemma_data_event(*d, qi, evs@[b]);
            lemma_meet_shares(
                f,
                x.events@[a],
                x.events@[b],
                data_event(*d, qi, evs@[a]),
                data_event(*d, qi, evs@[b]),
                x.tiles - 1,
                all@,
            );
            assert(share_number(x.events@[a], x.events@[b]));
        }
    }
    r
}

} // verus!

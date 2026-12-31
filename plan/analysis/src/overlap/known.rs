//! **What is known of the points of two accesses** (`Known`), and the steps by which more becomes
//! known. The unknowns are the parameters, the coordinates of the two points and one for each index
//! word that is read; what is known is a list of rows, each 0 or more (`follows`).
//!
//! `known_in(k, hyp)`: in every world that `hyp` admits the unknowns have values of their meaning
//! that satisfy every row. Each step keeps it. So a row that cannot hold says that there is no such
//! world. Who picks the steps need prove nothing: a step that does not stand is not taken.
use crate::follows::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::kind_eq;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Worlds and unknowns
/// The memory, the arguments, and a point of either access.
pub ghost struct World {
    /// The memory.
    pub m: Mem,
    /// The arguments.
    pub args: Args,
    /// A point of the first access.
    pub p: Point,
    /// A point of the second.
    pub q: Point,
}

impl World {
    /// The point of access 0 or 1.
    // verus-lint: allow(no-new-open-spec): two cases
    pub open spec fn point(self, side: int) -> Point {
        if side == 0 {
            self.p
        } else {
            self.q
        }
    }
}

/// What an unknown stands for.
pub enum Unknown {
    /// A parameter of the plan.
    Param(u64),
    /// A coordinate of the point of access 0 or 1.
    Dim(u8, u64),
    /// The word of buffer `buffer` at the entry that the row says; the row names earlier unknowns
    /// alone.
    Word {
        /// The buffer.
        buffer: u64,
        /// The word's kind.
        kind: WordKindData,
        /// The entry, in words.
        entry: Inequality,
    },
}

/// The word of kind `kind` at entry `i` of buffer `b`, if its bytes are written.
// verus-lint: allow(no-new-open-spec): the core's `word_value` with the entry for the index term
pub open spec fn table_word(m: Mem, args: Args, b: BufferId, kind: WordKind, i: int) -> Option<
    int,
> {
    if args.base.contains_key(b) {
        match read_bytes(m, addr_plus(args.base[b], word_width(kind) * i), word_width(kind)) {
            Some(bs) => Some(decode_word(kind, bs)),
            None => None,
        }
    } else {
        None
    }
}

/// `v` is the value of parameter `p`.
// verus-lint: allow(no-new-open-spec): the meaning of one kind of unknown
pub open spec fn is_param(w: World, p: ParamId, v: int) -> bool {
    w.args.ints.contains_key(p) && v == w.args.ints[p]
}

/// `v` is coordinate `d` of point `pt`.
// verus-lint: allow(no-new-open-spec): the meaning of one kind of unknown
pub open spec fn is_dim(pt: Point, d: int, v: int) -> bool {
    d < pt.len() && v == pt[d]
}

/// `v` is entry `i` of the table in buffer `b`.
// verus-lint: allow(no-new-open-spec): the meaning of one kind of unknown
pub open spec fn is_entry(w: World, b: u64, kind: WordKindData, i: int, v: int) -> bool {
    table_word(w.m, w.args, BufferId(b as nat), kind.den(), i) == Some(v)
}

/// Unknown `u` has the value `v` in world `w`.
// verus-lint: allow(no-new-open-spec): the meaning of the three kinds
pub open spec fn stands_for(w: World, u: Unknown, at: spec_fn(int) -> int, v: int) -> bool {
    match u {
        Unknown::Param(p) => is_param(w, ParamId(p as nat), v),
        Unknown::Dim(s, d) => is_dim(w.point(s as int), d as int, v),
        Unknown::Word { buffer, kind, entry } => is_entry(w, buffer, kind, entry.value(at), v),
    }
}

/// Where the search stands. Nothing is said of it: a wrong hint costs an answer and makes none
/// wrong.
pub struct Hints {
    /// The rows that bound something and name no solved unknown.
    pub active: Vec<usize>,
    /// An unknown, the row that has it above a sum of others, and the one that has it below: solved
    /// in this order.
    pub solved: Vec<(usize, usize, usize)>,
    /// Rows up to here have been looked at.
    pub taken: usize,
    /// A row that cannot hold, if one was found.
    pub never: Option<usize>,
}

/// The unknowns so far and the rows that hold of them.
pub struct Known {
    /// The unknowns, by their numbers.
    pub us: Vec<Unknown>,
    /// The rows, each 0 or more.
    pub rows: Vec<Inequality>,
    /// For the search alone.
    pub hints: Hints,
}

/// Inequality `r` names unknowns below `n` alone.
#[verifier::opaque]
pub open spec fn row_in(r: Inequality, n: int) -> bool {
    forall|i: int| 0 <= i < r.terms@.len() ==> (#[trigger] r.terms@[i]).1 < n
}

/// Every row names unknowns that are there, and a word's entry earlier ones.
#[verifier::opaque]
pub open spec fn known_wf(us: Seq<Unknown>, rows: Seq<Inequality>) -> bool {
    &&& forall|i: int| 0 <= i < rows.len() ==> row_in(#[trigger] rows[i], us.len() as int)
    &&& forall|x: int|
        0 <= x < us.len() ==> ((#[trigger] us[x]) matches Unknown::Word { entry, .. } ==> row_in(
            entry,
            x,
        ))
}

/// The values `at` are the unknowns' in world `w`.
#[verifier::opaque]
pub open spec fn mean(us: Seq<Unknown>, w: World, at: spec_fn(int) -> int) -> bool {
    forall|x: int| 0 <= x < us.len() ==> stands_for(w, #[trigger] us[x], at, at(x))
}

/// The values `at` are the unknowns' in world `w`, and every row holds.
// verus-lint: allow(no-new-open-spec): two predicates
pub open spec fn fits(k: Known, w: World, at: spec_fn(int) -> int) -> bool {
    mean(k.us@, w, at) && rows_hold(k.rows@, at)
}

/// **In every world that `hyp` admits, the unknowns have values that satisfy every row.**
#[verifier::opaque]
pub open spec fn known_in(k: Known, hyp: spec_fn(World) -> bool) -> bool {
    &&& known_wf(k.us@, k.rows@)
    &&& forall|w: World| #[trigger]
        hyp(w) ==> exists|at: spec_fn(int) -> int| #[trigger] fits(k, w, at)
}

/// `n` has all of `k`'s unknowns and rows, at their numbers.
// verus-lint: allow(no-new-open-spec): two prefixes
pub open spec fn extends(n: Known, k: Known) -> bool {
    k.us@.is_prefix_of(n.us@) && k.rows@.is_prefix_of(n.rows@)
}

/// Inequality `r` has the value of the wanted number in every world of `k`.
#[verifier::opaque]
pub open spec fn shows(
    k: Known,
    r: Inequality,
    want: spec_fn(World, spec_fn(int) -> int) -> Option<int>,
) -> bool {
    &&& row_in(r, k.us@.len() as int)
    &&& forall|w: World, at: spec_fn(int) -> int| #[trigger]
        fits(k, w, at) ==> want(w, at) == Some(r.value(at))
}

// ---------------------------------------------------------------- Lemmas about rows
/// A row whose unknowns are below `n` has one value for values that agree below `n`.
pub proof fn lemma_row_agrees(r: Inequality, n: int, f: spec_fn(int) -> int, g: spec_fn(int) -> int)
    requires
        row_in(r, n),
        forall|x: int| 0 <= x < n ==> #[trigger] f(x) == g(x),
    ensures
        r.value(f) == r.value(g),
{
    reveal(row_in);
    lemma_terms_agree(r.terms@, n, f, g);
}

proof fn lemma_terms_agree(
    ts: Seq<(i128, usize)>,
    n: int,
    f: spec_fn(int) -> int,
    g: spec_fn(int) -> int,
)
    requires
        forall|i: int| 0 <= i < ts.len() ==> (#[trigger] ts[i]).1 < n,
        forall|x: int| 0 <= x < n ==> #[trigger] f(x) == g(x),
    ensures
        terms_value(ts, f) == terms_value(ts, g),
    decreases ts.len(),
{
    if ts.len() > 0 {
        let r = ts.drop_last();
        assert forall|i: int| 0 <= i < r.len() implies (#[trigger] r[i]).1 < n by {
            assert(ts[i].1 < n);
        }
        lemma_terms_agree(r, n, f, g);
        assert(ts[ts.len() - 1].1 < n);
        assert(f(ts.last().1 as int) == g(ts.last().1 as int));
    }
}

/// What a smaller state fits, a larger one that fits did too.
pub proof fn lemma_extends_fits(n: Known, k: Known, w: World, at: spec_fn(int) -> int)
    requires
        extends(n, k) && fits(n, w, at),
    ensures
        fits(k, w, at),
{
    reveal(rows_hold);
    reveal(mean);
    assert forall|x: int| 0 <= x < k.us@.len() implies stands_for(
        w,
        #[trigger] k.us@[x],
        at,
        at(x),
    ) by {
        assert(n.us@[x] == k.us@[x]);
    }
    assert forall|i: int| 0 <= i < k.rows@.len() implies (#[trigger] k.rows@[i]).value(at) >= 0 by {
        assert(n.rows@[i] == k.rows@[i]);
    }
}

/// The hints say nothing: a state with other hints is known as well.
pub proof fn lemma_other_hints(n: Known, k: Known, hyp: spec_fn(World) -> bool)
    requires
        known_in(k, hyp),
        n.us@ == k.us@ && n.rows@ == k.rows@,
    ensures
        known_in(n, hyp),
{
    reveal(known_in);
    assert forall|w: World| #[trigger] hyp(w) implies exists|at: spec_fn(int) -> int| #[trigger]
        fits(n, w, at) by {
        let at = choose|at: spec_fn(int) -> int| #[trigger] fits(k, w, at);
        assert(fits(n, w, at));
    }
}

/// A row within `n` unknowns is within more.
pub proof fn lemma_row_in_more(r: Inequality, n: int, m: int)
    requires
        row_in(r, n) && n <= m,
    ensures
        row_in(r, m),
{
    reveal(row_in);
    assert forall|i: int| 0 <= i < r.terms@.len() implies (#[trigger] r.terms@[i]).1 < m by {
        assert(r.terms@[i].1 < n);
    }
}

// ---------------------------------------------------------------- Steps
/// Whether every unknown of `r` is below `n`.
pub fn check_row_in(r: &Inequality, n: usize) -> (ok: bool)
    ensures
        ok ==> row_in(*r, n as int),
{
    let mut i: usize = 0;
    while i < r.terms.len()
        invariant
            i <= r.terms@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] r.terms@[j]).1 < n,
        decreases r.terms@.len() - i,
    {
        if r.terms[i].1 >= n {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(row_in);
    }
    true
}

impl Known {
    /// Nothing is known.
    pub fn new(Ghost(hyp): Ghost<spec_fn(World) -> bool>) -> (k: Known)
        ensures
            known_in(k, hyp) && k.us@.len() == 0 && k.rows@.len() == 0,
    {
        proof {
            reveal(rows_hold);
        }
        let hints = Hints { active: Vec::new(), solved: Vec::new(), taken: 0, never: None };
        let k = Known { us: Vec::new(), rows: Vec::new(), hints };
        proof {
            reveal(known_in);
            reveal(known_wf);
            reveal(mean);
            assert forall|w: World| #[trigger] hyp(w) implies exists|at: spec_fn(int) -> int|
             #[trigger]
                fits(k, w, at) by {
                assert(fits(k, w, |x: int| 0int));
            }
        }
        k
    }

    /// **A row that holds wherever the state fits is known.**
    pub fn learn(&mut self, r: Inequality, Ghost(hyp): Ghost<spec_fn(World) -> bool>)
        requires
            known_in(*old(self), hyp),
            row_in(r, old(self).us@.len() as int),
            forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*old(self), w, at) ==> r.value(at) >= 0,
        ensures
            known_in(*final(self), hyp) && extends(*final(self), *old(self)),
            final(self).us@ == old(self).us@ && final(self).rows@ == old(self).rows@.push(r),
    {
        self.rows.push(r);
        proof {
            lemma_learned(*old(self), *final(self), r, hyp);
        }
    }

    /// The row follows from the known ones by `by`: it is known.
    pub fn derive(
        &mut self,
        r: Inequality,
        by: &Factors,
        Ghost(hyp): Ghost<spec_fn(World) -> bool>,
    ) -> (ok: bool)
        requires
            known_in(*old(self), hyp),
        ensures
            known_in(*final(self), hyp) && extends(*final(self), *old(self)),
            final(self).us@ == old(self).us@,
            ok ==> final(self).rows@ == old(self).rows@.push(r),
            !ok ==> final(self).rows@ == old(self).rows@,
    {
        if !check_row_in(&r, self.us.len()) || !check_factors(&self.rows, &r, by, self.us.len()) {
            return false;
        }
        self.learn(r, Ghost(hyp));
        true
    }

    /// **A new unknown**, which has a value of its meaning in every world that the state fits.
    pub fn meet_unknown(&mut self, u: Unknown, Ghost(hyp): Ghost<spec_fn(World) -> bool>)
        requires
            known_in(*old(self), hyp),
            u matches Unknown::Word { entry, .. } ==> row_in(entry, old(self).us@.len() as int),
            forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*old(self), w, at) ==> exists|v: int| #[trigger]
                    stands_for(w, u, at, v),
        ensures
            known_in(*final(self), hyp) && extends(*final(self), *old(self)),
            final(self).us@ == old(self).us@.push(u) && final(self).rows@ == old(self).rows@,
    {
        self.us.push(u);
        proof {
            lemma_met(*old(self), *final(self), u, hyp);
        }
    }
}

/// `n` is `k` with row `r`, which holds wherever `k` fits.
proof fn lemma_learned(k: Known, n: Known, r: Inequality, hyp: spec_fn(World) -> bool)
    requires
        known_in(k, hyp),
        n.us@ == k.us@ && n.rows@ == k.rows@.push(r) && row_in(r, k.us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k, w, at) ==> r.value(at) >= 0,
    ensures
        known_in(n, hyp),
{
    reveal(rows_hold);
    reveal(known_in);
    reveal(known_wf);
    assert forall|i: int| 0 <= i < n.rows@.len() implies row_in(
        #[trigger] n.rows@[i],
        n.us@.len() as int,
    ) by {
        if i < k.rows@.len() {
            assert(n.rows@[i] == k.rows@[i]);
        }
    }
    assert forall|w: World| #[trigger] hyp(w) implies exists|at: spec_fn(int) -> int| #[trigger]
        fits(n, w, at) by {
        let at = choose|at: spec_fn(int) -> int| #[trigger] fits(k, w, at);
        assert forall|i: int| 0 <= i < n.rows@.len() implies (#[trigger] n.rows@[i]).value(at)
            >= 0 by {
            if i < k.rows@.len() {
                assert(n.rows@[i] == k.rows@[i]);
            }
        }
        assert(fits(n, w, at));
    }
}

/// `n` is `k` with unknown `u`, which has a value wherever `k` fits.
proof fn lemma_met(k: Known, n: Known, u: Unknown, hyp: spec_fn(World) -> bool)
    requires
        known_in(k, hyp),
        n.us@ == k.us@.push(u) && n.rows@ == k.rows@,
        u matches Unknown::Word { entry, .. } ==> row_in(entry, k.us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(k, w, at) ==> exists|v: int| #[trigger]
                stands_for(w, u, at, v),
    ensures
        known_in(n, hyp),
{
    let top = k.us@.len() as int;
    reveal(known_in);
    reveal(known_wf);
    assert forall|i: int| 0 <= i < n.rows@.len() implies row_in(#[trigger] n.rows@[i], top + 1) by {
        lemma_row_in_more(k.rows@[i], top, top + 1);
    }
    assert forall|x: int| 0 <= x < n.us@.len() implies ((
    #[trigger] n.us@[x]) matches Unknown::Word { entry, .. } ==> row_in(entry, x)) by {
        if x < top {
            assert(n.us@[x] == k.us@[x]);
        }
    }
    assert forall|w: World| #[trigger] hyp(w) implies exists|at: spec_fn(int) -> int| #[trigger]
        fits(n, w, at) by {
        let at = choose|at: spec_fn(int) -> int| #[trigger] fits(k, w, at);
        let v = choose|v: int| #[trigger] stands_for(w, u, at, v);
        let more = |x: int|
            if x == top {
                v
            } else {
                at(x)
            };
        lemma_one_more(k, u, w, at, v, more);
        assert(fits(n, w, more));
    }
}

/// Values for the unknowns so far and one for the next fit both.
proof fn lemma_one_more(
    k: Known,
    u: Unknown,
    w: World,
    at: spec_fn(int) -> int,
    v: int,
    more: spec_fn(int) -> int,
)
    requires
        known_wf(k.us@, k.rows@) && fits(k, w, at) && stands_for(w, u, at, v),
        u matches Unknown::Word { entry, .. } ==> row_in(entry, k.us@.len() as int),
        more(k.us@.len() as int) == v,
        forall|x: int| 0 <= x < k.us@.len() ==> #[trigger] more(x) == at(x),
    ensures
        mean(k.us@.push(u), w, more) && rows_hold(k.rows@, more),
{
    reveal(rows_hold);
    reveal(known_wf);
    reveal(mean);
    let (top, us) = (k.us@.len() as int, k.us@.push(u));
    assert forall|i: int| 0 <= i < k.rows@.len() implies (#[trigger] k.rows@[i]).value(more)
        >= 0 by {
        lemma_row_agrees(k.rows@[i], top, more, at);
        assert(k.rows@[i].value(at) >= 0);
    }
    assert forall|x: int| 0 <= x < us.len() implies stands_for(
        w,
        #[trigger] us[x],
        more,
        more(x),
    ) by {
        if x < top {
            assert(us[x] == k.us@[x]);
            assert(stands_for(w, k.us@[x], at, at(x)));
            assert(more(x) == at(x));
            if let Unknown::Word { entry, .. } = us[x] {
                lemma_row_agrees(entry, x, more, at);
            }
        } else if let Unknown::Word { entry, .. } = u {
            lemma_row_agrees(entry, top, more, at);
        }
    }
}

/// **Rows that cannot hold say that there is no such world.**
pub proof fn lemma_no_world(k: Known, hyp: spec_fn(World) -> bool, i: int)
    requires
        known_in(k, hyp),
        0 <= i < k.rows@.len(),
        k.rows@[i].terms@.len() == 0 && k.rows@[i].constant < 0,
    ensures
        forall|w: World| !#[trigger] hyp(w),
{
    reveal(rows_hold);
    reveal(known_in);
    assert forall|w: World| !#[trigger] hyp(w) by {
        if hyp(w) {
            let at = choose|at: spec_fn(int) -> int| #[trigger] fits(k, w, at);
            assert(k.rows@[i].value(at) >= 0);
        }
    }
}

} // verus!

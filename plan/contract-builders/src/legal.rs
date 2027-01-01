//! **Which numbers a plan may give a count** ([`range_of`]). A contract's launches ask facts; those
//! that are of one count alone, `n >= a` and `n <= b`, leave it a range. A start holds a plan's own
//! range against it.
//!
//! What must not be is a range too wide: a number in it at which a launch forbids to start. So the
//! promise says of every number in the range that those facts hold at it, and of every other that
//! one does not (`is_legal`). Where they leave an end open the count may be any number, if nothing
//! of the contract goes by it, and else the kernel has no range and no start takes it.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::ParamIx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, eval_linear, guards_defined, guards_hold, holds, in_box, sum_strides, sum_terms,
    sum_words, Args, Linear, Affine, Mem, MemAssert, ParamId, Point, Var,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Going by a count
/// What may go by a count: a sum that has it, and all that has such a sum.
pub(crate) trait ByCount: Sized {
    /// It has count `n` in one of its sums.
    spec fn by(&self, n: u64) -> bool;

    /// Whether it has.
    fn is_by(&self, n: u64) -> (r: bool)
        ensures
            r == self.by(n),
    ;
}

/// One of `all` goes by count `n`.
#[verifier::opaque]
pub(crate) open spec fn one_by<T: ByCount>(all: Seq<T>, n: u64) -> bool {
    exists|k: int| 0 <= k < all.len() && (#[trigger] all[k]).by(n)
}

/// Whether one does.
fn is_one_by<T: ByCount>(all: &Vec<T>, n: u64) -> (r: bool)
    ensures
        r == one_by(all@, n),
{
    proof {
        reveal(one_by);
    }
    for k in 0..all.len()
        invariant
            forall|i: int| 0 <= i < k ==> !(#[trigger] all@[i]).by(n),
    {
        if all[k].is_by(n) {
            proof {
                reveal(one_by);
                assert(all@[k as int].by(n));
            }
            return true;
        }
    }
    false
}

impl ByCount for (i64, VarData) {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.1 == VarData::Param(ParamIx(n))
    }

    fn is_by(&self, n: u64) -> bool {
        matches!(self.1, VarData::Param(p) if p.0 == n)
    }
}

/// A coordinate times a count.
impl ByCount for (u64, u64) {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.1 == n
    }

    fn is_by(&self, n: u64) -> bool {
        self.1 == n
    }
}

impl ByCount for LinearData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        one_by(self.terms@, n) || one_by(self.stride_terms@, n)
    }

    fn is_by(&self, n: u64) -> bool {
        is_one_by(&self.terms, n) || is_one_by(&self.stride_terms, n)
    }
}

/// A word, found by a count.
impl ByCount for (i64, WordData) {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.1.index.by(n)
    }

    fn is_by(&self, n: u64) -> bool {
        self.1.index.is_by(n)
    }
}

impl ByCount for AffineData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.linear.by(n) || one_by(self.words@, n)
    }

    fn is_by(&self, n: u64) -> bool {
        self.linear.is_by(n) || is_one_by(&self.words, n)
    }
}

impl ByCount for CellData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.offset.by(n)
    }

    fn is_by(&self, n: u64) -> bool {
        self.offset.is_by(n)
    }
}

impl ByCount for ViewData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        one_by(self.bounds@, n) || one_by(self.guards@, n) || one_by(self.cells@, n) || one_by(
            self.write_units@,
            n,
        ) || self.lane.by(n)
    }

    fn is_by(&self, n: u64) -> bool {
        is_one_by(&self.bounds, n) || is_one_by(&self.guards, n) || is_one_by(&self.cells, n)
            || is_one_by(&self.write_units, n) || self.lane.is_by(n)
    }
}

impl ByCount for ArgData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        match self {
            ArgData::Ptr { offset, .. } => offset.by(n),
            ArgData::Scalar { value, .. } => value.by(n),
            ArgData::Null => false,
        }
    }

    fn is_by(&self, n: u64) -> bool {
        match self {
            ArgData::Ptr { offset, .. } => offset.is_by(n),
            ArgData::Scalar { value, .. } => value.is_by(n),
            ArgData::Null => false,
        }
    }
}

impl ByCount for LaunchData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        one_by(self.grid@, n) || one_by(self.block@, n) || one_by(self.args@, n)
    }

    fn is_by(&self, n: u64) -> bool {
        is_one_by(&self.grid, n) || is_one_by(&self.block, n) || is_one_by(&self.args, n)
    }
}

impl ByCount for Option<PinData> {
    open(crate) spec fn by(&self, n: u64) -> bool {
        *self matches Some(p) && (p.count.by(n) || one_by(p.guards@, n))
    }

    fn is_by(&self, n: u64) -> bool {
        match self {
            Some(p) => p.count.is_by(n) || is_one_by(&p.guards, n),
            None => false,
        }
    }
}

impl ByCount for OperandData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        match self {
            OperandData::Carry { cont, .. } => cont.by(n),
            OperandData::Extended { init: _, body: _, count, own } => count.by(n) || own.last.by(n),
            OperandData::Input(_) | OperandData::Body(_) => false,
        }
    }

    fn is_by(&self, n: u64) -> bool {
        match self {
            OperandData::Carry { cont, .. } => cont.is_by(n),
            OperandData::Extended { init: _, body: _, count, own } => count.is_by(n)
                || own.last.is_by(n),
            OperandData::Input(_) | OperandData::Body(_) => false,
        }
    }
}

impl ByCount for TargetData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.group.by(n) || self.index.by(n) || self.element.by(n) || self.pin.by(n)
    }

    fn is_by(&self, n: u64) -> bool {
        self.group.is_by(n) || self.index.is_by(n) || self.element.is_by(n) || self.pin.is_by(n)
    }
}

impl ByCount for FamilyData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        one_by(self.bounds@, n) || one_by(self.guards@, n) || self.value.by(n)
    }

    fn is_by(&self, n: u64) -> bool {
        is_one_by(&self.bounds, n) || is_one_by(&self.guards, n) || self.value.is_by(n)
    }
}

impl ByCount for AssertData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        match self {
            AssertData::Stores { view, target } => view.by(n) || target.by(n),
            AssertData::AllHold { rank: _, bounds, guards, conclusion } => one_by(bounds@, n)
                || one_by(guards@, n) || conclusion.by(n),
            AssertData::Distinct { rank: _, bounds, guards, value } => one_by(bounds@, n) || one_by(
                guards@,
                n,
            ) || value.by(n),
            AssertData::Apart { left, right } => left.by(n) || right.by(n),
        }
    }

    fn is_by(&self, n: u64) -> bool {
        match self {
            AssertData::Stores { view, target } => view.is_by(n) || target.is_by(n),
            AssertData::AllHold { rank: _, bounds, guards, conclusion } => is_one_by(bounds, n)
                || is_one_by(guards, n) || conclusion.is_by(n),
            AssertData::Distinct { rank: _, bounds, guards, value } => is_one_by(bounds, n)
                || is_one_by(guards, n) || value.is_by(n),
            AssertData::Apart { left, right } => left.is_by(n) || right.is_by(n),
        }
    }
}

/// One of the facts `asked` is of a stored value, and goes by count `n`. The others are over
/// integers, and a plan is asked for each of them at every number that it gives the count.
#[verifier::opaque]
pub(crate) open spec fn stored_by(asked: Seq<AssertData>, n: u64) -> bool {
    exists|k: int| 0 <= k < asked.len() && (#[trigger] asked[k]) is Stores && asked[k].by(n)
}

/// Whether one is.
fn is_stored_by(asked: &Vec<AssertData>, n: u64) -> (r: bool)
    ensures
        r == stored_by(asked@, n),
{
    proof {
        reveal(stored_by);
    }
    for k in 0..asked.len()
        invariant
            forall|i: int| 0 <= i < k ==> !((#[trigger] asked@[i]) is Stores && asked@[i].by(n)),
    {
        if matches!(asked[k], AssertData::Stores { .. }) && asked[k].is_by(n) {
            proof {
                reveal(stored_by);
                assert(asked@[k as int] is Stores && asked@[k as int].by(n));
            }
            return true;
        }
    }
    false
}

impl ByCount for EventData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        one_by(self.launches@, n) || one_by(self.reads@, n) || one_by(self.writes@, n) || stored_by(
            self.int_pre@,
            n,
        ) || one_by(self.int_post@, n)
    }

    fn is_by(&self, n: u64) -> bool {
        is_one_by(&self.launches, n) || is_one_by(&self.reads, n) || is_one_by(&self.writes, n)
            || is_stored_by(&self.int_pre, n) || is_one_by(&self.int_post, n)
    }
}

impl ByCount for PortData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.view.by(n) || self.members.by(n) || one_by(self.zero@, n) || self.pin.by(n)
    }

    fn is_by(&self, n: u64) -> bool {
        self.view.is_by(n) || self.members.is_by(n) || is_one_by(&self.zero, n) || self.pin.is_by(n)
    }
}

impl ByCount for BodyNodeData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.len.by(n) || one_by(self.args@, n)
    }

    fn is_by(&self, n: u64) -> bool {
        self.len.is_by(n) || is_one_by(&self.args, n)
    }
}

impl ByCount for OutputData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.view.by(n) || self.source.by(n) || one_by(self.live@, n) || self.pin.by(n)
    }

    fn is_by(&self, n: u64) -> bool {
        self.view.is_by(n) || self.source.is_by(n) || is_one_by(&self.live, n) || self.pin.is_by(n)
    }
}

/// **Something of the contract goes by the count**: a launch is given it, a view, a number of items
/// or of members, a length or a value that goes on has it, a fact speaks of a stored value by it,
/// or a launch leaves a fact with it.
impl ByCount for ContractData {
    open(crate) spec fn by(&self, n: u64) -> bool {
        self.items.by(n) || one_by(self.events@, n) || one_by(self.inputs@, n) || one_by(
            self.body@,
            n,
        ) || one_by(self.outputs@, n)
    }

    fn is_by(&self, n: u64) -> bool {
        self.items.is_by(n) || is_one_by(&self.events, n) || is_one_by(&self.inputs, n)
            || is_one_by(&self.body, n) || is_one_by(&self.outputs, n)
    }
}

// ---------------------------------------------------------------- The facts of a count alone
/// The fact `f` is `sign * n + a >= 0`, asked once: it is of count `n` alone.
spec fn is_alone(f: AssertData, n: u64, sign: i64) -> bool {
    f matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank == 0 && bounds@.len()
        == 0 && guards@.len() == 0 && conclusion.words@.len() == 0
        && conclusion.linear.stride_terms@.len() == 0 && conclusion.linear.terms@ == seq![
        (sign, VarData::Param(ParamIx(n))),
    ]
}

/// The number `a` of such a fact.
spec fn beside(f: AssertData) -> int {
    f->AllHold_conclusion.linear.constant as int
}

/// The fact `f`, if it is `n >= a` or `n <= b`, is true of the number `v`.
spec fn keeps(f: AssertData, n: u64, v: int) -> bool {
    &&& is_alone(f, n, 1i64) ==> v + beside(f) >= 0
    &&& is_alone(f, n, -1i64) ==> beside(f) - v >= 0
}

/// The numbers `args` of a plan give count `n` as `v`.
pub(crate) open spec fn gives(args: Args, n: u64, v: int) -> bool {
    args.ints.contains_key(ParamId(n as nat)) && args.ints[ParamId(n as nat)] == v
}

/// **The fact `f`, if it is of count `n` alone, holds wherever the plan gives the count as `v`**,
/// in the words of the core.
pub closed spec fn allows(f: AssertData, n: u64, v: int) -> bool {
    is_alone(f, n, 1i64) || is_alone(f, n, -1i64) ==> forall|m: Mem, args: Args| #[trigger]
        holds(no_codecs(), m, args, IMap::empty(), f.den(), IMap::empty()) || !gives(args, n, v)
}

/// Such a fact holds just where its sum is no less than 0.
proof fn lemma_holds(f: AssertData, n: u64, sign: i64, v: int, m: Mem, args: Args)
    requires
        is_alone(f, n, sign) && gives(args, n, v),
    ensures
        holds(no_codecs(), m, args, IMap::empty(), f.den(), IMap::empty()) == (sign * v + beside(f)
            >= 0),
{
    let c = f->AllHold_conclusion;
    let at: Point = Seq::empty();
    let a = MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: c.den(),
    };
    assert(f.den() == a) by {
        reveal(AssertData::den);
        assert(linears_den(f->AllHold_bounds@) =~= Seq::<Linear>::empty());
        assert(affines_den(f->AllHold_guards@) =~= Seq::<Affine>::empty());
    }
    let l = c.linear;
    assert(eval_affine(m, args, at, c.den()) == Some(sign * v + beside(f))) by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        assert(c.den().words.len() == 0);
        assert(l.den().terms.len() == 1 && l.den().terms[0] == (
            sign as int,
            Var::Param(ParamId(n as nat)),
        ));
        assert(l.den().stride_terms.len() == 0);
    }
    let none = Seq::<Linear>::empty();
    let free = Seq::<Affine>::empty();
    assert(in_box(args, at, 0, none));
    assert(guards_defined(m, args, at, free) && guards_hold(m, args, at, free));
    reveal(holds);
    if holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()) {
        assert(in_box(args, at, a->AllHold_rank, a->AllHold_bounds));
        assert(guards_hold(m, args, at, a->AllHold_guards));
        assert(eval_affine(m, args, at, a->AllHold_conclusion) matches Some(x) && x >= 0);
    }
    if sign * v + beside(f) >= 0 {
        assert forall|pt: Point| #[trigger] in_box(args, pt, 0, none) implies guards_defined(
            m,
            args,
            pt,
            free,
        ) && (guards_hold(m, args, pt, free) ==> match eval_affine(m, args, pt, c.den()) {
            Some(x) => x >= 0,
            None => false,
        }) by {
            assert(pt =~= at);
        }
    }
}

/// So the sum says in numbers what the core says.
proof fn lemma_allows(f: AssertData, n: u64, v: int)
    ensures
        allows(f, n, v) == keeps(f, n, v),
{
    if is_alone(f, n, 1i64) || is_alone(f, n, -1i64) {
        let sign: i64 = if is_alone(f, n, 1i64) {
            1i64
        } else {
            -1i64
        };
        assert(is_alone(f, n, sign));
        assert(!(is_alone(f, n, 1i64) && is_alone(f, n, -1i64))) by {
            let t = f->AllHold_conclusion.linear.terms@;
            assert(t[0].0 == sign);
        }
        let some = Args { ints: IMap::empty().insert(ParamId(n as nat), v), base: IMap::empty() };
        let m = arbitrary::<Mem>();
        assert(gives(some, n, v));
        lemma_holds(f, n, sign, v, m, some);
        if keeps(f, n, v) {
            assert forall|m: Mem, args: Args| #[trigger]
                holds(no_codecs(), m, args, IMap::empty(), f.den(), IMap::empty()) || !gives(
                    args,
                    n,
                    v,
                ) by {
                if gives(args, n, v) {
                    lemma_holds(f, n, sign, v, m, args);
                }
            }
        }
    }
}

/// Each of the first `k` facts of `asked` allows count `n` to be `v`.
#[verifier::opaque]
pub closed spec fn all_allow(asked: Seq<AssertData>, k: int, n: u64, v: int) -> bool {
    forall|i: int| 0 <= i < k ==> allows(#[trigger] asked[i], n, v)
}

/// One fact more.
proof fn lemma_one_fact(asked: Seq<AssertData>, k: int, n: u64, v: int)
    requires
        0 <= k,
    ensures
        all_allow(asked, 0, n, v),
        all_allow(asked, k + 1, n, v) == (all_allow(asked, k, n, v) && allows(asked[k], n, v)),
{
    hide(allows);
    reveal(all_allow);
    if all_allow(asked, k, n, v) && allows(asked[k], n, v) {
        assert forall|i: int| 0 <= i < k + 1 implies allows(#[trigger] asked[i], n, v) by {
            if i < k {
            }
        }
    }
}

/// **Every launch of `c` may start with count `n` at `v`**, by the facts that are of it alone.
#[verifier::opaque]
pub closed spec fn may_be(c: ContractData, n: u64, v: int) -> bool {
    forall|e: int|
        0 <= e < c.events@.len() ==> all_allow(
            (#[trigger] c.events@[e]).int_pre@,
            c.events@[e].int_pre@.len() as int,
            n,
            v,
        )
}

/// **`r` is the legal range of count `n` in `c`**: a number is in it exactly if every launch may
/// start with it; or it is all numbers from 0 on, and nothing of the contract goes by the count.
pub closed spec fn is_legal(c: ContractData, n: u64, r: (i64, i64)) -> bool {
    ||| forall|v: int| r.0 <= v <= r.1 <==> #[trigger] may_be(c, n, v)
    ||| r == (0i64, i64::MAX) && !c.by(n)
}

/// What the facts read so far leave of a count.
#[derive(Clone, Copy)]
struct Ends {
    least: Option<i64>,
    most: Option<i64>,
}

impl Ends {
    /// They leave it the number `v`.
    #[verifier::opaque]
    spec fn take(self, v: int) -> bool {
        &&& self.least matches Some(a) ==> a <= v
        &&& self.most matches Some(b) ==> v <= b
    }

    /// And what the fact `f` leaves of that. None: its end is no number of 64 bits.
    fn with(self, f: &AssertData, n: u64) -> (r: Option<Ends>)
        ensures
            r matches Some(x) ==> forall|v: int| #[trigger]
                x.take(v) == (self.take(v) && allows(*f, n, v)),
    {
        proof {
            reveal(Ends::take);
            assert forall|v: int| #[trigger] allows(*f, n, v) == keeps(*f, n, v) by {
                lemma_allows(*f, n, v);
            }
        }
        let (rank, bounds, guards, conclusion) = match f {
            AssertData::AllHold { rank, bounds, guards, conclusion } => (
                *rank,
                bounds,
                guards,
                conclusion,
            ),
            _ => return Some(self),
        };
        let l = &conclusion.linear;
        if rank != 0 || bounds.len() != 0 || guards.len() != 0 || conclusion.words.len() != 0
            || l.stride_terms.len() != 0 || l.terms.len() != 1 {
            return Some(self);
        }
        let (sign, of) = (l.terms[0].0, &l.terms[0].1);
        let mine = matches!(of, VarData::Param(p) if p.0 == n);
        if !mine || (sign != 1 && sign != -1) {
            return Some(self);
        }
        assert(l.terms@ =~= seq![(sign, VarData::Param(ParamIx(n)))]);
        assert(is_alone(*f, n, sign));
        assert(seq![(1i64, VarData::Param(ParamIx(n)))][0].0 != seq![
            (-1i64, VarData::Param(ParamIx(n))),
        ][0].0);
        if sign == 1 {
            if l.constant == i64::MIN {
                return None;
            }
            let a = -l.constant;
            let least = match self.least {
                Some(x) if x >= a => x,
                _ => a,
            };
            Some(Ends { least: Some(least), most: self.most })
        } else {
            let b = l.constant;
            let most = match self.most {
                Some(x) if x <= b => x,
                _ => b,
            };
            Some(Ends { least: self.least, most: Some(most) })
        }
    }

    /// And what the facts `asked` of a launch leave of that.
    fn with_all(self, asked: &Vec<AssertData>, n: u64) -> (r: Option<Ends>)
        ensures
            r matches Some(x) ==> forall|v: int| #[trigger]
                x.take(v) == (self.take(v) && all_allow(asked@, asked@.len() as int, n, v)),
    {
        proof {
            assert forall|v: int| #[trigger] all_allow(asked@, 0, n, v) by {
                lemma_one_fact(asked@, 0, n, v);
            }
        }
        let mut x = self;
        for k in 0..asked.len()
            invariant
                forall|v: int| #[trigger]
                    x.take(v) == (self.take(v) && all_allow(asked@, k as int, n, v)),
        {
            let was = x;
            x = was.with(&asked[k], n)?;
            proof {
                assert forall|v: int| #[trigger]
                    x.take(v) == (self.take(v) && all_allow(asked@, k + 1, n, v)) by {
                    lemma_one_fact(asked@, k as int, n, v);
                    assert(x.take(v) == (was.take(v) && allows(asked@[k as int], n, v)));
                    assert(was.take(v) == (self.take(v) && all_allow(asked@, k as int, n, v)));
                }
            }
        }
        Some(x)
    }
}

/// What the first `k` launches of `c` allow.
#[verifier::opaque]
spec fn launches_allow(c: ContractData, k: int, n: u64, v: int) -> bool {
    forall|e: int|
        0 <= e < k ==> all_allow(
            (#[trigger] c.events@[e]).int_pre@,
            c.events@[e].int_pre@.len() as int,
            n,
            v,
        )
}

/// What all launches of `c` leave of count `n`. None: an end is no number of 64 bits.
fn ends_of(c: &ContractData, n: u64) -> (r: Option<Ends>)
    ensures
        r matches Some(x) ==> forall|v: int| #[trigger] x.take(v) == may_be(*c, n, v),
{
    let mut x = Ends { least: None, most: None };
    proof {
        reveal(launches_allow);
        reveal(Ends::take);
    }
    for k in 0..c.events.len()
        invariant
            forall|v: int| #[trigger] x.take(v) == launches_allow(*c, k as int, n, v),
    {
        let was = x;
        x = was.with_all(&c.events[k].int_pre, n)?;
        proof {
            let asked = c.events@[k as int].int_pre@;
            assert forall|v: int| #[trigger] x.take(v) == launches_allow(*c, k + 1, n, v) by {
                assert(x.take(v) == (was.take(v) && all_allow(asked, asked.len() as int, n, v)));
                assert(was.take(v) == launches_allow(*c, k as int, n, v));
                reveal(launches_allow);
            }
        }
    }
    proof {
        assert forall|v: int| #[trigger] x.take(v) == may_be(*c, n, v) by {
            assert(x.take(v) == launches_allow(*c, c.events@.len() as int, n, v));
            reveal(launches_allow);
            reveal(may_be);
        }
    }
    Some(x)
}

/// **The legal range of count `n` in `c`**, both ends. None: something goes by the count and no
/// fact bounds it at both ends, or the facts leave no number at all.
pub fn range_of(c: &ContractData, n: u64) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some(r) ==> r.0 <= r.1 && is_legal(*c, n, r),
{
    let x = ends_of(c, n)?;
    if let (Some(least), Some(most)) = (x.least, x.most) {
        if least > most {
            return None;
        }
        proof {
            reveal(Ends::take);
            assert forall|v: int| least <= v <= most <==> #[trigger] may_be(*c, n, v) by {
                assert(x.take(v) == may_be(*c, n, v));
            }
        }
        return Some((least, most));
    }
    if c.is_by(n) {
        None
    } else {
        Some((0, i64::MAX))
    }
}

} // verus!
#[cfg(test)]
#[path = "legal_tests.rs"]
mod tests;

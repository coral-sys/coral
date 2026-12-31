//! Conditions, facts and views: what a text says at each point of a box.
//!
//! A fact is an assertion of the core ([`MemAssert`]), a view one of its views; both are made here
//! at once, and nothing of the text is kept.
use crate::buffer::{Buf, NumFormat};
use crate::key::PortKey;
use crate::num::*;
use crate::num::{neg, sub};
use coral_plan_analysis::copies::{copy_affine, copy_affines, copy_fact, copy_linears};
use coral_plan_analysis::table_words::copy_linear;
use coral_plan_ir::data::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::CodecId;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// A condition: terms of which each is 0 or more, wherever each of `guards` is.
#[derive(Clone)]
pub struct Cond {
    pub(crate) guards: Vec<AffineData>,
    pub(crate) terms: Vec<AffineData>,
    pub(crate) refused: Option<WhyNot>,
}

impl Cond {
    /// What stands in front of `==>`; empty without one.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn guards(self) -> Seq<Affine> {
        affines_den(self.guards@)
    }

    /// Its terms.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn terms(self) -> Seq<Affine> {
        affines_den(self.terms@)
    }

    /// It was not refused.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn ok(self) -> bool {
        self.refused is None
    }

    /// It has no `==>`, has a value and is true at the point `pt`.
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    pub open spec fn holds(self, m: Mem, args: Args, pt: Point) -> bool {
        self.guards().len() == 0 && guards_hold(m, args, pt, self.terms())
    }

    /// Each number in it has a value at the point `pt`, so it is true or false there.
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    pub open spec fn defined(self, m: Mem, args: Args, pt: Point) -> bool {
        guards_defined(m, args, pt, self.terms())
    }
}

/// A number under a condition.
#[derive(Clone)]
pub struct NumberWhen {
    pub(crate) guards: Vec<AffineData>,
    pub(crate) value: AffineData,
    pub(crate) refused: Option<WhyNot>,
}

impl NumberWhen {
    /// The condition it stands under.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn guards(self) -> Seq<Affine> {
        affines_den(self.guards@)
    }

    /// The number.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn value(self) -> Affine {
        self.value.den()
    }

    /// It was not refused.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn ok(self) -> bool {
        self.refused is None
    }
}

/// Conditions with others before and behind them, `all[at..at + part.len()]`, hold where all do.
proof fn guards_within(m: Mem, args: Args, pt: Point, all: Seq<Affine>, part: Seq<Affine>, at: int)
    requires
        guards_hold(m, args, pt, all),
        0 <= at && at + part.len() <= all.len(),
        forall|k: int| 0 <= k < part.len() ==> #[trigger] part[k] == all[at + k],
    ensures
        guards_hold(m, args, pt, part),
{
    hide(eval_affine);
    assert forall|k: int| 0 <= k < part.len() implies match #[trigger] eval_affine(
        m,
        args,
        pt,
        part[k],
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(part[k] == all[at + k]);
        assert(eval_affine(m, args, pt, all[at + k]) is Some);
    }
}

/// Conditions one behind the other hold where all of them do.
pub(crate) proof fn guards_joined(m: Mem, args: Args, pt: Point, a: Seq<Affine>, b: Seq<Affine>)
    ensures
        guards_hold(m, args, pt, a + b) == (guards_hold(m, args, pt, a) && guards_hold(
            m,
            args,
            pt,
            b,
        )),
{
    hide(eval_affine);
    let all = a + b;
    if guards_hold(m, args, pt, all) {
        guards_within(m, args, pt, all, a, 0);
        guards_within(m, args, pt, all, b, a.len() as int);
    } else if guards_hold(m, args, pt, a) && guards_hold(m, args, pt, b) {
        assert forall|k: int| 0 <= k < all.len() implies match #[trigger] eval_affine(
            m,
            args,
            pt,
            all[k],
        ) {
            Some(g) => g >= 0,
            None => false,
        } by {
            if k < a.len() {
                assert(eval_affine(m, args, pt, a[k]) is Some);
            } else {
                assert(eval_affine(m, args, pt, b[k - a.len()]) is Some);
            }
        }
    }
}

/// Conditions one behind the other have values where all of them do.
proof fn defined_joined(m: Mem, args: Args, pt: Point, a: Seq<Affine>, b: Seq<Affine>)
    ensures
        guards_defined(m, args, pt, a + b) == (guards_defined(m, args, pt, a) && guards_defined(
            m,
            args,
            pt,
            b,
        )),
{
    let all = a + b;
    if guards_defined(m, args, pt, all) {
        assert forall|k: int| 0 <= k < a.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            a[k],
        )) is Some by {
            assert(all[k] == a[k]);
        }
        assert forall|k: int| 0 <= k < b.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            b[k],
        )) is Some by {
            assert(all[a.len() + k] == b[k]);
        }
    }
    if guards_defined(m, args, pt, a) && guards_defined(m, args, pt, b) {
        assert forall|k: int| 0 <= k < all.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            all[k],
        )) is Some by {
            if k < a.len() {
                assert(all[k] == a[k]);
            } else {
                assert(all[k] == b[k - a.len()]);
            }
        }
    }
}

impl Cond {
    /// The condition that is always true.
    pub(crate) fn nothing_asked() -> (r: Cond)
        ensures
            r.ok() && r.guards().len() == 0,
            forall|m: Mem, args: Args, pt: Point| #[trigger] r.holds(m, args, pt),
    {
        let r = Cond { guards: Vec::new(), terms: Vec::new(), refused: None };
        assert(r.terms().len() == 0);
        r
    }

    /// Why it was refused.
    pub(crate) fn why(&self) -> (r: Option<WhyNot>)
        ensures
            r is None <==> self.ok(),
    {
        self.refused
    }

    /// It is one of constants, and true.
    pub(crate) fn is_true(&self) -> (r: bool)
        ensures
            r ==> forall|m: Mem, args: Args, pt: Point| #[trigger] self.holds(m, args, pt),
    {
        if self.guards.len() > 0 {
            return false;
        }
        let mut i = 0;
        while i < self.terms.len()
            invariant
                self.guards@.len() == 0,
                i <= self.terms@.len(),
                forall|k: int, m: Mem, args: Args, pt: Point|
                    0 <= k < i ==> (#[trigger] eval_affine(
                        m,
                        args,
                        pt,
                        self.terms()[k],
                    ) matches Some(x) && x >= 0),
            decreases self.terms.len() - i,
        {
            let t = &self.terms[i];
            if t.linear.terms.len() > 0 || t.linear.stride_terms.len() > 0 || t.words.len() > 0
                || t.linear.constant < 0 {
                return false;
            }
            assert(self.terms()[i as int] == t.den());
            i += 1;
        }
        true
    }
}

/// The number `a`, as a condition that it is 0 or more.
fn one_term(a: Num) -> (r: Cond)
    ensures
        r.ok() ==> a.ok() && r.terms().len() == 1 && r.guards().len() == 0 && forall|
            m: Mem,
            args: Args,
            pt: Point,
        | #[trigger]
            r.holds(m, args, pt) == (a.says(m, args, pt) matches Some(x) && x >= 0),
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.defined(m, args, pt) == (a.says(m, args, pt) is Some),
{
    let ghost sum = a.sum();
    match a.data() {
        Ok(d) => {
            let mut terms: Vec<AffineData> = Vec::new();
            terms.push(d);
            let guards: Vec<AffineData> = Vec::new();
            let r = Cond { guards, terms, refused: None };
            proof {
                assert(r.terms() =~= seq![sum]);
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    r.holds(m, args, pt) == (a.says(m, args, pt) matches Some(x) && x >= 0) by {
                    assert(r.terms()[0] == sum);
                    if r.holds(m, args, pt) {
                        assert(eval_affine(m, args, pt, r.terms()[0]) is Some);
                    }
                }
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    r.defined(m, args, pt) == (a.says(m, args, pt) is Some) by {
                    assert(r.terms()[0] == sum);
                    if r.defined(m, args, pt) {
                        assert(eval_affine(m, args, pt, r.terms()[0]) is Some);
                    }
                }
            }
            r
        },
        Err(why) => Cond { guards: Vec::new(), terms: Vec::new(), refused: Some(why) },
    }
}

/// `a <= b`.
pub fn le<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Cond)
    ensures
        r.ok() ==> a.fine() && b.fine() && r.terms().len() > 0 && r.guards().len() == 0 && forall|
            m: Mem,
            args: Args,
            pt: Point,
        | #[trigger]
            r.holds(m, args, pt) == (a.val(m, args, pt) matches Some(x) && b.val(
                m,
                args,
                pt,
            ) matches Some(y) && x <= y),
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.defined(m, args, pt) == (a.val(m, args, pt) is Some && b.val(m, args, pt) is Some),
{
    one_term(sub(b, a))
}

/// `a < b`.
pub fn lt<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Cond)
    ensures
        r.ok() ==> a.fine() && b.fine() && r.terms().len() > 0 && r.guards().len() == 0 && forall|
            m: Mem,
            args: Args,
            pt: Point,
        | #[trigger]
            r.holds(m, args, pt) == (a.val(m, args, pt) matches Some(x) && b.val(
                m,
                args,
                pt,
            ) matches Some(y) && x < y),
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.defined(m, args, pt) == (a.val(m, args, pt) is Some && b.val(m, args, pt) is Some),
{
    one_term(sub(sub(b, a), 1i32))
}

/// `a == b`.
pub fn eq<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Cond)
    ensures
        r.ok() ==> a.fine() && b.fine() && r.terms().len() > 0 && r.guards().len() == 0 && forall|
            m: Mem,
            args: Args,
            pt: Point,
        | #[trigger]
            r.holds(m, args, pt) == (a.val(m, args, pt) matches Some(x) && b.val(
                m,
                args,
                pt,
            ) matches Some(y) && x == y),
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.defined(m, args, pt) == (a.val(m, args, pt) is Some && b.val(m, args, pt) is Some),
{
    let more = sub(a, b);
    let less = neg(more.again());
    and(one_term(more), one_term(less))
}

/// `a` and `b`, neither of them with a `==>`.
pub fn and(a: Cond, b: Cond) -> (r: Cond)
    ensures
        r.ok() ==> a.ok() && b.ok() && r.terms() == a.terms() + b.terms() && r.guards().len() == 0
            && forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.holds(m, args, pt) == (a.holds(m, args, pt) && b.holds(m, args, pt)),
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.defined(m, args, pt) == (a.defined(m, args, pt) && b.defined(m, args, pt)),
{
    let ghost (ta, tb) = (a.terms(), b.terms());
    let mut refused = first(a.refused, b.refused);
    if a.guards.len() > 0 || b.guards.len() > 0 {
        refused = first(refused, Some("a condition with `==>` stands in no other"));
    }
    let Cond { guards, mut terms, refused: _ } = a;
    let Cond { guards: _, terms: mut more, refused: _ } = b;
    terms.append(&mut more);
    let r = Cond { guards, terms, refused };
    proof {
        assert(r.terms() =~= ta + tb);
        if r.ok() {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.holds(m, args, pt) == (a.holds(m, args, pt) && b.holds(m, args, pt)) by {
                guards_joined(m, args, pt, ta, tb);
            }
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.defined(m, args, pt) == (a.defined(m, args, pt) && b.defined(m, args, pt)) by {
                defined_joined(m, args, pt, ta, tb);
            }
        }
    }
    r
}

/// What may stand behind `==>`.
pub trait UnderCond: Sized {
    /// It under a condition.
    type Out;

    /// `r` is it, under `c`.
    spec fn is_under(self, c: Cond, r: Self::Out) -> bool;

    /// `c ==> self`.
    fn under(self, c: Cond) -> (r: Self::Out)
        ensures
            self.is_under(c, r),
    ;
}

/// `c ==> x`.
pub fn implies<X: UnderCond>(c: Cond, x: X) -> (r: X::Out)
    ensures
        x.is_under(c, r),
{
    x.under(c)
}

impl UnderCond for Cond {
    type Out = Cond;

    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn is_under(self, c: Cond, r: Cond) -> bool {
        r.ok() ==> c.ok() && self.ok() && r.guards() == c.terms() && r.terms() == self.terms()
    }

    fn under(self, c: Cond) -> Cond {
        let mut refused = first(c.refused, self.refused);
        if c.guards.len() > 0 || self.guards.len() > 0 {
            refused = first(refused, Some("a condition with `==>` stands in no other"));
        }
        Cond { guards: c.terms, terms: self.terms, refused }
    }
}

impl UnderCond for Num {
    type Out = NumberWhen;

    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn is_under(self, c: Cond, r: NumberWhen) -> bool {
        r.ok() ==> c.ok() && self.ok() && r.guards() == c.terms() && r.value() == self.sum()
    }

    fn under(self, c: Cond) -> NumberWhen {
        let NumberWhen { guards: _, value, refused } = self.valued();
        let mut refused = first(c.refused, refused);
        if c.guards.len() > 0 {
            refused = first(refused, Some("a condition with `==>` stands in no other"));
        }
        NumberWhen { guards: c.terms, value, refused }
    }
}

/// What a fact may say of a number at each point: a number, or one under a condition.
pub trait IntoValued: Sized {
    /// The condition it stands under.
    spec fn under_what(self) -> Seq<Affine>;

    /// The number.
    spec fn number(self) -> Affine;

    /// It was not refused.
    spec fn fine(self) -> bool;

    /// It as a number under a condition.
    fn valued(self) -> (r: NumberWhen)
        ensures
            r.ok() ==> self.fine() && r.guards() == self.under_what() && r.value() == self.number(),
    ;
}

impl IntoValued for NumberWhen {
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn under_what(self) -> Seq<Affine> {
        self.guards()
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn number(self) -> Affine {
        self.value()
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        self.ok()
    }

    fn valued(self) -> NumberWhen {
        self
    }
}

impl IntoValued for Num {
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn under_what(self) -> Seq<Affine> {
        Seq::empty()
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn number(self) -> Affine {
        self.sum()
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        self.ok()
    }

    fn valued(self) -> NumberWhen {
        let refused = self.why();
        let guards: Vec<AffineData> = Vec::new();
        assert(affines_den(guards@) =~= Seq::empty());
        match self.data() {
            Ok(value) => NumberWhen { guards, value, refused },
            Err(_) => NumberWhen { guards, value: nothing(), refused },
        }
    }
}

/// The sum 0.
pub(crate) fn nothing() -> (r: AffineData) {
    AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    }
}

/// Facts over integers, in the order said.
#[derive(Clone)]
pub struct Facts {
    pub(crate) all: Vec<AssertData>,
    pub(crate) refused: Option<WhyNot>,
}

impl Facts {
    /// The core's assertions.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn asserts(self) -> Seq<MemAssert> {
        asserts_den(self.all@)
    }

    /// They were not refused.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn ok(self) -> bool {
        self.refused is None
    }
}

impl Facts {
    /// Why they were refused.
    pub(crate) fn why(&self) -> (r: Option<WhyNot>)
        ensures
            r is None <==> self.ok(),
    {
        self.refused
    }

    /// The same facts once more; none where one is about a stored value.
    pub(crate) fn again(&self) -> (r: Option<Vec<AssertData>>)
        ensures
            r matches Some(v) ==> asserts_den(v@) == self.asserts(),
    {
        let mut r: Vec<AssertData> = Vec::new();
        let mut i = 0;
        while i < self.all.len()
            invariant
                i <= self.all@.len(),
                r@.len() == i,
                forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == self.all@[k].den(),
            decreases self.all.len() - i,
        {
            match copy_fact(&self.all[i]) {
                Some(f) => r.push(f),
                None => return None,
            }
            i += 1;
        }
        assert(asserts_den(r@) =~= asserts_den(self.all@));
        Some(r)
    }
}

/// The assertions of the first `n` of these facts, one after the other.
// verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
pub open spec fn asserts_of(all: Seq<Facts>, n: nat) -> Seq<MemAssert>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        asserts_of(all, (n - 1) as nat) + all[n - 1].asserts()
    }
}

/// These facts, one after the other: what a part of facts gives.
pub fn facts(all: Vec<Facts>) -> (r: Facts)
    ensures
        r.ok() ==> r.asserts() == asserts_of(all@, all@.len()) && forall|i: int|
            0 <= i < all@.len() ==> (#[trigger] all@[i]).ok(),
{
    let mut out: Vec<AssertData> = Vec::new();
    let mut refused: Option<WhyNot> = None;
    let ghost given = all@;
    assert(asserts_den(out@) =~= Seq::empty());
    for f in it: all
        invariant
            it.seq() == given,
            asserts_den(out@) == asserts_of(given, it.index@ as nat),
            refused is None ==> forall|i: int| 0 <= i < it.index@ ==> (#[trigger] given[i]).ok(),
    {
        let ghost before = out@;
        let Facts { all: mut more, refused: why } = f;
        let ghost more_was = more@;
        out.append(&mut more);
        proof {
            assert(asserts_den(out@) =~= asserts_den(before) + asserts_den(more_was));
        }
        refused = first(refused, why);
    }
    Facts { all: out, refused }
}

/// What a text may write where facts stand: facts, or a condition without a coordinate.
pub trait IntoFacts: Sized {
    /// The core's assertions that it is.
    spec fn says(self) -> Seq<MemAssert>;

    /// It was not refused.
    spec fn fine(self) -> bool;

    /// It as facts.
    fn into_facts(self) -> (r: Facts)
        ensures
            r.ok() ==> self.fine() && r.asserts() == self.says(),
    ;
}

impl IntoFacts for Facts {
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn says(self) -> Seq<MemAssert> {
        self.asserts()
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        self.ok()
    }

    fn into_facts(self) -> Facts {
        self
    }
}

impl IntoFacts for Cond {
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn says(self) -> Seq<MemAssert> {
        claims_over(Seq::empty(), self.guards(), self.terms())
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        self.ok()
    }

    fn into_facts(self) -> Facts {
        let q = bounds();
        proof {
            assert(self.guards() + q.ties() =~= self.guards());
        }
        q.forall(self)
    }
}

/// At each point of the box `bounds` where `guards` hold, each of `claims` is 0 or more: an
/// assertion of the core for each claim.
// verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
pub open spec fn claims_over(bounds: Seq<Linear>, guards: Seq<Affine>, claims: Seq<Affine>) -> Seq<
    MemAssert,
> {
    claims.map_values(
        |conclusion: Affine| MemAssert::AllHold { rank: bounds.len(), bounds, guards, conclusion },
    )
}

/// A fact without a coordinate, or facts.
pub fn fact<F: IntoFacts>(f: F) -> (r: Facts)
    ensures
        r.ok() ==> f.fine() && r.asserts() == f.says(),
{
    f.into_facts()
}

/// The coordinates of a fact or a view, each below its bound.
#[derive(Clone)]
pub struct Bounds {
    pub(crate) bounds: Vec<LinearData>,
    /// What ties the coordinates of a split to the number split; it stands behind every other
    /// condition.
    pub(crate) ties: Vec<AffineData>,
    pub(crate) refused: Option<WhyNot>,
}

impl Bounds {
    /// The bound of each coordinate.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn bounds(self) -> Seq<Linear> {
        linears_den(self.bounds@)
    }

    /// What ties the coordinates of a split to the number split.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn ties(self) -> Seq<Affine> {
        affines_den(self.ties@)
    }

    /// It was not refused.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn ok(self) -> bool {
        self.refused is None
    }
}

/// A box without a coordinate.
pub fn bounds() -> (r: Bounds)
    ensures
        r.bounds() == Seq::<Linear>::empty(),
        r.ties() == Seq::<Affine>::empty(),
{
    let r = Bounds { bounds: Vec::new(), ties: Vec::new(), refused: None };
    proof {
        assert(r.bounds() =~= Seq::<Linear>::empty());
        assert(r.ties() =~= Seq::<Affine>::empty());
    }
    r
}

/// One side of [`apart`].
#[derive(Clone)]
pub struct ValuesOf {
    pub(crate) family: FamilyData,
    pub(crate) refused: Option<WhyNot>,
}

impl ValuesOf {
    /// The core's family.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn family(self) -> Family {
        self.family.den()
    }

    /// It was not refused.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn ok(self) -> bool {
        self.refused is None
    }
}

impl Bounds {
    /// A new coordinate, from 0 up to, not including, `n`.
    pub fn below<N: IntoNum>(&mut self, n: N) -> (r: Coord)
        ensures
            final(self).ok() ==> old(self).ok() && n.fine() && r.place == old(self).bounds().len()
                && final(self).ties() == old(self).ties() && exists|b: Linear|
                final(self).bounds() == #[trigger] old(self).bounds().push(b) && forall|
                    m: Mem,
                    args: Args,
                    pt: Point,
                | #[trigger]
                    n.val(m, args, pt) == eval_linear(args, pt, b),
    {
        let ghost before = self.bounds@;
        let place = self.bounds.len() as u64;
        let n_ = n.num();
        let ghost sum = n_.sum();
        match n_.data() {
            Ok(d) => {
                let AffineData { linear, words } = d;
                if words.len() > 0 {
                    self.refused = first(
                        self.refused,
                        Some("the bound of a coordinate reads no memory"),
                    );
                }
                let ghost b = linear.den();
                self.bounds.push(linear);
                proof {
                    assert(self.bounds() =~= linears_den(before).push(b));
                    assert(self.bounds() == old(self).bounds().push(b));
                    if self.ok() {
                        assert(sum.words.len() == 0 && sum.linear == b);
                        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                            n.val(m, args, pt) == eval_linear(args, pt, b) by {
                            assert(n_.says(m, args, pt) == n.val(m, args, pt));
                            assert(sum_words(m, args, pt, sum.words, 0) == Some(0int));
                        }
                    }
                }
            },
            Err(why) => {
                self.refused = first(self.refused, Some(why));
                self.bounds.push(nothing().linear);
            },
        }
        Coord { place }
    }

    /// At each point of the box the claim holds.
    pub fn forall(self, x: Cond) -> (r: Facts)
        ensures
            r.ok() ==> self.ok() && x.ok() && r.asserts() == claims_over(
                self.bounds(),
                x.guards() + self.ties(),
                x.terms(),
            ),
    {
        let ghost (under, what) = (x.guards(), x.terms());
        let Cond { mut guards, terms: claims, refused } = x;
        let refused = first(self.refused, refused);
        let mut ties = copy_affines(&self.ties);
        guards.append(&mut ties);
        proof {
            assert(affines_den(guards@) =~= under + self.ties());
        }
        let rank = self.bounds.len() as u64;
        let mut all: Vec<AssertData> = Vec::new();
        let ghost given = claims@;
        let ghost said = claims_over(self.bounds(), under + self.ties(), what);
        for conclusion in it: claims
            invariant
                it.seq() == given,
                all@.len() == it.index@,
                rank == self.bounds@.len(),
                affines_den(guards@) == under + self.ties(),
                what == affines_den(given),
                said == claims_over(self.bounds(), under + self.ties(), what),
                forall|k: int| 0 <= k < all@.len() ==> (#[trigger] all@[k]).den() == said[k],
        {
            let one = AssertData::AllHold {
                rank,
                bounds: copy_linears(&self.bounds),
                guards: copy_affines(&guards),
                conclusion,
            };
            proof {
                reveal(AssertData::den);
                assert(what[it.index@] == conclusion.den());
                assert(one.den() == said[it.index@]);
            }
            all.push(one);
        }
        let r = Facts { all, refused };
        assert(r.asserts() =~= said);
        r
    }

    /// No two points of the box have one value.
    pub fn distinct<X: IntoValued>(self, x: X) -> (r: Facts)
        ensures
            r.ok() ==> self.ok() && x.fine() && r.asserts() == seq![
                MemAssert::Distinct {
                    rank: self.bounds().len(),
                    bounds: self.bounds(),
                    guards: x.under_what() + self.ties(),
                    value: x.number(),
                },
            ],
    {
        let f = self.term(x);
        let FamilyData { rank, bounds, guards, value } = f.family;
        let mut all: Vec<AssertData> = Vec::new();
        all.push(AssertData::Distinct { rank, bounds, guards, value });
        let r = Facts { all, refused: f.refused };
        proof {
            reveal(AssertData::den);
            if r.ok() {
                assert(r.asserts() =~= seq![
                    MemAssert::Distinct {
                        rank: self.bounds().len(),
                        bounds: self.bounds(),
                        guards: x.under_what() + self.ties(),
                        value: x.number(),
                    },
                ]);
            }
        }
        r
    }

    /// The values at the points of the box.
    pub fn term<X: IntoValued>(self, x: X) -> (r: ValuesOf)
        ensures
            r.ok() ==> self.ok() && x.fine() && r.family() == (Family {
                rank: self.bounds().len(),
                bounds: self.bounds(),
                guards: x.under_what() + self.ties(),
                value: x.number(),
            }),
    {
        let v = x.valued();
        let ghost under = v.guards();
        let NumberWhen { mut guards, value, refused } = v;
        let refused = first(self.refused, refused);
        let mut ties = copy_affines(&self.ties);
        guards.append(&mut ties);
        proof {
            assert(affines_den(guards@) =~= under + self.ties());
        }
        ValuesOf {
            family: FamilyData {
                rank: self.bounds.len() as u64,
                bounds: self.bounds,
                guards,
                value,
            },
            refused,
        }
    }

    /// One element at each point: the cell `c`.
    pub fn view(self, c: CellAt) -> (r: ViewOf)
        ensures
            r.ok() ==> self.ok() && c.ok() && r.view(false) == (View {
                rank: self.bounds().len(),
                bounds: self.bounds(),
                guards: self.ties(),
                cells: seq![c.cell()],
                write_units: Seq::empty(),
                codec: c.codec(),
                lane: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
            }) && r.lives() == Seq::<Affine>::empty() && r.guards() == Seq::<Affine>::empty()
                && r.ties() == self.ties(),
            r.pins() == no_pin() && r.port_key() is None,
    {
        let CellAt { buffer, format, offset } = c;
        let refused = first(first(self.refused, buffer.absent()), offset.why());
        let ghost at = offset.sum();
        let offset = match offset.data() {
            Ok(d) => d,
            Err(_) => nothing(),
        };
        let mut cells: Vec<CellData> = Vec::new();
        cells.push(CellData { buffer: buffer.ix, offset, width: format.bits / 8 });
        let guards: Vec<AffineData> = Vec::new();
        let live: Vec<AffineData> = Vec::new();
        let r = ViewOf {
            bounds: self.bounds,
            guards,
            live,
            ties: self.ties,
            pin: None,
            members: None,
            cells,
            codec: format.codec,
            key: None,
            of: buffer,
            refused,
        };
        proof {
            assert(affines_den(guards@) + affines_den(self.ties@) =~= self.ties());
            assert(r.lives() =~= Seq::<Affine>::empty());
            assert(r.guards() =~= Seq::<Affine>::empty());
            if r.ok() {
                assert(cells_den(cells@) =~= seq![c.cell()]);
            }
        }
        r
    }
}

/// No value of `a` is one of `b`.
pub fn apart(a: ValuesOf, b: ValuesOf) -> (r: Facts)
    ensures
        r.ok() ==> a.ok() && b.ok() && r.asserts() == seq![
            MemAssert::Apart { left: a.family(), right: b.family() },
        ],
{
    let refused = first(a.refused, b.refused);
    let mut all: Vec<AssertData> = Vec::new();
    all.push(AssertData::Apart { left: a.family, right: b.family });
    let r = Facts { all, refused };
    proof {
        reveal(AssertData::den);
        assert(r.asserts() =~= seq![MemAssert::Apart { left: a.family(), right: b.family() }]);
    }
    r
}

/// The same cells once more.
fn copy_cells(a: &Vec<CellData>) -> (r: Vec<CellData>)
    ensures
        cells_den(r@) == cells_den(a@),
{
    let mut r: Vec<CellData> = Vec::new();
    let mut i = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == a@[k].den(),
        decreases a.len() - i,
    {
        let c = &a[i];
        r.push(CellData { buffer: c.buffer, offset: copy_affine(&c.offset), width: c.width });
        i += 1;
    }
    assert(cells_den(r@) =~= cells_den(a@));
    r
}

/// An element of a buffer: its first byte, and its format.
#[derive(Clone)]
pub struct CellAt {
    pub(crate) buffer: Buf,
    pub(crate) format: NumFormat,
    pub(crate) offset: Num,
}

impl CellAt {
    /// How its bytes are read.
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    pub open(crate) spec fn codec(self) -> CodecId {
        CodecId(self.format.codec as nat)
    }

    /// The core's cell.
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    pub open(crate) spec fn cell(self) -> Cell {
        Cell {
            buffer: BufferId(self.buffer.ix.0 as nat),
            offset: self.offset.sum(),
            dtype: DType { width: (self.format.bits / 8) as nat },
        }
    }

    /// It was not refused.
    // verus-lint: allow(no-new-open-spec): the meaning of a condition, a fact or a view, which a reader of a contract reads
    pub open(crate) spec fn ok(self) -> bool {
        self.offset.ok()
    }
}

/// A view: one element at each point of a box where its conditions hold.
#[derive(Clone)]
pub struct ViewOf {
    pub(crate) bounds: Vec<LinearData>,
    pub(crate) guards: Vec<AffineData>,
    pub(crate) live: Vec<AffineData>,
    /// As `ties` of [`Bounds`].
    pub(crate) ties: Vec<AffineData>,
    pub(crate) pin: Option<PinData>,
    /// How many members a port has.
    pub(crate) members: Option<Num>,
    /// The cells of an element: one, or a code and its scale.
    pub(crate) cells: Vec<CellData>,
    pub(crate) codec: u64,
    /// What the port that is shown so is called by, where its shape does not say it.
    pub(crate) key: Option<PortKey>,
    /// The buffer that it is a view of.
    pub(crate) of: Buf,
    pub(crate) refused: Option<WhyNot>,
}

impl ViewOf {
    /// The core's view, of a load or of a store. A store writes the element itself; the scale that
    /// a code has is another store's.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    // verus-lint: allow(closed-by-default-owed): one core view written out, without a quantifier: the solver has nothing to look for in it
    pub open(crate) spec fn view(self, written: bool) -> View {
        View {
            rank: linears_den(self.bounds@).len(),
            bounds: linears_den(self.bounds@),
            guards: affines_den(self.guards@) + affines_den(self.ties@),
            cells: cells_den(self.cells@),
            write_units: if written && self.cells@.len() > 0 {
                seq![self.cells@[0].den()]
            } else {
                Seq::empty()
            },
            codec: CodecId(self.codec as nat),
            lane: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
        }
    }

    /// The conditions of an item, for an output.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn lives(self) -> Seq<Affine> {
        affines_den(self.live@)
    }

    /// The coordinate that memory fixes from the item.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn pins(self) -> PinRef {
        opt_pin(self.pin)
    }

    /// Its conditions, but for what ties the coordinates of a split.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn guards(self) -> Seq<Affine> {
        affines_den(self.guards@)
    }

    /// What ties the coordinates of a split.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn ties(self) -> Seq<Affine> {
        affines_den(self.ties@)
    }

    /// It was not refused.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn ok(self) -> bool {
        self.refused is None
    }

    /// Why it was refused.
    pub(crate) fn why(&self) -> (r: Option<WhyNot>)
        ensures
            r is None <==> self.ok(),
    {
        self.refused
    }

    /// How many members a port of it has.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn count(self) -> Affine {
        match self.members {
            Some(n) => n.sum(),
            None => arbitrary(),
        }
    }

    /// How many members a port of it has; refused where nothing says it.
    pub(crate) fn member_count(&self) -> (r: Num)
        ensures
            r.ok() ==> r.sum() == self.count(),
    {
        match &self.members {
            Some(n) => n.again(),
            None => refused("nothing says how many members this port has"),
        }
    }

    /// Each row of it has `n` elements, at the last of its three coordinates.
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    pub open(crate) spec fn has_elements(self, n: usize) -> bool {
        let b = linears_den(self.bounds@);
        b.len() > 2 && b[2] == (Linear {
            constant: n as int,
            terms: Seq::empty(),
            stride_terms: Seq::empty(),
        })
    }

    /// The elements of a row, where they are a constant.
    pub(crate) fn elements(&self) -> (r: Option<usize>)
        ensures
            r matches Some(n) ==> self.has_elements(n),
    {
        if self.bounds.len() > 2 && self.bounds[2].terms.len() == 0
            && self.bounds[2].stride_terms.len() == 0 && 0 <= self.bounds[2].constant
            && self.bounds[2].constant as u128 <= usize::MAX as u128 {
            let n = self.bounds[2].constant as usize;
            proof {
                let b = self.bounds@[2].den();
                assert(b.terms =~= Seq::empty());
                assert(b.stride_terms =~= Seq::empty());
                assert(linears_den(self.bounds@)[2] == b);
            }
            Some(n)
        } else {
            None
        }
    }

    /// What a port that shows it is called by, where its shape does not say it.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn port_key(self) -> Option<PortKey> {
        self.key
    }

    /// The conditions of an item, the coordinate that memory fixes, and the key of the port.
    pub(crate) fn parts(self) -> (r: (Vec<AffineData>, Option<PinData>, Option<PortKey>))
        ensures
            affines_den(r.0@) == self.lives(),
            opt_pin(r.1) == self.pins(),
            r.2 == self.port_key(),
    {
        (self.live, self.pin, self.key)
    }

    /// The points where `c` holds, alone; as an output, the items where it holds store it.
    pub fn live(mut self, c: Cond) -> (r: ViewOf)
        ensures
            r.pins() == self.pins() && r.count() == self.count() && r.port_key() == self.port_key(),
            r.ok() ==> self.ok() && c.ok() && r.lives() == self.lives() + c.terms() && r.guards()
                == self.guards() + c.terms() && r.ties() == self.ties() && forall|w: bool|
             #[trigger]
                r.view(w) == (View { guards: r.guards() + r.ties(), ..self.view(w) }),
    {
        let ghost before = self;
        if self.guards.len() > 0 {
            self.refused = first(self.refused, Some("`live` stands in front of `where`"));
        }
        self.refused = first(self.refused, c.refused);
        if c.guards.len() > 0 {
            self.refused = first(self.refused, Some("a view's condition has no `==>`"));
        }
        let mut again = copy_affines(&c.terms);
        self.live.append(&mut again);
        let mut more = c.terms;
        self.guards.append(&mut more);
        proof {
            assert(self.lives() =~= before.lives() + c.terms());
            assert(self.guards() =~= before.guards() + c.terms());
        }
        self
    }

    /// The points where `c` holds, alone.
    pub fn only(mut self, c: Cond) -> (r: ViewOf)
        ensures
            r.pins() == self.pins() && r.count() == self.count() && r.port_key() == self.port_key(),
            r.ok() ==> self.ok() && c.ok() && r.lives() == self.lives() && r.guards()
                == self.guards() + c.terms() && r.ties() == self.ties() && forall|w: bool|
             #[trigger]
                r.view(w) == (View { guards: r.guards() + r.ties(), ..self.view(w) }),
    {
        let ghost before = self;
        self.refused = first(self.refused, c.refused);
        if c.guards.len() > 0 {
            self.refused = first(self.refused, Some("a view's condition has no `==>`"));
        }
        let mut more = c.terms;
        self.guards.append(&mut more);
        proof {
            assert(self.guards() =~= before.guards() + c.terms());
        }
        self
    }

    /// The same view once more.
    pub fn again(&self) -> (r: ViewOf)
        ensures
            r.ok() == self.ok(),
            r.lives() == self.lives(),
            r.pins() == self.pins(),
            forall|w: bool| #[trigger] r.view(w) == self.view(w),
    {
        let pin = match &self.pin {
            Some(p) => Some(
                PinData { guards: copy_affines(&p.guards), count: copy_linear(&p.count) },
            ),
            None => None,
        };
        let r = ViewOf {
            bounds: copy_linears(&self.bounds),
            guards: copy_affines(&self.guards),
            live: copy_affines(&self.live),
            ties: copy_affines(&self.ties),
            pin,
            members: match &self.members {
                Some(n) => Some(n.again()),
                None => None,
            },
            cells: copy_cells(&self.cells),
            codec: self.codec,
            key: self.key.clone(),
            of: self.of,
            refused: self.refused,
        };
        proof {
            assert(cells_den(r.cells@).len() == cells_den(self.cells@).len());
            if self.cells@.len() > 0 {
                assert(cells_den(r.cells@)[0] == cells_den(self.cells@)[0]);
                assert(r.cells@[0].den() == self.cells@[0].den());
            }
        }
        r
    }

    /// The core's view, of a load or of a store.
    pub(crate) fn data(&self, written: bool) -> (r: ViewData)
        ensures
            r.den() == self.view(written),
    {
        let cells = copy_cells(&self.cells);
        let mut write_units = copy_cells(&self.cells);
        let ghost all = write_units@;
        write_units.truncate(
            if written {
                1
            } else {
                0
            },
        );
        let mut guards = copy_affines(&self.guards);
        let mut ties = copy_affines(&self.ties);
        guards.append(&mut ties);
        proof {
            reveal(ViewData::den);
            assert(affines_den(guards@) =~= affines_den(self.guards@) + affines_den(self.ties@));
            if written && self.cells@.len() > 0 {
                assert(cells_den(all)[0] == cells_den(self.cells@)[0]);
                assert(write_units@ =~= seq![all[0]]);
            } else {
                assert(cells_den(all).len() == cells_den(self.cells@).len());
                assert(write_units@.len() == 0);
            }
            assert(cells_den(write_units@) =~= self.view(written).write_units);
        }
        let terms: Vec<(i64, VarData)> = Vec::new();
        let stride_terms: Vec<(u64, u64)> = Vec::new();
        let lane = LinearData { constant: 0, terms, stride_terms };
        proof {
            assert(lane.den().terms =~= Seq::empty());
            assert(lane.den().stride_terms =~= Seq::empty());
        }
        ViewData {
            rank: self.bounds.len() as u64,
            bounds: copy_linears(&self.bounds),
            guards,
            cells,
            write_units,
            codec: self.codec,
            lane,
        }
    }
}

} // verus!

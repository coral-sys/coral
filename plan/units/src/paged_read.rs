//! The served attention read through a block table: a token, a position and an element have one
//! point.
//!
//! The view's coordinates are (token `t`, position `j`, element, request `s`, page `p`, cached
//! position in the page `r`). A member is a position, so the last three coordinates must follow
//! from the first three; otherwise the port's element could be read from two places. Two guards say
//! that request `s` holds token `t`: `T[s] <= t < T[s+1]`, for the table `T` of each request's
//! first token. Two more say `j = pp * p + r`, for `pp` positions a page.
//!
//! - One request: the event assumes that `T` never decreases over every request the launch may
//!   have. So the tokens of an earlier request end at or before a later one starts, and no two
//!   requests hold one token. A request without tokens holds none.
//! - One page and cached position: `r < pp`, so they are the quotient and the remainder of `j`.
//!
//! `T` may start at any word of its buffer (`TableAt`): the tables of one step share an upload
//! block.
//!
//! This says nothing of whether the point exists: that every live token has a request is part of
//! coverage.
#![allow(
    clippy::manual_map,
    reason = "Verus has no specification for `map` with a closure here"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_unary_negation};
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// `c` plus a sum of coefficient times coordinate.
// verus-lint: allow(no-new-open-spec): a term, named
pub open spec fn dims_lin(c: int, ts: Seq<(int, nat)>) -> Linear {
    Linear {
        constant: c,
        terms: ts.map_values(|t: (int, nat)| (t.0, Var::Dim(DimId(t.1)))),
        stride_terms: Seq::empty(),
    }
}

/// An i32 table: its buffer, and the word of the buffer where it starts. Several tables may share
/// one buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableAt {
    /// The buffer.
    pub buf: u64,
    /// The table's first word.
    pub at: i64,
}

/// Entry `coordinate d + more` of table `b`.
// verus-lint: allow(no-new-open-spec): a word, named
pub open spec fn table(b: TableAt, more: int, d: nat) -> Word {
    Word {
        buffer: BufferId(b.buf as nat),
        index: dims_lin(b.at + more, seq![(1, d)]),
        kind: WordKind::I32,
    }
}

/// `k` times parameter `p`.
// verus-lint: allow(no-new-open-spec): one linear term, compared whole
pub open spec fn scaled_param(k: int, p: u64) -> Linear {
    Linear {
        constant: 0,
        terms: seq![(k, Var::Param(ParamId(p as nat)))],
        stride_terms: Seq::empty(),
    }
}

/// The first entry of table `b`.
// verus-lint: allow(no-new-open-spec): a word, named
pub open spec fn head_of(b: TableAt) -> Word {
    Word { buffer: BufferId(b.buf as nat), index: lin_c(b.at as int), kind: WordKind::I32 }
}

/// `c` plus parameter `p`.
// verus-lint: allow(no-new-open-spec): one linear term, compared whole
pub open spec fn param_from(c: int, p: u64) -> Linear {
    Linear {
        constant: c,
        terms: seq![(1int, Var::Param(ParamId(p as nat)))],
        stride_terms: Seq::empty(),
    }
}

/// The entry of table `b` at the value of parameter `p`.
// verus-lint: allow(no-new-open-spec): a word, named
pub open spec fn end_of(b: TableAt, p: u64) -> Word {
    Word { buffer: BufferId(b.buf as nat), index: param_from(b.at as int, p), kind: WordKind::I32 }
}

/// What the check reads off the plan.
pub ghost struct TokenStarts {
    /// The table `T`.
    pub b: TableAt,
    /// The parameter that holds the request count.
    pub s: u64,
    /// Positions a page.
    pub pp: int,
    /// Requests the fact covers.
    pub n: int,
}

impl TokenStarts {
    /// `t - T[s]` and `T[s+1] - 1 - t`: request `s` holds token `t`.
    // verus-lint: allow(no-new-open-spec): two guards, named
    pub open spec fn request_holds_token(self) -> Seq<Affine> {
        seq![
            Affine { linear: dims_lin(0, seq![(1, 0)]), words: seq![(-1int, table(self.b, 0, 3))] },
            Affine {
                linear: dims_lin(-1, seq![(-1, 0)]),
                words: seq![(1int, table(self.b, 1, 3))],
            },
        ]
    }

    /// `j - pp * p - r` and `pp * p + r - j`.
    // verus-lint: allow(no-new-open-spec): two guards, named
    pub open spec fn splits(self) -> Seq<Affine> {
        seq![
            Affine {
                linear: dims_lin(0, seq![(1, 1), (-self.pp, 4), (-1, 5)]),
                words: Seq::empty(),
            },
            Affine {
                linear: dims_lin(0, seq![(-1, 1), (self.pp, 4), (1, 5)]),
                words: Seq::empty(),
            },
        ]
    }

    /// `T[x+1] - T[x] >= 0` for every `x < n`.
    // verus-lint: allow(no-new-open-spec): a fact, named
    pub open spec fn grows(self) -> MemAssert {
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![lin_c(self.n)],
            guards: Seq::empty(),
            conclusion: Affine {
                linear: lin_c(0),
                words: seq![(1int, table(self.b, 1, 0)), (-1int, table(self.b, 0, 0))],
            },
        }
    }

    /// The bounds of the request and of the cached position in the page, and the guards that fix
    /// request, page and cached position.
    #[verifier::opaque]
    pub open spec fn shape(self, v: View) -> bool {
        &&& v.rank == 6 && v.bounds.len() == 6 && v.guards.len() == 5
        &&& v.bounds[3] == (Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(self.s as nat)))],
            stride_terms: Seq::empty(),
        })
        &&& v.bounds[5] == lin_c(self.pp)
        &&& v.guards[0] == self.request_holds_token()[0] && v.guards[1]
            == self.request_holds_token()[1]
        &&& v.guards[3] == self.splits()[0] && v.guards[4] == self.splits()[1]
    }

    /// The view has the shape, and a fact covers every request the launch may have.
    // verus-lint: allow(no-new-open-spec): the statement callers match on
    pub open spec fn ok(self, v: View, pre: Seq<AssertData>, ps: Seq<Ivl>) -> bool {
        self.shape(v) && has_fact(pre, self.grows()) && self.s < ps.len() && ps[self.s as int].1
            <= self.n
    }
}

/// Two points of the view with one token, one position and one element are one point: the core's
/// `ports_single`, for one view.
#[verifier::opaque]
pub open spec fn one_point(m: Mem, args: Args, v: View) -> bool {
    forall|x: Point, y: Point|
        #![trigger point_ok(m, args, v, x), point_ok(m, args, v, y)]
        point_ok(m, args, v, x) && point_ok(m, args, v, y) && same_element(x, y) ==> x == y
}

/// Entry `x` of table `b`.
#[verifier::opaque]
pub open spec fn entry(m: Mem, args: Args, b: TableAt, x: int) -> Option<int> {
    word_value(
        m,
        args,
        Seq::empty(),
        Word { buffer: BufferId(b.buf as nat), index: lin_c(b.at + x), kind: WordKind::I32 },
    )
}

// ---------------------------------------------------------------- Terms at a point
pub proof fn lemma_dims_one(args: Args, pt: Point, c: int, k: int, d: nat)
    requires
        d < pt.len(),
    ensures
        eval_linear(args, pt, dims_lin(c, seq![(k, d)])) == Some(c + k * pt[d as int]),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(dims_lin(c, seq![(k, d)]).terms[0] == (k, Var::Dim(DimId(d))));
}

pub(crate) proof fn lemma_dims_split(args: Args, pt: Point, a: int, b: int, c: int)
    requires
        pt.len() == 6,
    ensures
        eval_linear(args, pt, dims_lin(0, seq![(a, 1), (b, 4), (c, 5)])) == Some(
            a * pt[1] + b * pt[4] + c * pt[5],
        ),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 4);
    reveal_with_fuel(sum_strides, 1);
    let ts = dims_lin(0, seq![(a, 1nat), (b, 4nat), (c, 5nat)]).terms;
    assert(ts[0] == (a, Var::Dim(DimId(1))) && ts[1] == (b, Var::Dim(DimId(4))) && ts[2] == (
        c,
        Var::Dim(DimId(5)),
    ));
}

/// The word is the table's entry.
pub proof fn lemma_table_at(m: Mem, args: Args, pt: Point, b: TableAt, more: int, d: nat)
    requires
        d < pt.len(),
    ensures
        word_value(m, args, pt, table(b, more, d)) == entry(m, args, b, pt[d as int] + more),
{
    reveal(entry);
    lemma_dims_one(args, pt, b.at + more, 1, d);
    lemma_const_at(args, Seq::empty(), b.at + (pt[d as int] + more));
}

/// A guard of the list, by its value.
pub proof fn lemma_guard_at(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, k: int)
    requires
        guards_hold(m, args, pt, gs),
        0 <= k < gs.len(),
    ensures
        eval_affine(m, args, pt, gs[k]) matches Some(x) && x >= 0,
{
    reveal(guards_hold);
}

// ---------------------------------------------------------------- One request
/// `c + k * t + kw * word`.
pub proof fn lemma_token_guard(m: Mem, args: Args, pt: Point, c: int, k: int, kw: int, w: Word)
    requires
        pt.len() > 0,
    ensures
        eval_affine(m, args, pt, Affine { linear: dims_lin(c, seq![(k, 0)]), words: seq![(kw, w)] })
            == match word_value(m, args, pt, w) {
            Some(x) => Some(c + k * pt[0] + kw * x),
            None => None::<int>,
        },
{
    lemma_dims_one(args, pt, c, k, 0);
    reveal_with_fuel(sum_words, 2);
    assert(seq![(kw, w)][0] == (kw, w));
}

/// The tokens of a point's request hold its token.
pub proof fn lemma_holds_token(m: Mem, args: Args, r: TokenStarts, v: View, pt: Point)
    requires
        r.shape(v),
        point_ok(m, args, v, pt),
    ensures
        pt.len() == 6,
        entry(m, args, r.b, pt[3]) matches Some(a) && a <= pt[0],
        entry(m, args, r.b, pt[3] + 1) matches Some(z) && pt[0] < z,
{
    // Hidden: 749,525 with it, 816,018 without (dearest of four seeds).
    hide(eval_affine);
    hide(word_value);
    reveal(TokenStarts::shape);
    assert(pt.len() == 6) by {
        reveal(in_box);
    }
    lemma_guard_at(m, args, pt, v.guards, 0);
    lemma_guard_at(m, args, pt, v.guards, 1);
    lemma_token_guard(m, args, pt, 0, 1, -1, table(r.b, 0, 3));
    lemma_token_guard(m, args, pt, -1, -1, 1, table(r.b, 1, 3));
    lemma_table_at(m, args, pt, r.b, 0, 3);
    lemma_table_at(m, args, pt, r.b, 1, 3);
}

/// `a - b` for two words.
proof fn lemma_word_gap(m: Mem, args: Args, pt: Point, a: Word, b: Word)
    ensures
        eval_affine(m, args, pt, Affine { linear: lin_c(0), words: seq![(1int, a), (-1int, b)] })
            == match (word_value(m, args, pt, a), word_value(m, args, pt, b)) {
            (Some(x), Some(y)) => Some(x - y),
            _ => None::<int>,
        },
{
    hide(word_value);
    lemma_const_at(args, pt, 0);
    reveal_with_fuel(sum_words, 3);
    let ws = seq![(1int, a), (-1int, b)];
    assert(ws[0] == (1int, a) && ws[1] == (-1int, b));
}

/// The fact at one request.
proof fn lemma_grows_at(m: Mem, args: Args, r: TokenStarts, x: int)
    requires
        fact_holds(m, args, r.grows()),
        0 <= x < r.n,
    ensures
        eval_affine(
            m,
            args,
            seq![x],
            Affine {
                linear: lin_c(0),
                words: seq![(1int, table(r.b, 1, 0)), (-1int, table(r.b, 0, 0))],
            },
        ) matches Some(y) && y >= 0,
{
    let pt = seq![x];
    let c = Affine {
        linear: lin_c(0),
        words: seq![(1int, table(r.b, 1, 0)), (-1int, table(r.b, 0, 0))],
    };
    assert(in_box(args, pt, 1, seq![lin_c(r.n)])) by {
        lemma_const_at(args, pt, r.n);
        reveal(in_box);
    }
    assert(guards_hold(m, args, pt, Seq::empty())) by {
        reveal(guards_hold);
    }
    lemma_all_hold(m, args, r.grows(), pt);
}

/// `T[x] <= T[x+1]`.
pub(crate) proof fn lemma_next_start(m: Mem, args: Args, r: TokenStarts, x: int)
    requires
        fact_holds(m, args, r.grows()),
        0 <= x < r.n,
    ensures
        entry(m, args, r.b, x) is Some,
        entry(m, args, r.b, x + 1) is Some,
        entry(m, args, r.b, x)->Some_0 <= entry(m, args, r.b, x + 1)->Some_0,
{
    lemma_grows_at(m, args, r, x);
    lemma_word_gap(m, args, seq![x], table(r.b, 1, 0), table(r.b, 0, 0));
    lemma_table_at(m, args, seq![x], r.b, 0, 0);
    lemma_table_at(m, args, seq![x], r.b, 1, 0);
}

/// `T[x] <= T[y]` for `x < y`.
pub(crate) proof fn lemma_later_start(m: Mem, args: Args, r: TokenStarts, x: int, y: int)
    requires
        fact_holds(m, args, r.grows()),
        0 <= x < y <= r.n,
    ensures
        entry(m, args, r.b, x) is Some,
        entry(m, args, r.b, y) is Some,
        entry(m, args, r.b, x)->Some_0 <= entry(m, args, r.b, y)->Some_0,
    decreases y - x,
{
    hide(fact_holds);
    lemma_next_start(m, args, r, y - 1);
    if x < y - 1 {
        lemma_later_start(m, args, r, x, y - 1);
    }
}

// ---------------------------------------------------------------- One page and cached position
/// `k` times a parameter.
pub proof fn lemma_param_at(args: Args, pt: Point, k: int, s: nat)
    requires
        args.ints.contains_key(ParamId(s)),
    ensures
        eval_linear(
            args,
            pt,
            Linear {
                constant: 0,
                terms: seq![(k, Var::Param(ParamId(s)))],
                stride_terms: Seq::empty(),
            },
        ) == Some(k * args.ints[ParamId(s)]),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(seq![(k, Var::Param(ParamId(s)))][0] == (k, Var::Param(ParamId(s))));
}

/// The request is one of the launch's, and the cached position in the page is below the page's
/// size.
pub proof fn lemma_box_at(args: Args, r: TokenStarts, v: View, pt: Point)
    requires
        r.shape(v),
        in_box(args, pt, v.rank, v.bounds),
        args.ints.contains_key(ParamId(r.s as nat)),
    ensures
        pt.len() == 6,
        0 <= pt[3] < args.ints[ParamId(r.s as nat)],
        0 <= pt[5] < r.pp,
{
    reveal(TokenStarts::shape);
    lemma_param_at(args, pt, 1, r.s as nat);
    lemma_const_at(args, pt, r.pp);
    assert(eval_linear(args, pt, v.bounds[5]) == Some(r.pp));
    reveal(in_box);
}

/// A term without words is its linear part.
pub proof fn lemma_no_words(m: Mem, args: Args, pt: Point, l: Linear)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: Seq::empty() }) == eval_linear(
            args,
            pt,
            l,
        ),
{
    reveal_with_fuel(sum_words, 1);
}

/// `a * j + b * p + c * r`, for a guard without words that holds.
proof fn lemma_split_guard(
    m: Mem,
    args: Args,
    pt: Point,
    gs: Seq<Affine>,
    g: int,
    k: (int, int, int),
)
    requires
        guards_hold(m, args, pt, gs),
        pt.len() == 6,
        0 <= g < gs.len(),
        gs[g] == (Affine {
            linear: dims_lin(0, seq![(k.0, 1), (k.1, 4), (k.2, 5)]),
            words: Seq::empty(),
        }),
    ensures
        k.0 * pt[1] + k.1 * pt[4] + k.2 * pt[5] >= 0,
{
    hide(eval_affine);
    hide(eval_linear);
    lemma_guard_at(m, args, pt, gs, g);
    lemma_dims_split(args, pt, k.0, k.1, k.2);
    lemma_no_words(m, args, pt, gs[g].linear);
}

/// What the two guards of the split say.
proof fn lemma_split_at(m: Mem, args: Args, r: TokenStarts, v: View, pt: Point)
    requires
        r.shape(v),
        guards_hold(m, args, pt, v.guards),
        pt.len() == 6,
    ensures
        pt[1] + (-r.pp) * pt[4] - pt[5] >= 0,
        r.pp * pt[4] + pt[5] - pt[1] >= 0,
{
    assert(v.guards.len() == 5 && v.guards[3] == r.splits()[0] && v.guards[4] == r.splits()[1]) by {
        reveal(TokenStarts::shape);
    }
    lemma_split_guard(m, args, pt, v.guards, 3, (1, -r.pp, -1));
    lemma_split_guard(m, args, pt, v.guards, 4, (-1, r.pp, 1));
}

/// The page and the cached position are the text position's quotient and remainder.
pub(crate) proof fn lemma_digits_at(m: Mem, args: Args, r: TokenStarts, v: View, pt: Point)
    requires
        r.shape(v),
        guards_hold(m, args, pt, v.guards),
        pt.len() == 6,
        0 <= pt[5] < r.pp,
    ensures
        pt[4] == pt[1] / r.pp,
        pt[5] == pt[1] % r.pp,
{
    lemma_split_at(m, args, r, v, pt);
    lemma_mul_unary_negation(r.pp, pt[4]);
    lemma_mul_is_commutative(r.pp, pt[4]);
    lemma_fundamental_div_mod_converse(pt[1], r.pp, pt[4], pt[5]);
}

// ---------------------------------------------------------------- Executable
/// The view does not have the read's six coordinates, or the request or the cached position in the
/// page has another bound.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_BOUNDS: &'static str =
    "a paged read's bounds are not the token, position, element, request, page and cached position in the page";

/// The first two guards do not say that the request holds the token.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_REQUEST: &'static str = "a paged read's token is not tied to one request";

/// The last two guards do not split the position into page and cached position.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_SPLIT: &'static str =
    "a paged read's page and cached position are not tied to the position";

/// No entry fact says that the query starts never decrease, over every request the launch may have.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_STARTS: &'static str =
    "no fact says that the query starts never decrease over every request";

/// The term is `c + k * coordinate d`.
pub fn dim_term_is(l: &LinearData, c: i64, k: i64, d: u64) -> (r: bool)
    ensures
        r ==> l.den() == dims_lin(c as int, seq![(k as int, d as nat)]),
{
    if l.constant != c || l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != k {
        return false;
    }
    let r = matches!(l.terms[0].1, VarData::Dim(x) if x == d);
    proof {
        if r {
            assert(l.den().terms =~= dims_lin(c as int, seq![(k as int, d as nat)]).terms);
            assert(l.den().stride_terms =~= Seq::empty());
        }
    }
    r
}

/// The word is `table(b, more, d)`.
pub fn table_is(w: &WordData, b: TableAt, more: i64, d: u64) -> (r: bool)
    ensures
        r ==> w.den() == table(b, more as int, d as nat),
        r ==> b.at + more <= i64::MAX,
{
    match b.at.checked_add(more) {
        Some(c) => w.buffer.0 == b.buf && matches!(w.kind, WordKindData::I32) && dim_term_is(
            &w.index,
            c,
            1,
            d,
        ),
        None => false,
    }
}

/// The guard is `c + k * t + kw * T[s + more]`.
pub(crate) fn token_guard_is(a: &AffineData, k: i64, c: i64, b: TableAt, more: i64) -> (r: bool)
    requires
        k == 1 || k == -1,
    ensures
        r ==> a.den() == (Affine {
            linear: dims_lin(c as int, seq![(k as int, 0)]),
            words: seq![(-(k as int), table(b, more as int, 3))],
        }),
        r ==> b.at + more <= i64::MAX,
{
    if a.words.len() != 1 || a.words[0].0 != -k || !table_is(&a.words[0].1, b, more, 3)
        || !dim_term_is(&a.linear, c, k, 0) {
        return false;
    }
    assert(a.den().words =~= seq![(-(k as int), table(b, more as int, 3))]);
    true
}

/// The guard is `k * (j - pp * p - r)`.
pub(crate) fn split_is(a: &AffineData, k: i64, pp: i64) -> (r: bool)
    requires
        k == 1 || k == -1,
        pp > 0,
    ensures
        r ==> a.den() == (Affine {
            linear: dims_lin(
                0,
                seq![
                    (k as int, 1),
                    (
                        if k == 1 {
                            -pp as int
                        } else {
                            pp as int
                        },
                        4,
                    ),
                    (-(k as int), 5),
                ],
            ),
            words: Seq::empty(),
        }),
{
    let l = &a.linear;
    if !a.words.is_empty() || l.constant != 0 || l.terms.len() != 3 || !l.stride_terms.is_empty() {
        return false;
    }
    let kp = if k == 1 {
        -pp
    } else {
        pp
    };
    if l.terms[0].0 != k || l.terms[1].0 != kp || l.terms[2].0 != -k {
        return false;
    }
    let r = matches!(l.terms[0].1, VarData::Dim(1)) && matches!(l.terms[1].1, VarData::Dim(4))
        && matches!(l.terms[2].1, VarData::Dim(5));
    proof {
        if r {
            assert(l.den().terms =~= dims_lin(
                0,
                seq![(k as int, 1), (kp as int, 4), (-(k as int), 5)],
            ).terms);
            assert(l.den().stride_terms =~= Seq::empty());
            assert(a.den().words =~= Seq::empty());
        }
    }
    r
}

/// The fact is `TokenStarts::grows` for table `b`; returns the requests it covers.
fn grows_is(a: &AssertData, b: TableAt) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> forall|s: u64, pp: int|
            a.den() == #[trigger] (TokenStarts { b, s, pp, n: n as int }).grows(),
{
    proof {
        reveal(AssertData::den);
    }
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion: c } => {
            if *rank != 1 || bounds.len() != 1 || !guards.is_empty() || c.words.len() != 2 {
                return None;
            }
            let n = bounds[0].constant;
            if !check_is_constant_linear(&bounds[0], n as i128) || !check_is_constant_linear(
                &c.linear,
                0,
            ) || c.words[0].0 != 1 || c.words[1].0 != -1 {
                return None;
            }
            if !table_is(&c.words[0].1, b, 1, 0) || !table_is(&c.words[1].1, b, 0, 0) {
                return None;
            }
            proof {
                assert(linears_den(bounds@) =~= seq![lin_c(n as int)]);
                assert(affines_den(guards@) =~= Seq::empty());
                assert(c.den().words =~= seq![(1int, table(b, 1, 0)), (-1int, table(b, 0, 0))]);
            }
            Some(n)
        },
        _ => None,
    }
}

/// Some fact says that the starts in table `b` (a buffer and its first word) never decrease over at
/// least `most` requests.
pub(crate) fn find_starts_rise_fact(
    pre: &Vec<AssertData>,
    b: TableAt,
    most: i64,
    steps: &mut u64,
) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> most <= n && forall|s: u64, pp: int|
            has_fact(pre@, #[trigger] (TokenStarts { b, s, pp, n: n as int }).grows()),
{
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if let Some(n) = grows_is(&pre[i], b) {
            let enough = most <= n;
            if enough {
                proof {
                    reveal(has_fact);
                }
                assert forall|s: u64, pp: int|
                    has_fact(pre@, #[trigger] (TokenStarts { b, s, pp, n: n as int }).grows()) by {
                    assert(pre@[i as int].den() == (TokenStarts { b, s, pp, n: n as int }).grows());
                }
                return Some(n);
            }
        }
        i += 1;
    }
    None
}

/// The parameter the term is.
pub fn param_of(l: &LinearData) -> (r: Option<u64>)
    ensures
        r matches Some(s) ==> l.den() == (Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(s as nat)))],
            stride_terms: Seq::empty(),
        }),
{
    if l.constant != 0 || l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != 1 {
        return None;
    }
    match l.terms[0].1 {
        VarData::Param(p) => {
            proof {
                assert(l.den().terms =~= seq![(1int, Var::Param(ParamId(p.0 as nat)))]);
                assert(l.den().stride_terms =~= Seq::empty());
            }
            Some(p.0)
        },
        _ => None,
    }
}

/// The request count's parameter and the positions a page, off the bounds.
pub(crate) fn read_box_bounds(v: &ViewData) -> (res: Option<(u64, i64)>)
    ensures
        res matches Some((s, pp)) ==> pp > 0 && v.rank == 6 && v.bounds@.len() == 6
            && v.bounds@[5].den() == lin_c(pp as int) && v.bounds@[3].den() == (Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(s as nat)))],
            stride_terms: Seq::empty(),
        }),
{
    if v.rank != 6 || v.bounds.len() != 6 {
        return None;
    }
    let pp = v.bounds[5].constant;
    if pp <= 0 || !check_is_constant_linear(&v.bounds[5], pp as i128) {
        return None;
    }
    match param_of(&v.bounds[3]) {
        Some(s) => Some((s, pp)),
        None => None,
    }
}

/// The table of query starts, off the first two guards.
pub(crate) fn read_request_guards(gs: &Vec<AffineData>) -> (res: Option<TableAt>)
    ensures
        res matches Some(b) ==> gs@.len() >= 2 && forall|r: TokenStarts|
            r.b == b ==> gs@[0].den() == (#[trigger] r.request_holds_token())[0] && gs@[1].den()
                == r.request_holds_token()[1],
        res matches Some(b) ==> b.at < i64::MAX,
{
    if gs.len() < 2 || gs[0].words.len() != 1 {
        return None;
    }
    let first = &gs[0].words[0].1;
    let b = TableAt { buf: first.buffer.0, at: first.index.constant };
    if token_guard_is(&gs[0], 1, 0, b, 0) && token_guard_is(&gs[1], -1, -1, b, 1) {
        Some(b)
    } else {
        None
    }
}

/// The shape, from what the readers found in the data.
pub(crate) proof fn lemma_shape(v: ViewData, r: TokenStarts)
    requires
        v.rank == 6 && v.bounds@.len() == 6 && v.guards@.len() == 5,
        v.bounds@[3].den() == (Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(r.s as nat)))],
            stride_terms: Seq::empty(),
        }),
        v.bounds@[5].den() == lin_c(r.pp),
        v.guards@[0].den() == r.request_holds_token()[0] && v.guards@[1].den()
            == r.request_holds_token()[1],
        v.guards@[3].den() == r.splits()[0] && v.guards@[4].den() == r.splits()[1],
    ensures
        r.shape(v.den()),
{
    reveal(TokenStarts::shape);
    reveal(ViewData::den);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_spec::model::value::WordKindData;

    const STARTS: u64 = 3;
    const LENGTHS: u64 = 2;
    /// The served 1-GPU class: 16 positions a page, 131,072 positions, up to 4 requests.
    const PER_PAGE: i64 = 16;
    const LONGEST: i64 = 131_072;
    const REQUESTS: i64 = 4;

    fn lin(constant: i64, terms: Vec<(i64, u64)>) -> LinearData {
        LinearData {
            constant,
            terms: terms
                .into_iter()
                .map(|(k, d)| (k, VarData::Dim(d)))
                .collect(),
            stride_terms: vec![],
        }
    }

    fn param(p: u64) -> LinearData {
        LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(p)))],
            stride_terms: vec![],
        }
    }

    fn at(buffer: u64, more: i64, d: u64) -> WordData {
        WordData {
            buffer: BufferIx(buffer),
            index: lin(more, vec![(1, d)]),
            kind: WordKindData::I32,
        }
    }

    fn term(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
        AffineData { linear, words }
    }

    fn view() -> ViewData {
        ViewData {
            rank: 6,
            bounds: vec![
                param(0),
                lin(LONGEST, vec![]),
                lin(1024, vec![]),
                param(1),
                lin(LONGEST / PER_PAGE, vec![]),
                lin(PER_PAGE, vec![]),
            ],
            guards: vec![
                term(lin(0, vec![(1, 0)]), vec![(-1, at(STARTS, 0, 3))]),
                term(lin(-1, vec![(-1, 0)]), vec![(1, at(STARTS, 1, 3))]),
                term(
                    lin(0, vec![(1, 0), (-1, 1)]),
                    vec![(1, at(LENGTHS, 0, 3)), (-1, at(STARTS, 1, 3))],
                ),
                term(lin(0, vec![(1, 1), (-PER_PAGE, 4), (-1, 5)]), vec![]),
                term(lin(0, vec![(-1, 1), (PER_PAGE, 4), (1, 5)]), vec![]),
            ],
            cells: vec![],
            write_units: vec![],
            codec: 0,
            lane: lin(0, vec![]),
        }
    }

    fn grows(table: u64, requests: i64) -> AssertData {
        AssertData::AllHold {
            rank: 1,
            bounds: vec![lin(requests, vec![])],
            guards: vec![],
            conclusion: term(
                lin(0, vec![]),
                vec![(1, at(table, 1, 0)), (-1, at(table, 0, 0))],
            ),
        }
    }

    /// What `read_check` reads of a view's request, page and cached position, in its order.
    fn check_read_single(
        v: &ViewData,
        pre: &Vec<AssertData>,
        ps: &Vec<Ivl>,
        steps: &mut u64,
    ) -> Result<(), &'static str> {
        let (s, pp) = read_box_bounds(v).ok_or(READ_BOUNDS)?;
        let requests = ps.get(s as usize).ok_or(READ_BOUNDS)?.1;
        let b = read_request_guards(&v.guards).ok_or(READ_REQUEST)?;
        if !split_is(&v.guards[3], 1, pp) || !split_is(&v.guards[4], -1, pp) {
            return Err(READ_SPLIT);
        }
        find_starts_rise_fact(pre, b, requests, steps)
            .map(|_| ())
            .ok_or(READ_STARTS)
    }

    fn check(v: &ViewData, pre: Vec<AssertData>) -> Result<(), &'static str> {
        check_read_single(v, &pre, &vec![(1, 12), (1, REQUESTS)], &mut 0)
    }

    fn changed(change: impl Fn(&mut ViewData)) -> Result<(), &'static str> {
        let mut v = view();
        change(&mut v);
        check(&v, vec![grows(STARTS, REQUESTS)])
    }

    #[test]
    fn the_served_read_passes() {
        assert_eq!(check(&view(), vec![grows(STARTS, REQUESTS)]), Ok(()));
        // The fact may cover more requests than the launch has, and stand after others.
        assert_eq!(
            check(
                &view(),
                vec![grows(LENGTHS, REQUESTS), grows(STARTS, REQUESTS + 1)]
            ),
            Ok(())
        );
    }

    #[test]
    fn a_wrong_read_is_refused_by_name() {
        assert_eq!(changed(|v| v.rank = 5), Err(READ_BOUNDS));
        // A page with room for one more cached position than the split says: position 16 is cached
        // position 16 of page 0 and cached position 0 of page 1.
        assert_eq!(changed(|v| v.bounds[5].constant += 1), Err(READ_SPLIT));
        assert_eq!(
            changed(|v| v.bounds[3] = lin(REQUESTS, vec![])),
            Err(READ_BOUNDS)
        );
        assert_eq!(changed(|v| v.bounds[3] = param(2)), Err(READ_BOUNDS));
        // A request may end one token late, or its start is not asked: two requests hold one token.
        assert_eq!(
            changed(|v| v.guards[1].linear.constant = 0),
            Err(READ_REQUEST)
        );
        assert_eq!(
            changed(|v| v.guards[0] = term(lin(0, vec![]), vec![])),
            Err(READ_REQUEST)
        );
        // The two guards read different tables.
        assert_eq!(
            changed(|v| v.guards[1].words[0].1.buffer = BufferIx(LENGTHS)),
            Err(READ_REQUEST)
        );
        // Only one half of the split.
        assert_eq!(
            changed(|v| v.guards[4] = term(lin(0, vec![]), vec![])),
            Err(READ_SPLIT)
        );
    }

    #[test]
    fn a_read_without_growing_starts_is_refused() {
        assert_eq!(check(&view(), vec![]), Err(READ_STARTS));
        assert_eq!(
            check(&view(), vec![grows(LENGTHS, REQUESTS)]),
            Err(READ_STARTS)
        );
        // One request more than the fact covers.
        assert_eq!(
            check(&view(), vec![grows(STARTS, REQUESTS - 1)]),
            Err(READ_STARTS)
        );
    }

    /// The words that load the starts, moved `by` words on.
    fn move_starts(a: &mut AffineData, by: i64) {
        for (_, w) in a.words.iter_mut().filter(|(_, w)| w.buffer.0 == STARTS) {
            w.index.constant += by;
        }
    }

    #[test]
    fn the_starts_may_lie_inside_a_buffer() {
        let moved = |guards: [i64; 2], fact: i64| {
            let mut v = view();
            for (g, by) in guards.into_iter().enumerate() {
                move_starts(&mut v.guards[g], by);
            }
            let mut f = grows(STARTS, REQUESTS);
            if let AssertData::AllHold { conclusion, .. } = &mut f {
                move_starts(conclusion, fact);
            }
            check(&v, vec![f])
        };
        for c in [1, 192, i64::MAX - 1] {
            assert_eq!(moved([c, c], c), Ok(()), "starts at word {c}");
        }
        // The fact speaks of a table one word further on or before, and the two guards of two
        // tables.
        assert_eq!(moved([192, 192], 193), Err(READ_STARTS));
        assert_eq!(moved([192, 192], 191), Err(READ_STARTS));
        assert_eq!(moved([192, 193], 192), Err(READ_REQUEST));
    }

    #[test]
    fn the_cost_is_linear_in_the_facts() {
        let cost = |n: usize| {
            let mut pre: Vec<AssertData> = (0..n).map(|_| grows(LENGTHS, REQUESTS)).collect();
            pre.push(grows(STARTS, REQUESTS));
            let mut steps = 0;
            assert_eq!(
                check_read_single(&view(), &pre, &vec![(1, 12), (1, REQUESTS)], &mut steps),
                Ok(())
            );
            steps
        };
        assert_eq!(cost(1000) - cost(100), 10 * (cost(100) - cost(10)));
    }
}

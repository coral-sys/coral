//! **What `kv_rows` says of the pool rows of a step in memory**, and the words with which that and
//! `slots_of` are said (`contract-parts/src/paged.rs`). Here the text stands as the attribute
//! writes it, a function for each fact, and each promise says when the facts hold: **exactly when**
//! the plain sentence about the words read is true.
use crate::boxes::*;
use crate::buffer::*;
use crate::contract::Builder;
use crate::num::*;
use crate::num::{add, mul, sub};
use coral_plan_ir::data::*;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::{CodecEnv, Env};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Words, numbers, facts
/// Word `i` of the buffer `x`; none where the memory has nothing there.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn word_in(x: Buf, m: Mem, args: Args, i: int) -> Option<int> {
    word_at(m, args, x.ix, x.format.word->Some_0, Some(i))
}

/// The plan gives the number `n`.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn is_known(n: LiveCount, args: Args) -> bool {
    args.ints.contains_key(ParamId(n.param.0 as nat))
}

/// The number that the plan gives for `n`.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn count(n: LiveCount, args: Args) -> int {
    args.ints[ParamId(n.param.0 as nat)]
}

/// All that the core asks a fact with: the memory and the numbers of the launch, and what facts of
/// other kinds go by.
pub(crate) ghost struct World {
    /// The codecs.
    pub cx: CodecEnv,
    /// The memory.
    pub m: Mem,
    /// The numbers of the launch.
    pub args: Args,
    /// The names of the values.
    pub names: Names,
    /// The values.
    pub env: Env,
}

/// Each of the facts `all` holds in the memory `m`.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn all_hold(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    all: Seq<MemAssert>,
) -> bool {
    forall|k: int| 0 <= k < all.len() ==> holds(cx, m, args, names, #[trigger] all[k], env)
}

/// Facts one behind the other hold where all of them do.
pub(crate) proof fn lemma_joined(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    a: Seq<MemAssert>,
    b: Seq<MemAssert>,
)
    ensures
        all_hold(cx, m, args, names, env, a + b) == (all_hold(cx, m, args, names, env, a)
            && all_hold(cx, m, args, names, env, b)),
{
    reveal(all_hold);
    let all = a + b;
    if all_hold(cx, m, args, names, env, all) {
        assert forall|k: int| 0 <= k < a.len() implies holds(
            cx,
            m,
            args,
            names,
            #[trigger] a[k],
            env,
        ) by {
            assert(all[k] == a[k]);
        }
        assert forall|k: int| 0 <= k < b.len() implies holds(
            cx,
            m,
            args,
            names,
            #[trigger] b[k],
            env,
        ) by {
            assert(all[a.len() + k] == b[k]);
        }
    }
    if all_hold(cx, m, args, names, env, a) && all_hold(cx, m, args, names, env, b) {
        assert forall|k: int| 0 <= k < all.len() implies holds(
            cx,
            m,
            args,
            names,
            #[trigger] all[k],
            env,
        ) by {
            if k < a.len() {
                assert(all[k] == a[k]);
            } else {
                assert(all[k] == b[k - a.len()]);
            }
        }
    }
}

/// One fact alone holds where it does.
pub(crate) proof fn lemma_alone(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    all: Seq<MemAssert>,
)
    requires
        all.len() == 1,
    ensures
        all_hold(cx, m, args, names, env, all) == holds(cx, m, args, names, all[0], env),
{
    reveal(all_hold);
}

/// At each point of the box where the guards hold, the number `claim` is 0 or more, and the guards
/// have a value at each.
spec fn is_claimed(
    m: Mem,
    args: Args,
    bounds: Seq<Linear>,
    guards: Seq<Affine>,
    claim: Affine,
) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, bounds.len(), bounds) ==> guards_defined(m, args, pt, guards) && (
        guards_hold(m, args, pt, guards) ==> (eval_affine(m, args, pt, claim) matches Some(c) && c
            >= 0))
}

/// What an assertion of a claim says at one point of its box.
proof fn lemma_claim_at(w: World, a: MemAssert, pt: Point)
    requires
        holds(w.cx, w.m, w.args, w.names, a, w.env),
        a is AllHold,
        in_box(w.args, pt, a->AllHold_rank, a->AllHold_bounds),
    ensures
        guards_defined(w.m, w.args, pt, a->AllHold_guards),
        guards_hold(w.m, w.args, pt, a->AllHold_guards) ==> (eval_affine(
            w.m,
            w.args,
            pt,
            a->AllHold_conclusion,
        ) matches Some(c) && c >= 0),
{
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert(in_box(w.args, pt, rank, bounds));
            assert(guards_defined(w.m, w.args, pt, guards) && (guards_hold(w.m, w.args, pt, guards)
                ==> match eval_affine(w.m, w.args, pt, conclusion) {
                Some(c) => c >= 0,
                None => false,
            })) by {
                reveal(holds);
            }
        },
        _ => {},
    }
}

/// What an assertion that values differ says at one point of its box.
proof fn lemma_value_at(w: World, a: MemAssert, pt: Point)
    requires
        holds(w.cx, w.m, w.args, w.names, a, w.env),
        a is Distinct,
        in_box(w.args, pt, a->Distinct_rank, a->Distinct_bounds),
    ensures
        guards_defined(w.m, w.args, pt, a->Distinct_guards),
        guards_hold(w.m, w.args, pt, a->Distinct_guards) ==> eval_affine(
            w.m,
            w.args,
            pt,
            a->Distinct_value,
        ) is Some,
{
    match a {
        MemAssert::Distinct { rank, bounds, guards, value } => {
            assert(in_box(w.args, pt, rank, bounds));
            assert(guards_defined(w.m, w.args, pt, guards) && (guards_hold(w.m, w.args, pt, guards)
                ==> eval_affine(w.m, w.args, pt, value) is Some)) by {
                reveal(holds);
            }
        },
        _ => {},
    }
}

/// What it says of two points.
proof fn lemma_values_at(w: World, a: MemAssert, p: Point, q: Point)
    requires
        holds(w.cx, w.m, w.args, w.names, a, w.env),
        a is Distinct,
        in_box(w.args, p, a->Distinct_rank, a->Distinct_bounds),
        in_box(w.args, q, a->Distinct_rank, a->Distinct_bounds),
        p != q,
        guards_hold(w.m, w.args, p, a->Distinct_guards),
        guards_hold(w.m, w.args, q, a->Distinct_guards),
    ensures
        eval_affine(w.m, w.args, p, a->Distinct_value) != eval_affine(
            w.m,
            w.args,
            q,
            a->Distinct_value,
        ),
{
    match a {
        MemAssert::Distinct { rank, bounds, guards, value } => {
            assert(in_box(w.args, p, rank, bounds) && in_box(w.args, q, rank, bounds));
            assert(eval_affine(w.m, w.args, p, value) != eval_affine(w.m, w.args, q, value)) by {
                reveal(holds);
            }
        },
        _ => {},
    }
}

/// The core's assertion of one claim holds where it `is_claimed`.
proof fn lemma_one_claim(w: World, bounds: Seq<Linear>, guards: Seq<Affine>, claim: Affine)
    ensures
        holds(
            w.cx,
            w.m,
            w.args,
            w.names,
            MemAssert::AllHold { rank: bounds.len(), bounds, guards, conclusion: claim },
            w.env,
        ) == is_claimed(w.m, w.args, bounds, guards, claim),
{
    reveal(holds);
    let a = MemAssert::AllHold { rank: bounds.len(), bounds, guards, conclusion: claim };
    if holds(w.cx, w.m, w.args, w.names, a, w.env) {
        assert forall|pt: Point| #[trigger]
            in_box(w.args, pt, bounds.len(), bounds) implies guards_defined(w.m, w.args, pt, guards)
            && (guards_hold(w.m, w.args, pt, guards) ==> (eval_affine(
            w.m,
            w.args,
            pt,
            claim,
        ) matches Some(c) && c >= 0)) by {
            lemma_claim_at(w, a, pt);
        }
        assert(is_claimed(w.m, w.args, bounds, guards, claim));
    }
    if is_claimed(w.m, w.args, bounds, guards, claim) {
        assert forall|pt: Point| #[trigger]
            in_box(w.args, pt, bounds.len(), bounds) implies guards_defined(w.m, w.args, pt, guards)
            && (guards_hold(w.m, w.args, pt, guards) ==> match eval_affine(w.m, w.args, pt, claim) {
            Some(c) => c >= 0,
            None => false,
        }) by {}
        assert(holds(w.cx, w.m, w.args, w.names, a, w.env));
    }
}

/// The claims over a box hold where each of them does.
proof fn lemma_each_claim(w: World, bounds: Seq<Linear>, guards: Seq<Affine>, claims: Seq<Affine>)
    ensures
        all_hold(w.cx, w.m, w.args, w.names, w.env, claims_over(bounds, guards, claims)) == (forall|
            k: int,
        |
            0 <= k < claims.len() ==> is_claimed(
                w.m,
                w.args,
                bounds,
                guards,
                #[trigger] claims[k],
            )),
{
    reveal(all_hold);
    let all = claims_over(bounds, guards, claims);
    assert forall|k: int| 0 <= k < claims.len() implies holds(
        w.cx,
        w.m,
        w.args,
        w.names,
        #[trigger] all[k],
        w.env,
    ) == is_claimed(w.m, w.args, bounds, guards, claims[k]) by {
        lemma_one_claim(w, bounds, guards, claims[k]);
    }
    if all_hold(w.cx, w.m, w.args, w.names, w.env, all) {
        assert forall|k: int| 0 <= k < claims.len() implies is_claimed(
            w.m,
            w.args,
            bounds,
            guards,
            #[trigger] claims[k],
        ) by {
            assert(holds(w.cx, w.m, w.args, w.names, all[k], w.env));
        }
    }
}

/// At each point of the box the guards have a value, and where they are true `x` holds.
pub(crate) open spec fn is_asked(
    m: Mem,
    args: Args,
    bounds: Seq<Linear>,
    guards: Seq<Affine>,
    x: Cond,
) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, bounds.len(), bounds) ==> guards_defined(m, args, pt, guards) && (
        guards_hold(m, args, pt, guards) ==> x.holds(m, args, pt))
}

/// Claims over a box hold where at each of its points the guards have a value and, where they are
/// true, the claim is.
pub(crate) proof fn lemma_claims(w: World, bounds: Seq<Linear>, guards: Seq<Affine>, x: Cond)
    requires
        x.guards().len() == 0,
        x.terms().len() > 0,
    ensures
        all_hold(w.cx, w.m, w.args, w.names, w.env, claims_over(bounds, guards, x.terms()))
            == is_asked(w.m, w.args, bounds, guards, x),
{
    let claims = x.terms();
    lemma_each_claim(w, bounds, guards, claims);
    if forall|k: int|
        0 <= k < claims.len() ==> is_claimed(w.m, w.args, bounds, guards, #[trigger] claims[k]) {
        assert(is_claimed(w.m, w.args, bounds, guards, claims[0]));
        assert forall|pt: Point| #[trigger]
            in_box(w.args, pt, bounds.len(), bounds) && guards_hold(
                w.m,
                w.args,
                pt,
                guards,
            ) implies x.holds(w.m, w.args, pt) by {
            assert forall|k: int|
                #![trigger eval_affine(w.m, w.args, pt, claims[k])]
                0 <= k < claims.len() implies (eval_affine(w.m, w.args, pt, claims[k]) matches Some(
                g,
            ) && g >= 0) by {
                assert(is_claimed(w.m, w.args, bounds, guards, claims[k]));
            }
        }
    }
    if forall|pt: Point| #[trigger]
        in_box(w.args, pt, bounds.len(), bounds) ==> guards_defined(w.m, w.args, pt, guards) && (
        guards_hold(w.m, w.args, pt, guards) ==> x.holds(w.m, w.args, pt)) {
        assert forall|k: int| 0 <= k < claims.len() implies is_claimed(
            w.m,
            w.args,
            bounds,
            guards,
            #[trigger] claims[k],
        ) by {
            assert forall|pt: Point| #[trigger]
                in_box(w.args, pt, bounds.len(), bounds) && guards_hold(
                    w.m,
                    w.args,
                    pt,
                    guards,
                ) implies (eval_affine(w.m, w.args, pt, claims[k]) matches Some(c) && c >= 0) by {
                assert(x.holds(w.m, w.args, pt));
            }
        }
    }
}

/// A condition without a coordinate, asked as facts, holds where the condition does.
pub(crate) proof fn lemma_says(cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env, c: Cond)
    requires
        c.guards().len() == 0,
    ensures
        all_hold(cx, m, args, names, env, c.says()) == c.holds(m, args, Seq::empty()),
{
    reveal(all_hold);
    let (none, at) = (Seq::<Linear>::empty(), Seq::<int>::empty());
    if c.terms().len() > 0 {
        lemma_claims(World { cx, m, args, names, env }, none, c.guards(), c);
        assert(in_box(args, at, 0, none));
        assert forall|pt: Point| #[trigger] in_box(args, pt, 0, none) implies pt == at by {
            assert(pt =~= at);
        }
    }
}

/// A box of one coordinate below `top`: its points are the numbers from 0 on below it.
pub(crate) proof fn lemma_one(args: Args, bounds: Seq<Linear>, top: int)
    requires
        bounds.len() == 1,
        forall|pt: Point| #[trigger] eval_linear(args, pt, bounds[0]) == Some(top),
    ensures
        forall|t: int| 0 <= t < top ==> #[trigger] in_box(args, seq![t], 1, bounds),
        forall|pt: Point| #[trigger]
            in_box(args, pt, 1, bounds) ==> pt == seq![pt[0]] && 0 <= pt[0] < top,
{
    assert forall|t: int| 0 <= t < top implies #[trigger] in_box(args, seq![t], 1, bounds) by {
        let pt = seq![t];
        assert(eval_linear(args, pt, bounds[0]) == Some(top));
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, bounds) implies pt == seq![pt[0]] && 0
        <= pt[0] < top by {
        assert(eval_linear(args, pt, bounds[0]) == Some(top));
        assert(pt =~= seq![pt[0]]);
    }
}

// ---------------------------------------------------------------- kv_rows
/// Each live slot is written, and one that stores something is a row of the pool.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn slots_in_pool(m: Mem, args: Args, slots: Buf, n: int, rows: int) -> bool {
    forall|t: int|
        0 <= t < n ==> (#[trigger] word_in(slots, m, args, t) matches Some(x) && (0 <= x ==> x
            < rows))
}

/// A box, and what is asked at each of its points: `g ==> c`.
pub(crate) ghost struct OverBox {
    /// The box.
    pub bounds: Seq<Linear>,
    /// Where it is asked.
    pub g: Cond,
    /// What is asked.
    pub c: Cond,
}

/// A claim over one coordinate that asks at `t`, where slot `t` stores something, whether it is
/// below `rows` says `slots_in_pool`.
proof fn lemma_in_pool(m: Mem, args: Args, slots: Buf, o: OverBox, n: int, rows: int)
    requires
        o.bounds.len() == 1,
        forall|t: int| 0 <= t < n ==> #[trigger] in_box(args, seq![t], 1, o.bounds),
        forall|pt: Point| #[trigger]
            in_box(args, pt, 1, o.bounds) ==> pt == seq![pt[0]] && 0 <= pt[0] < n,
        forall|pt: Point|
            pt.len() == 1 ==> {
                let w = word_in(slots, m, args, pt[0]);
                &&& #[trigger] guards_defined(m, args, pt, o.g.terms()) == (w is Some)
                &&& guards_hold(m, args, pt, o.g.terms()) == (w matches Some(x) && 0 <= x)
                &&& o.c.holds(m, args, pt) == (w matches Some(x) && x < rows)
            },
    ensures
        is_asked(m, args, o.bounds, o.g.terms(), o.c) == slots_in_pool(m, args, slots, n, rows),
{
    reveal(slots_in_pool);
    if is_asked(m, args, o.bounds, o.g.terms(), o.c) {
        assert forall|i: int| 0 <= i < n implies (#[trigger] word_in(
            slots,
            m,
            args,
            i,
        ) matches Some(x) && (0 <= x ==> x < rows)) by {
            let pt = seq![i];
            assert(in_box(args, pt, 1, o.bounds));
            assert(guards_defined(m, args, pt, o.g.terms()));
        }
    }
    if slots_in_pool(m, args, slots, n, rows) {
        assert forall|pt: Point| #[trigger] in_box(args, pt, 1, o.bounds) implies guards_defined(
            m,
            args,
            pt,
            o.g.terms(),
        ) && (guards_hold(m, args, pt, o.g.terms()) ==> o.c.holds(m, args, pt)) by {
            assert(word_in(slots, m, args, pt[0]) is Some);
        }
    }
}

/// `forall |t < n| 0 <= slots[t] ==> slots[t] < PAGE * pages`
fn in_pool(page: usize, n: LiveCount, pages: LiveCount, slots: Buf) -> (r: Facts)
    ensures
        r.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
            is_known(n, args) && is_known(pages, args) ==> #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                r.asserts(),
            ) == slots_in_pool(m, args, slots, count(n, args), page * count(pages, args)),
{
    proof {
        reveal(word_in);
    }
    let mut box_ = bounds();
    let t = box_.below(n);
    let guard = le(0i32, slots.at(t));
    let claim = lt(slots.at(t), mul(page, pages));
    let ghost (bs, g, c) = (box_.bounds(), guard, claim);
    let ghost open = box_.ties();
    let r = box_.forall(implies(guard, claim));
    proof {
        if r.ok() {
            assert(g.terms() + open =~= g.terms());
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
                is_known(n, args) && is_known(pages, args) implies #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                r.asserts(),
            ) == slots_in_pool(m, args, slots, count(n, args), page * count(pages, args)) by {
                let (top, rows) = (count(n, args), page * count(pages, args));
                assert forall|pt: Point| #[trigger] eval_linear(args, pt, bs[0]) == Some(top) by {
                    assert(n.val(m, args, pt) == Some(top));
                }
                lemma_one(args, bs, top);
                lemma_claims(World { cx, m, args, names, env }, bs, g.terms(), c);
                assert forall|pt: Point| pt.len() == 1 implies {
                    let w = word_in(slots, m, args, pt[0]);
                    &&& #[trigger] guards_defined(m, args, pt, g.terms()) == (w is Some)
                    &&& guards_hold(m, args, pt, g.terms()) == (w matches Some(x) && 0 <= x)
                    &&& c.holds(m, args, pt) == (w matches Some(x) && x < rows)
                } by {
                    assert(t.val(m, args, pt) == Some(pt[0]));
                    assert(g.defined(m, args, pt) == guards_defined(m, args, pt, g.terms()));
                    assert(g.holds(m, args, pt) == guards_hold(m, args, pt, g.terms()));
                }
                lemma_in_pool(m, args, slots, OverBox { bounds: bs, g, c }, top, rows);
            }
        }
    }
    r
}

/// No two live slots that store something are one row.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn slots_differ(m: Mem, args: Args, slots: Buf, n: int) -> bool {
    all_differ(|t: int| word_in(slots, m, args, t), n)
}

/// Each of the first `n` of `words` is there, and no two that are 0 or more are the same.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn all_differ(words: spec_fn(int) -> Option<int>, n: int) -> bool {
    &&& forall|t: int| 0 <= t < n ==> (#[trigger] words(t)) is Some
    &&& forall|t: int, u: int|
        0 <= t < u < n && 0 <= (#[trigger] words(t))->Some_0 && 0 <= (#[trigger] words(u))->Some_0
            ==> words(t) != words(u)
}

/// The core's assertion that values over one coordinate below `top` differ, where at coordinate `t`
/// the value is `words(t)` and the guards ask that it is 0 or more.
proof fn lemma_distinct(
    w: World,
    bounds: Seq<Linear>,
    guards: Seq<Affine>,
    value: Affine,
    top: int,
    words: spec_fn(int) -> Option<int>,
)
    requires
        bounds.len() == 1,
        forall|pt: Point| #[trigger] eval_linear(w.args, pt, bounds[0]) == Some(top),
        forall|pt: Point|
            pt.len() == 1 ==> #[trigger] guards_defined(w.m, w.args, pt, guards) == (words(
                pt[0],
            ) is Some),
        forall|pt: Point|
            pt.len() == 1 ==> #[trigger] guards_hold(w.m, w.args, pt, guards) == (words(
                pt[0],
            ) matches Some(x) && 0 <= x),
        forall|pt: Point|
            pt.len() == 1 ==> #[trigger] eval_affine(w.m, w.args, pt, value) == words(pt[0]),
    ensures
        holds(
            w.cx,
            w.m,
            w.args,
            w.names,
            MemAssert::Distinct { rank: 1, bounds, guards, value },
            w.env,
        ) == all_differ(words, top),
{
    reveal(all_differ);
    reveal(holds);
    let a = MemAssert::Distinct { rank: 1, bounds, guards, value };
    lemma_one(w.args, bounds, top);
    if holds(w.cx, w.m, w.args, w.names, a, w.env) {
        assert forall|t: int| 0 <= t < top implies (#[trigger] words(t)) is Some by {
            let pt = seq![t];
            assert(in_box(w.args, pt, 1, bounds));
            lemma_value_at(w, a, pt);
            assert(guards_defined(w.m, w.args, pt, guards));
            assert(pt[0] == t);
        }
        assert forall|t: int, u: int|
            0 <= t < u < top && 0 <= (#[trigger] words(t))->Some_0 && 0 <= (#[trigger] words(
                u,
            ))->Some_0 implies words(t) != words(u) by {
            let (p, q) = (seq![t], seq![u]);
            assert(in_box(w.args, p, 1, bounds) && in_box(w.args, q, 1, bounds));
            assert(p[0] == t && q[0] == u);
            assert(words(t) is Some && words(u) is Some);
            assert(guards_hold(w.m, w.args, p, guards) && guards_hold(w.m, w.args, q, guards));
            lemma_values_at(w, a, p, q);
            assert(eval_affine(w.m, w.args, p, value) != eval_affine(w.m, w.args, q, value));
        }
    }
    if all_differ(words, top) {
        assert forall|pt: Point| #[trigger] in_box(w.args, pt, 1, bounds) implies guards_defined(
            w.m,
            w.args,
            pt,
            guards,
        ) && (guards_hold(w.m, w.args, pt, guards) ==> eval_affine(
            w.m,
            w.args,
            pt,
            value,
        ) is Some) by {
            assert(words(pt[0]) is Some);
        }
        assert forall|p: Point, q: Point| #[trigger]
            in_box(w.args, p, 1, bounds) && #[trigger] in_box(w.args, q, 1, bounds) && p != q
                && guards_hold(w.m, w.args, p, guards) && guards_hold(
                w.m,
                w.args,
                q,
                guards,
            ) implies eval_affine(w.m, w.args, p, value) != eval_affine(w.m, w.args, q, value) by {
            assert(p[0] != q[0]);
            assert(0 <= words(p[0])->Some_0 && 0 <= words(q[0])->Some_0);
            if p[0] < q[0] {
                assert(words(p[0]) != words(q[0]));
            } else {
                assert(words(q[0]) != words(p[0]));
            }
        }
        assert(holds(w.cx, w.m, w.args, w.names, a, w.env));
    }
}

/// `distinct |t < n| 0 <= slots[t] ==> slots[t]`
fn differ(n: LiveCount, slots: Buf) -> (r: Facts)
    ensures
        r.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
            is_known(n, args) ==> #[trigger] all_hold(cx, m, args, names, env, r.asserts())
                == slots_differ(m, args, slots, count(n, args)),
{
    proof {
        reveal(word_in);
    }
    let mut box_ = bounds();
    let t = box_.below(n);
    let guard = le(0i32, slots.at(t));
    let value = slots.at(t);
    let ghost (bs, g, v, open) = (box_.bounds(), guard, value, box_.ties());
    let r = box_.distinct(implies(guard, value));
    proof {
        if r.ok() {
            assert(g.terms() + open =~= g.terms());
            let one = MemAssert::Distinct {
                rank: 1,
                bounds: bs,
                guards: g.terms(),
                value: v.sum(),
            };
            assert(r.asserts() == seq![one]);
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
                is_known(n, args) implies #[trigger] all_hold(cx, m, args, names, env, r.asserts())
                == slots_differ(m, args, slots, count(n, args)) by {
                let top = count(n, args);
                let words = |t: int| word_in(slots, m, args, t);
                assert forall|pt: Point| #[trigger] eval_linear(args, pt, bs[0]) == Some(top) by {
                    assert(n.val(m, args, pt) == Some(top));
                }
                assert forall|pt: Point| pt.len() == 1 implies #[trigger] guards_defined(
                    m,
                    args,
                    pt,
                    g.terms(),
                ) == (words(pt[0]) is Some) by {
                    assert(t.val(m, args, pt) == Some(pt[0]));
                    assert(g.defined(m, args, pt) == guards_defined(m, args, pt, g.terms()));
                }
                assert forall|pt: Point| pt.len() == 1 implies #[trigger] guards_hold(
                    m,
                    args,
                    pt,
                    g.terms(),
                ) == (words(pt[0]) matches Some(x) && 0 <= x) by {
                    assert(t.val(m, args, pt) == Some(pt[0]));
                    assert(g.holds(m, args, pt) == guards_hold(m, args, pt, g.terms()));
                }
                assert forall|pt: Point| pt.len() == 1 implies #[trigger] eval_affine(
                    m,
                    args,
                    pt,
                    v.sum(),
                ) == words(pt[0]) by {
                    assert(t.val(m, args, pt) == Some(pt[0]));
                    assert(v.says(m, args, pt) == eval_affine(m, args, pt, v.sum()));
                }
                lemma_distinct(
                    World { cx, m, args, names, env },
                    bs,
                    g.terms(),
                    v.sum(),
                    top,
                    words,
                );
                assert(r.asserts()[0] == one);
                lemma_alone(cx, m, args, names, env, r.asserts());
            }
        }
    }
    r
}

/// The slots past the live ones store nothing.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn others_store_nothing(
    m: Mem,
    args: Args,
    slots: Buf,
    n: int,
    all: int,
) -> bool {
    forall|t: int| n <= t < all ==> (#[trigger] word_in(slots, m, args, t) matches Some(x) && x < 0)
}

/// A condition over one coordinate that is true at `t` where slot `t + n` stores nothing says
/// `others_store_nothing`.
proof fn lemma_past(m: Mem, args: Args, slots: Buf, bounds: Seq<Linear>, c: Cond, n: int, all: int)
    requires
        bounds.len() == 1,
        forall|t: int| 0 <= t < all - n ==> #[trigger] in_box(args, seq![t], 1, bounds),
        forall|pt: Point| #[trigger]
            in_box(args, pt, 1, bounds) ==> pt == seq![pt[0]] && 0 <= pt[0] < all - n,
        forall|pt: Point|
            pt.len() == 1 ==> #[trigger] c.holds(m, args, pt) == (word_in(
                slots,
                m,
                args,
                pt[0] + n,
            ) matches Some(x) && x < 0),
    ensures
        is_asked(m, args, bounds, Seq::empty(), c) == others_store_nothing(m, args, slots, n, all),
{
    reveal(others_store_nothing);
    if is_asked(m, args, bounds, Seq::empty(), c) {
        assert forall|i: int| n <= i < all implies (#[trigger] word_in(
            slots,
            m,
            args,
            i,
        ) matches Some(x) && x < 0) by {
            let pt = seq![i - n];
            assert(in_box(args, pt, 1, bounds));
            assert(c.holds(m, args, pt));
            assert(pt[0] + n == i);
        }
    }
}

/// `forall |t < ROWS - n| slots[t + n] < 0`
fn nothing_past(rows: usize, n: LiveCount, slots: Buf) -> (r: Facts)
    ensures
        r.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
            is_known(n, args) ==> #[trigger] all_hold(cx, m, args, names, env, r.asserts())
                == others_store_nothing(m, args, slots, count(n, args), rows as int),
{
    proof {
        reveal(word_in);
    }
    let mut box_ = bounds();
    let ghost before = box_.bounds();
    let behind = sub(rows, n);
    let ghost most = behind;
    let t = box_.below(behind);
    let place = add(t, n);
    let ghost at = place;
    let claim = lt(slots.at(place), 0i32);
    let ghost (bs, c, open) = (box_.bounds(), claim, box_.ties());
    let r = box_.forall(claim);
    proof {
        if r.ok() {
            let none = Seq::<Affine>::empty();
            assert(c.guards() + open =~= none);
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
                is_known(n, args) implies #[trigger] all_hold(cx, m, args, names, env, r.asserts())
                == others_store_nothing(m, args, slots, count(n, args), rows as int) by {
                let live = count(n, args);
                let top = rows - live;
                assert forall|pt: Point| #[trigger] eval_linear(args, pt, bs[0]) == Some(top) by {
                    assert(n.val(m, args, pt) == Some(live));
                    assert(most.val(m, args, pt) == most.says(m, args, pt));
                    assert(most.val(m, args, pt) == Some(top));
                }
                lemma_one(args, bs, top);
                lemma_claims(World { cx, m, args, names, env }, bs, none, c);
                assert forall|pt: Point| pt.len() == 1 implies #[trigger] c.holds(m, args, pt) == (
                word_in(slots, m, args, pt[0] + live) matches Some(x) && x < 0) by {
                    assert(t.val(m, args, pt) == Some(pt[0]));
                    assert(n.val(m, args, pt) == Some(live));
                    assert(at.val(m, args, pt) == at.says(m, args, pt));
                }
                lemma_past(m, args, slots, bs, c, live, rows as int);
            }
        }
    }
    r
}

/// **What `kv_rows` asks of the pool rows `slots`**: each live one lies in the pool or stores
/// nothing, no two are one row, and those past the live ones store nothing.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn rows_are_free(
    m: Mem,
    args: Args,
    slots: Buf,
    page: int,
    n: LiveCount,
    pages: LiveCount,
) -> bool {
    &&& slots_in_pool(m, args, slots, count(n, args), page * count(pages, args))
    &&& slots_differ(m, args, slots, count(n, args))
    &&& others_store_nothing(m, args, slots, count(n, args), n.size as int)
}

/// `kv_rows::<PAGE, n, pages>(slots)`: its three facts hold exactly when `rows_are_free`.
/// `words` is the list's format `i64`, a constant that stands outside of what is proved.
pub(crate) fn kv_rows(
    words: NumFormat,
    page: usize,
    n: LiveCount,
    pages: LiveCount,
    slots: Buf,
    b: &mut Builder,
) -> (r: Facts)
    ensures
        final(b).said() == old(b).said(),
        final(b).ok() ==> old(b).ok(),
        r.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
            is_known(n, args) && is_known(pages, args) ==> #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                r.asserts(),
            ) == rows_are_free(m, args, slots, page as int, n, pages),
{
    let rows = n.size();
    let mut sizes = Vec::new();
    sizes.push(dim(n));
    let slots = slots.is(b, words, sizes);
    let one = fact(in_pool(page, n, pages, slots));
    let two = fact(differ(n, slots));
    let three = fact(nothing_past(rows, n, slots));
    let ghost (x, y, z) = (one, two, three);
    let mut all = Vec::new();
    all.push(one);
    all.push(two);
    all.push(three);
    let r = facts(all);
    proof {
        if r.ok() {
            assert(all@[0] == x && all@[1] == y && all@[2] == z);
            assert(x.ok() && y.ok() && z.ok());
            reveal_with_fuel(asserts_of, 4);
            assert(r.asserts() =~= x.asserts() + y.asserts() + z.asserts());
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
                is_known(n, args) && is_known(pages, args) implies #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                r.asserts(),
            ) == rows_are_free(m, args, slots, page as int, n, pages) by {
                lemma_joined(cx, m, args, names, env, x.asserts() + y.asserts(), z.asserts());
                lemma_joined(cx, m, args, names, env, x.asserts(), y.asserts());
            }
        }
    }
    r
}

} // verus!

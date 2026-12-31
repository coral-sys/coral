//! **One GPU's fact is another's with the buffer renamed.** Every GPU of a record takes the same
//! block, and its upload states the same facts of its own buffer. `check_fact_renamed` compares two
//! facts word for word, once at open, and `lemma_renamed` says what follows: a fact that holds of
//! every memory with the bytes at one buffer, wherever that buffer lies, also holds of the other
//! fact's buffer. So a step evaluates the facts of one GPU, whatever the number of GPUs.
use coral_plan_ir::data::{AffineData, AssertData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::terms::{kind_eq, linear_eq, linears_eq};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::eval::lemma_linear_ints,
    super::fact_in,
    coral_plan_ir::data::{affines_den, linears_den},
    coral_spec::model::eval::{CodecEnv, Env},
    coral_spec::execution::memory::{
        eval_affine, eval_linear, guards_defined, guards_hold, holds, in_box, sum_words,
        word_value, Affine, Args, BufferId, Linear, Mem, MemAssert, Names, Point, Word,
    },
};

verus! {

/// Word `b` is word `a`, which lies in buffer `x`, in buffer `y`.
// verus-lint: allow(no-new-open-spec): one word compared
pub open spec fn word_renamed(a: Word, b: Word, x: BufferId, y: BufferId) -> bool {
    a.buffer == x && b == Word { buffer: y, ..a }
}

/// Term `b` is term `a` with buffer `x` renamed to `y`; every word of `a` lies in `x`.
#[verifier::opaque]
pub open spec fn affine_renamed(a: Affine, b: Affine, x: BufferId, y: BufferId) -> bool {
    &&& a.linear == b.linear && a.words.len() == b.words.len()
    &&& forall|i: int|
        0 <= i < a.words.len() ==> (#[trigger] a.words[i]).0 == b.words[i].0 && word_renamed(
            a.words[i].1,
            b.words[i].1,
            x,
            y,
        )
}

/// The terms of `b` are those of `a`, renamed.
#[verifier::opaque]
pub open spec fn affines_renamed(a: Seq<Affine>, b: Seq<Affine>, x: BufferId, y: BufferId) -> bool {
    a.len() == b.len() && forall|i: int|
        0 <= i < a.len() ==> affine_renamed(#[trigger] a[i], b[i], x, y)
}

/// **Fact `b` is fact `a` with buffer `x` renamed to `y`**; both are of one family, and `a` reads
/// `x` alone.
#[verifier::opaque]
pub open spec fn fact_renamed(a: MemAssert, b: MemAssert, x: BufferId, y: BufferId) -> bool {
    match (a, b) {
        (
            MemAssert::AllHold { rank, bounds, guards, conclusion },
            MemAssert::AllHold { rank: r2, bounds: b2, guards: g2, conclusion: c2 },
        ) => rank == r2 && bounds == b2 && affines_renamed(guards, g2, x, y) && affine_renamed(
            conclusion,
            c2,
            x,
            y,
        ),
        (
            MemAssert::Distinct { rank, bounds, guards, value },
            MemAssert::Distinct { rank: r2, bounds: b2, guards: g2, value: v2 },
        ) => rank == r2 && bounds == b2 && affines_renamed(guards, g2, x, y) && affine_renamed(
            value,
            v2,
            x,
            y,
        ),
        _ => false,
    }
}

/// `affine_renamed`, decided.
fn check_affine_renamed(a: &AffineData, b: &AffineData, x: BufferIx, y: BufferIx) -> (r: bool)
    ensures
        r ==> affine_renamed(a.den(), b.den(), BufferId(x.0 as nat), BufferId(y.0 as nat)),
{
    if !linear_eq(&a.linear, &b.linear) || a.words.len() != b.words.len() {
        return false;
    }
    let ghost (da, db) = (a.den(), b.den());
    let ghost (bx, by) = (BufferId(x.0 as nat), BufferId(y.0 as nat));
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() == b.words@.len(),
            da == a.den() && db == b.den(),
            bx == BufferId(x.0 as nat) && by == BufferId(y.0 as nat),
            forall|k: int|
                0 <= k < i ==> (#[trigger] da.words[k]).0 == db.words[k].0 && word_renamed(
                    da.words[k].1,
                    db.words[k].1,
                    bx,
                    by,
                ),
        decreases a.words@.len() - i,
    {
        let (p, q): (&(i64, WordData), &(i64, WordData)) = (&a.words[i], &b.words[i]);
        if p.0 != q.0 || p.1.buffer.0 != x.0 || q.1.buffer.0 != y.0 || !linear_eq(
            &p.1.index,
            &q.1.index,
        ) || !kind_eq(&p.1.kind, &q.1.kind) {
            return false;
        }
        proof {
            assert(da.words[i as int] == (p.0 as int, p.1.den()));
            assert(db.words[i as int] == (q.0 as int, q.1.den()));
            assert(word_renamed(p.1.den(), q.1.den(), bx, by));
        }
        i += 1;
    }
    proof {
        reveal(affine_renamed);
        assert(da.words.len() == a.words@.len() && db.words.len() == b.words@.len());
    }
    true
}

/// `affines_renamed`, decided.
fn check_affines_renamed(a: &[AffineData], b: &[AffineData], x: BufferIx, y: BufferIx) -> (r: bool)
    ensures
        r ==> affines_renamed(
            affines_den(a@),
            affines_den(b@),
            BufferId(x.0 as nat),
            BufferId(y.0 as nat),
        ),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|k: int|
                0 <= k < i ==> affine_renamed(
                    #[trigger] affines_den(a@)[k],
                    affines_den(b@)[k],
                    BufferId(x.0 as nat),
                    BufferId(y.0 as nat),
                ),
        decreases a@.len() - i,
    {
        if !check_affine_renamed(&a[i], &b[i], x, y) {
            return false;
        }
        proof {
            assert(affines_den(a@)[i as int] == a@[i as int].den() && affines_den(b@)[i as int]
                == b@[i as int].den());
        }
        i += 1;
    }
    proof {
        reveal(affines_renamed);
    }
    true
}

/// **Whether `b` is `a` with buffer `x` renamed to `y`**, word for word.
pub(super) fn check_fact_renamed(a: &AssertData, b: &AssertData, x: BufferIx, y: BufferIx) -> (r:
    bool)
    ensures
        r ==> fact_renamed(a.den(), b.den(), BufferId(x.0 as nat), BufferId(y.0 as nat)),
{
    reveal(AssertData::den);
    reveal(fact_renamed);
    match (a, b) {
        (
            AssertData::AllHold { rank, bounds, guards, conclusion },
            AssertData::AllHold { rank: r2, bounds: b2, guards: g2, conclusion: c2 },
        ) => *rank == *r2 && linears_eq(bounds, b2) && check_affines_renamed(
            guards.as_slice(),
            g2.as_slice(),
            x,
            y,
        ) && check_affine_renamed(conclusion, c2, x, y),
        (
            AssertData::Distinct { rank, bounds, guards, value },
            AssertData::Distinct { rank: r2, bounds: b2, guards: g2, value: v2 },
        ) => *rank == *r2 && linears_eq(bounds, b2) && check_affines_renamed(
            guards.as_slice(),
            g2.as_slice(),
            x,
            y,
        ) && check_affine_renamed(value, v2, x, y),
        _ => false,
    }
}

/// `a1` gives buffer `x` the place that `a2` gives `y`, and the same parameters.
// verus-lint: allow(no-new-open-spec): two arguments compared at one buffer each
pub open spec fn same_place(a1: Args, a2: Args, x: BufferId, y: BufferId) -> bool {
    a1.ints == a2.ints && a1.base.contains_key(x) && a2.base.contains_key(y) && a1.base[x]
        == a2.base[y]
}

/// The first `n` words of a renamed term have the same sum.
proof fn lemma_sums(
    m: Mem,
    by: (Args, Args),
    pt: Point,
    a: Affine,
    b: Affine,
    at: (BufferId, BufferId),
    n: nat,
)
    requires
        same_place(by.0, by.1, at.0, at.1),
        affine_renamed(a, b, at.0, at.1),
        n <= a.words.len(),
    ensures
        sum_words(m, by.0, pt, a.words, n) == sum_words(m, by.1, pt, b.words, n),
    decreases n,
{
    let (a1, a2) = by;
    if n > 0 {
        lemma_sums(m, by, pt, a, b, at, (n - 1) as nat);
        reveal(affine_renamed);
        let (wa, wb) = (a.words[n - 1].1, b.words[n - 1].1);
        assert(a.words[n - 1].0 == b.words[n - 1].0 && word_renamed(wa, wb, at.0, at.1));
        lemma_linear_ints(a1, a2, pt, wa.index);
        assert(word_value(m, a1, pt, wa) == word_value(m, a2, pt, wb));
    }
}

/// A renamed term has the same value.
proof fn lemma_term(
    m: Mem,
    a1: Args,
    a2: Args,
    pt: Point,
    a: Affine,
    b: Affine,
    at: (BufferId, BufferId),
)
    requires
        same_place(a1, a2, at.0, at.1),
        affine_renamed(a, b, at.0, at.1),
    ensures
        eval_affine(m, a1, pt, a) == eval_affine(m, a2, pt, b),
{
    lemma_sums(m, (a1, a2), pt, a, b, at, a.words.len());
    reveal(affine_renamed);
    lemma_linear_ints(a1, a2, pt, a.linear);
}

/// Renamed guards are defined, and hold, at the same points.
proof fn lemma_guards(
    m: Mem,
    a1: Args,
    a2: Args,
    pt: Point,
    a: Seq<Affine>,
    b: Seq<Affine>,
    at: (BufferId, BufferId),
)
    requires
        same_place(a1, a2, at.0, at.1),
        affines_renamed(a, b, at.0, at.1),
    ensures
        guards_defined(m, a1, pt, a) == guards_defined(m, a2, pt, b),
        guards_hold(m, a1, pt, a) == guards_hold(m, a2, pt, b),
{
    reveal(affines_renamed);
    assert forall|k: int|
        #![trigger eval_affine(m, a1, pt, a[k])]
        #![trigger eval_affine(m, a2, pt, b[k])]
        0 <= k < a.len() implies eval_affine(m, a1, pt, a[k]) == eval_affine(m, a2, pt, b[k]) by {
        assert(affine_renamed(a[k], b[k], at.0, at.1));
        lemma_term(m, a1, a2, pt, a[k], b[k], at);
    }
}

/// The box depends only on the parameters.
proof fn lemma_boxes(a1: Args, a2: Args, pt: Point, n: nat, bs: Seq<Linear>)
    requires
        a1.ints == a2.ints,
    ensures
        in_box(a1, pt, n, bs) == in_box(a2, pt, n, bs),
{
    assert forall|k: int| 0 <= k < bs.len() implies eval_linear(a1, pt, #[trigger] bs[k])
        == eval_linear(a2, pt, bs[k]) by {
        lemma_linear_ints(a1, a2, pt, bs[k]);
    }
}

/// **A renamed fact holds where the first one does**, in one memory: under arguments that give the
/// renamed buffer the first one's place.
pub(super) proof fn lemma_renamed(
    m: Mem,
    a1: Args,
    a2: Args,
    f: AssertData,
    g: AssertData,
    at: (BufferId, BufferId),
)
    requires
        same_place(a1, a2, at.0, at.1),
        fact_renamed(f.den(), g.den(), at.0, at.1),
        fact_in(m, a1, f),
    ensures
        fact_in(m, a2, g),
{
    reveal(fact_in);
    reveal(fact_renamed);
    let (rank, bounds, gf, gg, tf, tg) = match (f.den(), g.den()) {
        (
            MemAssert::AllHold { rank, bounds, guards, conclusion },
            MemAssert::AllHold { guards: g2, conclusion: c2, .. },
        ) => (rank, bounds, guards, g2, conclusion, c2),
        (
            MemAssert::Distinct { rank, bounds, guards, value },
            MemAssert::Distinct { guards: g2, value: v2, .. },
        ) => (rank, bounds, guards, g2, value, v2),
        _ => arbitrary(),
    };
    assert forall|pt: Point| #[trigger] in_box(a2, pt, rank, bounds) implies {
        &&& in_box(a1, pt, rank, bounds)
        &&& guards_defined(m, a1, pt, gf) == guards_defined(m, a2, pt, gg)
        &&& guards_hold(m, a1, pt, gf) == guards_hold(m, a2, pt, gg)
        &&& eval_affine(m, a1, pt, tf) == eval_affine(m, a2, pt, tg)
    } by {
        lemma_boxes(a1, a2, pt, rank, bounds);
        lemma_guards(m, a1, a2, pt, gf, gg, at);
        lemma_term(m, a1, a2, pt, tf, tg, at);
    }
    assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
        holds(cx, m, a2, names, g.den(), env) by {
        assert(holds(cx, m, a1, names, f.den(), env));
    }
}

} // verus!

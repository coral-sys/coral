//! **A piece whose proof is split into two cases by a fact about the record's numbers.** A plan may
//! give each GPU the rows from a fixed one on, and a parameter that counts them. That a row which
//! such a unit reads is a row of the record, whose sum somebody made, no range of a parameter says:
//! the plan carries a fact of it, `where n >= 1: rows - start - n >= 0`. It has no coordinate and
//! names no word, so it is of the step's numbers alone.
//!
//! The certificate of such a piece is asked once for each case: once of the read cut to where the
//! fact's conclusion holds, and once of the read cut to where its guard does not. Its hints are
//! those of the two, one behind the other. At every step where the fact holds one of the two is the
//! whole read (`lemma_case_split`). So the fact is a premise of the piece like every fact that it
//! carries, and `check_facts` finds who left it.
//!
//! A fact that has a bound has no point and says nothing; one whose terms name a coordinate has no
//! value. Both are refused here.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::manual_is_multiple_of,
    reason = "Verus has no specification for the method"
)]
#[cfg(verus_keep_ghost)]
use crate::kv_terms::lemma_params_only;
#[cfg(verus_keep_ghost)]
use crate::reach_lin::sig_den;
use crate::reach_reindex::*;
use crate::reach_values::*;
use crate::values_pieces::*;
use crate::words_live::*;
use coral_plan_ir::data::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// `a` reads parameters alone: no coordinate, no word, no stride. It has one value at every point.
#[verifier::opaque]
pub(crate) closed spec fn of_numbers(a: Affine) -> bool {
    &&& a.words.len() == 0 && a.linear.stride_terms.len() == 0
    &&& forall|k: int| 0 <= k < a.linear.terms.len() ==> (#[trigger] a.linear.terms[k]).1 is Param
}

/// Such a term has one value at every point.
proof fn lemma_one_value(m: Mem, args: Args, p1: Point, p2: Point, a: Affine)
    requires
        of_numbers(a),
    ensures
        eval_affine(m, args, p1, a) == eval_affine(m, args, p2, a),
{
    reveal(of_numbers);
    lemma_params_only(args, p1, p2, a.linear);
    reveal_with_fuel(sum_words, 1);
}

/// The complement of such a term is one too.
proof fn lemma_neg_of_numbers(g: Affine)
    requires
        of_numbers(g),
    ensures
        of_numbers(neg1(g)),
{
    reveal(of_numbers);
    reveal(neg1);
}

/// A slice by a term that is 0 or more at every point is the whole.
proof fn lemma_slice_is_whole(h: ReadContext, m: Mem, a: MemAssert, n: Affine, p0: Point)
    requires
        a is Stores,
        of_numbers(n),
        eval_affine(m, h.args, p0, n) matches Some(x) && x >= 0,
        holds(h.cx, m, h.args, h.names, restrict(a, n), h.env),
    ensures
        holds(h.cx, m, h.args, h.names, a, h.env),
{
    reveal(restrict);
    let (v, t) = (a->Stores_view, a->Stores_target);
    let v1 = View { guards: v.guards.push(n), ..v };
    assert(restrict(a, n) == MemAssert::Stores { view: v1, target: t });
    assert forall|pt: Point| #[trigger] in_box(h.args, pt, v.rank, v.bounds) implies guards_defined(
        m,
        h.args,
        pt,
        v.guards,
    ) && (guards_hold(m, h.args, pt, v.guards) ==> stores_at(
        h.cx,
        m,
        h.args,
        h.names,
        v,
        t,
        h.env,
        pt,
    )) by {
        assert(in_box(h.args, pt, v1.rank, v1.bounds));
        lemma_stores_at_point(h, m, v1, t, pt);
        lemma_one_value(m, h.args, p0, pt, n);
        assert forall|k: int| 0 <= k < v.guards.len() implies (#[trigger] eval_affine(
            m,
            h.args,
            pt,
            v.guards[k],
        )) is Some by {
            assert(v1.guards[k] == v.guards[k]);
        }
        if guards_hold(m, h.args, pt, v.guards) {
            assert forall|k: int|
                #![trigger eval_affine(m, h.args, pt, v1.guards[k])]
                0 <= k < v1.guards.len() implies match eval_affine(m, h.args, pt, v1.guards[k]) {
                Some(x) => x >= 0,
                None => false,
            } by {
                if k < v.guards.len() {
                    assert(v1.guards[k] == v.guards[k]);
                }
            }
            assert(view_scalar(h.cx, m, h.args, v1, pt) == view_scalar(h.cx, m, h.args, v, pt));
            assert(stores_at(h.cx, m, h.args, h.names, v1, t, h.env, pt));
        }
    }
}

/// Fact `f` says of the record's numbers: where `g` is 0 or more, so is `n`.
pub(crate) closed spec fn says(f: MemAssert, g: Affine, n: Affine) -> bool {
    f == MemAssert::AllHold { rank: 0, bounds: Seq::empty(), guards: seq![g], conclusion: n }
        && of_numbers(g) && of_numbers(n)
}

/// What such a fact says where it holds: its guard has a value, and where that is 0 or more, so is
/// the conclusion's.
proof fn lemma_fact_here(m: Mem, args: Args, f: MemAssert, g: Affine, n: Affine)
    requires
        says(f, g, n),
        int_fact_holds(m, args, f),
    ensures
        eval_affine(m, args, Seq::empty(), g) matches Some(y) && (y >= 0 ==> (eval_affine(
            m,
            args,
            Seq::empty(),
            n,
        ) matches Some(x) && x >= 0)),
{
    let p0: Point = Seq::empty();
    if let MemAssert::AllHold { rank, bounds, guards, conclusion } = f {
        assert(rank == 0 && bounds.len() == 0 && guards.len() == 1 && guards[0] == g && conclusion
            == n);
        assert(holds(no_codecs(), m, args, IMap::empty(), f, IMap::empty()));
        assert(in_box(args, p0, rank, bounds));
        assert(guards_defined(m, args, p0, guards) && (guards_hold(m, args, p0, guards) ==> (
        eval_affine(m, args, p0, conclusion) matches Some(x) && x >= 0)));
        assert(eval_affine(m, args, p0, guards[0]) is Some);
        if eval_affine(m, args, p0, g)->Some_0 >= 0 {
            assert forall|k: int|
                #![trigger eval_affine(m, args, p0, guards[k])]
                0 <= k < guards.len() implies (eval_affine(m, args, p0, guards[k]) matches Some(x)
                && x >= 0) by {
                assert(k == 0);
            }
            assert(guards_hold(m, args, p0, guards));
        }
    }
}

/// **A source that gives the read where the fact's conclusion holds, and where its guard does not,
/// gives the read** wherever the fact is carried: `split_fact` is the fact's number in `F`, its
/// guard and its conclusion.
proof fn lemma_case_split(
    args: Args,
    a: MemAssert,
    b: MemAssert,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
    split_fact: (int, Affine, Affine),
)
    requires
        ({
            let (k, g, n) = split_fact;
            &&& 0 <= k < F.len() && fact_live_at(F[k].1, c) && says(F[k].0, g, n)
            &&& trans_ok(args, b, restrict(a, n), F, c) && trans_ok(
                args,
                b,
                restrict(a, neg1(g)),
                F,
                c,
            )
        }),
        a is Stores,
    ensures
        trans_ok(args, b, a, F, c),
{
    let (k, g, n) = split_fact;
    reveal(trans_ok);
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, b, env) && facts_live(
            F,
            c,
            m,
            args,
        ) ==> holds(cx, m, args, names, a, env)) by {
        if holds(cx, m, args, names, b, env) && facts_live(F, c, m, args) {
            let p0: Point = Seq::empty();
            let h = ReadContext { cx, args, names, env };
            assert(int_fact_holds(m, args, F[k].0)) by {
                reveal(facts_live);
            }
            lemma_fact_here(m, args, F[k].0, g, n);
            assert(holds(cx, m, args, names, restrict(a, n), env));
            assert(holds(cx, m, args, names, restrict(a, neg1(g)), env));
            if eval_affine(m, args, p0, g)->Some_0 >= 0 {
                lemma_slice_is_whole(h, m, a, n, p0);
            } else {
                assert(g.linear.stride_terms.len() == 0) by {
                    reveal(of_numbers);
                }
                lemma_eval_complement_guard(m, args, p0, g);
                lemma_neg_of_numbers(g);
                lemma_slice_is_whole(h, m, a, neg1(g), p0);
            }
        }
    }
}

// ---------------------------------------------------------------- Executable
/// `of_numbers`, soundly.
fn check_of_numbers(a: &AffineData) -> (r: bool)
    ensures
        r ==> of_numbers(a.den()),
{
    proof {
        reveal(of_numbers);
    }
    if a.words.len() != 0 || a.linear.stride_terms.len() != 0 {
        return false;
    }
    let ts = &a.linear.terms;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] ts@[k]).1.den() is Param,
        decreases ts@.len() - i,
    {
        match ts[i].1 {
            VarData::Param(_) => {},
            _ => return false,
        }
        i += 1;
    }
    assert(a.den().linear.terms.len() == ts@.len());
    assert forall|k: int| 0 <= k < a.den().linear.terms.len() implies (
    #[trigger] a.den().linear.terms[k]).1 is Param by {
        assert(ts@[k].1.den() is Param);
    }
    true
}

/// The certificate with the hints `from..to` alone.
fn hints_of(rx: &ReindexData, from: usize, to: usize) -> (r: ReindexData)
    requires
        from <= to <= rx.hints@.len(),
{
    let mut hints: Vec<MultipliersData> = Vec::new();
    let mut i = from;
    while i < to
        invariant
            from <= i <= to <= rx.hints@.len(),
        decreases to - i,
    {
        let of = &rx.hints[i].pairs;
        let mut pairs: Vec<(i64, u64)> = Vec::new();
        let mut k: usize = 0;
        while k < of.len()
            invariant
                k <= of@.len(),
            decreases of@.len() - k,
        {
            pairs.push(of[k]);
            k += 1;
        }
        hints.push(MultipliersData { pairs });
        i += 1;
    }
    ReindexData { sig: copy_linears(&rx.sig), hints }
}

/// **Whether the piece passes by the case split on the one fact that it carries**: `read` is given
/// by the source `from` wherever the plan's frame admits the arguments and the fact holds. `fs` are
/// the carried facts and `c` the reader.
pub(crate) fn check_case_split(
    read: (&ViewData, &TargetData),
    from: (&ViewData, &TargetData),
    rx: &ReindexData,
    f: &FrameData,
    facts: &Vec<AssertData>,
    Ghost(fs): Ghost<Seq<(MemAssert, IntFactSource)>>,
    Ghost(c): Ghost<int>,
) -> (r: bool)
    requires
        asserts_den(facts@) == facts_of(fs),
        all_live(fs, c),
    ensures
        r ==> forall|args: Args| #[trigger]
            args_frame(args, f.den()) ==> trans_ok(
                args,
                stores_den(*from.0, *from.1),
                stores_den(*read.0, *read.1),
                fs,
                c,
            ),
{
    if facts.len() != 1 || rx.hints.len() % 2 != 0 {
        return false;
    }
    let (g, n) = match &facts[0] {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            if *rank != 0 || bounds.len() != 0 || guards.len() != 1 {
                return false;
            }
            (&guards[0], conclusion)
        },
        _ => return false,
    };
    if !check_of_numbers(g) || !check_of_numbers(n) {
        return false;
    }
    let not = match neg1_x(g) {
        Some(x) => x,
        None => return false,
    };
    let half = rx.hints.len() / 2;
    let (there, other) = (hints_of(rx, 0, half), hints_of(rx, half, rx.hints.len()));
    let (holds_v, fails_v) = (slice_view(read.0, Some(n)), slice_view(read.0, Some(&not)));
    if check_reindex(&holds_v, read.1, from.0, from.1, &there, f).is_err() || check_reindex(
        &fails_v,
        read.1,
        from.0,
        from.1,
        &other,
        f,
    ).is_err() {
        return false;
    }
    proof {
        let (a, b) = (stores_den(*read.0, *read.1), stores_den(*from.0, *from.1));
        let (dg, dn) = (g.den(), n.den());
        lemma_restrict(*read.0, *read.1, *n, holds_v);
        lemma_restrict(*read.0, *read.1, not, fails_v);
        assert(asserts_den(facts@).len() == 1 && facts_of(fs).len() == fs.len());
        assert(asserts_den(facts@)[0] == facts@[0].den() && facts_of(fs)[0] == fs[0].0);
        assert(facts@[0].den() == MemAssert::AllHold {
            rank: 0,
            bounds: Seq::empty(),
            guards: seq![dg],
            conclusion: dn,
        }) by {
            reveal(AssertData::den);
            assert(facts@[0].den()->AllHold_bounds =~= Seq::<Linear>::empty());
            assert(facts@[0].den()->AllHold_guards =~= seq![dg]);
        }
        assert(says(fs[0].0, dg, dn));
        assert(fact_live_at(fs[0].1, c)) by {
            reveal(all_live);
        }
        assert(a is Stores) by {
            reveal(stores_den);
        }
        assert forall|args: Args| #[trigger] args_frame(args, f.den()) implies trans_ok(
            args,
            b,
            a,
            fs,
            c,
        ) by {
            lemma_reindex_trans(args, restrict(a, dn), b, sig_den(there.sig@), fs, c);
            lemma_reindex_trans(args, restrict(a, neg1(dg)), b, sig_den(other.sig@), fs, c);
            lemma_case_split(args, a, b, fs, c, (0, dg, dn));
        }
    }
    true
}

} // verus!

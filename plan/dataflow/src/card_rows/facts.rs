//! **A fact about the step's tokens, and the same fact about a card's.** What an upload says of
//! each batch token it says of all tokens of the step; a GPU's unit starts with it for its own
//! tokens alone, and names its token `t` as `t + c`. The one is the other with `t - c` for `t`
//! (`fact_as_step`): the fact of the step gives the card's (`lemma_fact_part`), and the card's
//! gives the step's at the card's own tokens (`lemma_fact_whole`). A fact about a fixed number of
//! rows from row `c` on is a part of the same fact about all rows up to them
//! (`lemma_fact_from_row`).
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
#[cfg(verus_keep_ghost)]
use super::unit::carried_to;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::reach_values::*;
use coral_plan_analysis::moved_tokens::data::{linear_data, move_affine, move_affines};
use coral_plan_ir::data::*;
use coral_plan_ir::terms::linear_eq;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A bound that does not count the token is the same at the moved point.
proof fn lemma_bounds_stay(args: Args, pt: Point, bounds: Seq<Linear>, c: int)
    requires
        pt.len() > 0,
        forall|k: int| 1 <= k < bounds.len() ==> counts_no_token(#[trigger] bounds[k]),
    ensures
        forall|k: int|
            1 <= k < bounds.len() ==> #[trigger] eval_linear(args, step_point(pt, c), bounds[k])
                == eval_linear(args, pt, bounds[k]),
{
    assert forall|k: int| 1 <= k < bounds.len() implies #[trigger] eval_linear(
        args,
        step_point(pt, c),
        bounds[k],
    ) == eval_linear(args, pt, bounds[k]) by {
        let l = bounds[k];
        assert(counts_no_token(l));
        lemma_mul_basics(c);
        assert(moved_linear(l, c) == l);
        lemma_moved_linear(args, pt, l, c);
    }
}

/// Guards said as the step's have at the moved point the values that the card's have at its own.
proof fn lemma_guards_stay(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, c: int)
    requires
        pt.len() > 0,
        forall|k: int| 0 <= k < gs.len() ==> affine_counts_plainly(#[trigger] gs[k]),
    ensures
        ({
            let (p2, g2) = (step_point(pt, c), Seq::new(gs.len(), |k: int| moved_affine(gs[k], c)));
            guards_defined(m, args, p2, g2) == guards_defined(m, args, pt, gs) && guards_hold(
                m,
                args,
                p2,
                g2,
            ) == guards_hold(m, args, pt, gs)
        }),
{
    let (p2, g2) = (step_point(pt, c), Seq::new(gs.len(), |k: int| moved_affine(gs[k], c)));
    assert forall|k: int| 0 <= k < gs.len() implies #[trigger] eval_affine(m, args, pt, gs[k])
        == eval_affine(m, args, p2, g2[k]) by {
        assert(affine_counts_plainly(gs[k]));
        lemma_moved_affine(m, args, pt, gs[k], c);
    }
    assert forall|k: int| 0 <= k < gs.len() implies eval_affine(m, args, pt, gs[k])
        == #[trigger] eval_affine(m, args, p2, g2[k]) by {
        assert(eval_affine(m, args, pt, gs[k]) == eval_affine(m, args, p2, g2[k]));
    }
}

/// The fact `f2` is `f` with `t - c` for the token everywhere; how many tokens each speaks of is
/// left open.
#[verifier::opaque]
spec fn moved_but_rows(f: MemAssert, f2: MemAssert, c: int) -> bool {
    match (f, f2) {
        (
            MemAssert::AllHold { rank, bounds, guards, conclusion },
            MemAssert::AllHold { rank: rank2, bounds: bounds2, guards: guards2, conclusion: end2 },
        ) => {
            &&& 0 < rank && bounds.len() == rank && rank2 == rank && bounds2.len() == rank
            &&& forall|k: int|
                1 <= k < bounds.len() ==> counts_no_token(#[trigger] bounds[k]) && bounds2[k]
                    == bounds[k]
            &&& guards2 == Seq::new(guards.len(), |k: int| moved_affine(guards[k], c))
            &&& forall|k: int| 0 <= k < guards.len() ==> affine_counts_plainly(#[trigger] guards[k])
            &&& affine_counts_plainly(conclusion) && end2 == moved_affine(conclusion, c)
        },
        _ => false,
    }
}

/// Where each token of `f`, moved, is a token of `f2`, the one gives the other.
proof fn lemma_moved_fact(m: Mem, args: Args, f: MemAssert, f2: MemAssert, c: int)
    requires
        moved_but_rows(f, f2, c),
        int_fact_holds(m, args, f2),
        forall|pt: Point| #[trigger]
            in_box(args, pt, f->AllHold_rank, f->AllHold_bounds) ==> (eval_linear(
                args,
                step_point(pt, c),
                f2->AllHold_bounds[0],
            ) matches Some(b) && 0 <= pt[0] + c < b),
    ensures
        int_fact_holds(m, args, f),
{
    reveal(moved_but_rows);
    let (rank, bounds, guards, end) = (
        f->AllHold_rank,
        f->AllHold_bounds,
        f->AllHold_guards,
        f->AllHold_conclusion,
    );
    let bounds2 = f2->AllHold_bounds;
    assert forall|pt: Point| #[trigger] in_box(args, pt, rank, bounds) implies guards_defined(
        m,
        args,
        pt,
        guards,
    ) && (guards_hold(m, args, pt, guards) ==> (eval_affine(m, args, pt, end) matches Some(y) && y
        >= 0)) by {
        let p2 = step_point(pt, c);
        lemma_bounds_stay(args, pt, bounds, c);
        assert(in_box(args, p2, rank, bounds2)) by {
            assert forall|k: int|
                #![trigger eval_linear(args, p2, bounds2[k])]
                0 <= k < rank implies match eval_linear(args, p2, bounds2[k]) {
                Some(b) => 0 <= p2[k] < b,
                None => false,
            } by {
                if k > 0 {
                    assert(bounds2[k] == bounds[k]);
                    assert(eval_linear(args, pt, bounds[k]) is Some);
                }
            }
        }
        lemma_all_at(m, args, f2, p2);
        lemma_guards_stay(m, args, pt, guards, c);
        lemma_moved_affine(m, args, pt, end, c);
    }
}

/// **A fact about the step's tokens says the same of the card's.**
pub proof fn lemma_fact_part(
    m: Mem,
    args: Args,
    f: MemAssert,
    f2: MemAssert,
    x: CardTokens,
    some: bool,
)
    requires
        fact_as_step(f, f2, x),
        int_fact_holds(m, args, rows_fact(x, some)),
        int_fact_holds(m, args, f2),
    ensures
        int_fact_holds(m, args, f),
{
    reveal(fact_as_step);
    assert(moved_but_rows(f, f2, x.c)) by {
        reveal(moved_but_rows);
    }
    let (rank, bounds, bounds2) = (f->AllHold_rank, f->AllHold_bounds, f2->AllHold_bounds);
    assert forall|pt: Point| #[trigger] in_box(args, pt, rank, bounds) implies (eval_linear(
        args,
        step_point(pt, x.c),
        bounds2[0],
    ) matches Some(b) && 0 <= pt[0] + x.c < b) by {
        assert(eval_linear(args, pt, bounds[0]) is Some);
        lemma_token_bound(args, pt, x.own);
        lemma_rows_say(m, args, x, some);
        lemma_token_bound(args, step_point(pt, x.c), x.step);
    }
    lemma_moved_fact(m, args, f, f2, x.c);
}

/// **The fact `f2` speaks of rows 0 to `c + n`, and `f` of the last `n` of them**: it counts its
/// row `t` as `t + c`, and `f2` has `t - c` for it.
#[verifier::opaque]
pub open spec fn fact_from_row(f: MemAssert, f2: MemAssert, c: int, n: int) -> bool {
    match (f, f2) {
        (
            MemAssert::AllHold { rank, bounds, guards, conclusion },
            MemAssert::AllHold { rank: rank2, bounds: bounds2, guards: guards2, conclusion: end2 },
        ) => {
            &&& c >= 0 && rank == 1 && rank2 == 1
            &&& bounds == seq![linear_sum(n, seq![])] && bounds2 == seq![linear_sum(c + n, seq![])]
            &&& guards2 == Seq::new(guards.len(), |k: int| moved_affine(guards[k], c))
            &&& forall|k: int| 0 <= k < guards.len() ==> affine_counts_plainly(#[trigger] guards[k])
            &&& affine_counts_plainly(conclusion) && end2 == moved_affine(conclusion, c)
        },
        _ => false,
    }
}

/// **A fact about rows 0 to `c + n` says the same of the last `n` of them.**
pub proof fn lemma_fact_from_row(m: Mem, args: Args, f: MemAssert, f2: MemAssert, c: int, n: int)
    requires
        fact_from_row(f, f2, c, n) && int_fact_holds(m, args, f2),
    ensures
        int_fact_holds(m, args, f),
{
    reveal(fact_from_row);
    assert(moved_but_rows(f, f2, c)) by {
        reveal(moved_but_rows);
    }
    let bounds = f->AllHold_bounds;
    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, bounds) implies (eval_linear(
        args,
        step_point(pt, c),
        f2->AllHold_bounds[0],
    ) matches Some(b) && 0 <= pt[0] + c < b) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
        assert(eval_linear(args, pt, bounds[0]) == Some(n));
        assert(eval_linear(args, step_point(pt, c), linear_sum(c + n, seq![])) == Some(c + n));
    }
    lemma_moved_fact(m, args, f, f2, c);
}

/// **A fact about the card's tokens is the step's fact at those tokens.**
pub proof fn lemma_fact_whole(m: Mem, args: Args, f: MemAssert, f2: MemAssert, x: CardTokens)
    requires
        fact_as_step(f, f2, x),
        int_fact_holds(m, args, f),
        args.ints.contains_key(x.own),
    ensures
        holds_on_card(m, args, f2, x),
{
    reveal(fact_as_step);
    reveal(holds_on_card);
    let (rank, bounds, guards, end) = (
        f->AllHold_rank,
        f->AllHold_bounds,
        f->AllHold_guards,
        f->AllHold_conclusion,
    );
    let bounds2 = f2->AllHold_bounds;
    assert forall|pt: Point|
        pt.len() > 0 && x.c <= pt[0] < x.c + args.ints[x.own] implies #[trigger] holds_at(
        m,
        args,
        f2,
        pt,
    ) by {
        reveal(holds_at);
        if in_box(args, pt, rank, bounds2) {
            // The card's own token there is `pt[0] - c`.
            let own = step_point(pt, -x.c);
            assert(step_point(own, x.c) =~= pt);
            lemma_token_bound(args, own, x.own);
            lemma_bounds_stay(args, own, bounds, x.c);
            assert(in_box(args, own, rank, bounds)) by {
                assert forall|k: int|
                    #![trigger eval_linear(args, own, bounds[k])]
                    0 <= k < rank implies match eval_linear(args, own, bounds[k]) {
                    Some(b) => 0 <= own[k] < b,
                    None => false,
                } by {
                    if k > 0 {
                        assert(bounds2[k] == bounds[k]);
                        assert(eval_linear(args, pt, bounds2[k]) is Some);
                        assert(eval_linear(args, step_point(own, x.c), bounds[k]) == eval_linear(
                            args,
                            own,
                            bounds[k],
                        ));
                    }
                }
            }
            lemma_all_at(m, args, f, own);
            lemma_guards_stay(m, args, own, guards, x.c);
            lemma_moved_affine(m, args, own, end, x.c);
        }
    }
}

/// **A fact that is carried to a unit holds where the unit starts**, in every invocation of a run,
/// though an earlier unit left it.
pub proof fn lemma_carried_holds(d: Deployment, st: PlanInvocation, u: int, f: MemAssert)
    requires
        invocation_physical(d, st),
        0 <= u < st.units.len(),
        carried_to(d, st.plan, u, f),
    ensures
        int_fact_holds(entry(st.units[u]), st.args, f),
{
    reveal(invocation_physical);
    reveal(carried_to);
    let s = choose|s: IntFactSource| #[trigger]
        fact_live_at(s, u) && forall|args: Args| #[trigger]
            args_ok(d, st.plan, args) ==> int_quiet_from(d, st.plan, args, s, u, f);
    assert(args_ok(d, st.plan, st.args));
    lemma_int_mem_at(d, st, s, u, f);
    assert(mem_at(st, u) == entry(st.units[u])) by {
        reveal(mem_at);
    }
}

/// **`fact_from_row` as data**: the fact `f` of a fixed number of rows, from row `c` on, said of
/// all rows up to its last. `None`: it has another form.
pub fn say_from_row(f: &AssertData, c: i64) -> (r: Option<AssertData>)
    ensures
        r matches Some(f2) ==> exists|n: int| #[trigger]
            fact_from_row(f.den(), f2.den(), c as int, n),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = f else {
        return None;
    };
    if c < 0 || *rank != 1 || bounds.len() != 1 {
        return None;
    }
    let n = bounds[0].constant;
    let rows = linear_data(n, Vec::new());
    if !linear_eq(&bounds[0], &rows) {
        return None;
    }
    let all = linear_data(c.checked_add(n)?, Vec::new());
    let f2 = AssertData::AllHold {
        rank: 1,
        bounds: vec![all],
        guards: move_affines(guards, c)?,
        conclusion: move_affine(conclusion, c)?,
    };
    proof {
        reveal(fact_from_row);
        reveal(AssertData::den);
        let none = Seq::<(int, Var)>::empty();
        assert(linears_den(bounds@) =~= seq![linear_sum(n as int, none)]) by {
            assert(rows.den().terms =~= none && rows.den().stride_terms =~= Seq::empty());
            assert(rows.den() == linear_sum(n as int, none));
        }
        assert(linears_den(f2->AllHold_bounds@) =~= seq![linear_sum(c + n, none)]) by {
            assert(all.den().terms =~= none && all.den().stride_terms =~= Seq::empty());
        }
        assert(fact_from_row(f.den(), f2.den(), c as int, n as int));
    }
    Some(f2)
}

} // verus!

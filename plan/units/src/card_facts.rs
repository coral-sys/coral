//! **What a GPU's unit knows of a paged read, said as the step's**, at each token that the unit
//! has. The unit starts with facts about the tables of the step, which hold as they stand, and with
//! facts about each of its own tokens, which said as the step's (`moved_tokens::fact_as_step`) hold
//! at those tokens and say nothing of another GPU's (`fact_known`). Together they give the read's
//! facts as far as one of its tokens needs them (`lemma_held_on_card`,
//! `read_at_token::ReadForm::held_at`).
use crate::paged_read::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::read_at_token::*;
use crate::read_points::*;
#[cfg(verus_keep_ghost)]
use crate::request_tokens::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::moved_tokens::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The fact `a` holds, or it is one about each token of the step and holds at the unit's.
// verus-lint: allow(no-new-open-spec): two cases of one fact
pub open spec fn fact_known(m: Mem, args: Args, a: MemAssert, y: CardTokens) -> bool {
    fact_holds(m, args, a) || holds_on_card(m, args, a, y) && (a matches MemAssert::AllHold {
        rank,
        bounds,
        ..
    } && rank > 0 && bounds[0] == parameter_plus(y.step, 0))
}

/// So it is with each fact of `pre`: what is known of the facts of a unit said as the step's.
#[verifier::opaque]
pub open spec fn facts_known(m: Mem, args: Args, pre: Seq<AssertData>, y: CardTokens) -> bool {
    args.ints.contains_key(y.own) && forall|i: int|
        0 <= i < pre.len() ==> fact_known(m, args, (#[trigger] pre[i]).den(), y)
}

// ---------------------------------------------------------------- Proofs
/// A known fact that does not speak of each token of the step holds.
proof fn lemma_known_step(m: Mem, args: Args, pre: Seq<AssertData>, y: CardTokens, a: MemAssert)
    requires
        facts_known(m, args, pre, y) && has_fact(pre, a),
        a matches MemAssert::AllHold { rank, bounds, .. } && (rank == 0 || bounds[0]
            != parameter_plus(y.step, 0)),
    ensures
        fact_holds(m, args, a),
{
    reveal(facts_known);
    reveal(has_fact);
    let i = choose|i: int| 0 <= i < pre.len() && #[trigger] pre[i].den() == a;
    assert(fact_known(m, args, pre[i].den(), y));
}

/// **A known fact holds at each point whose token is one of the unit's.**
proof fn lemma_known_on_card(m: Mem, args: Args, pre: Seq<AssertData>, y: CardTokens, a: MemAssert)
    requires
        facts_known(m, args, pre, y) && has_fact(pre, a) && a is AllHold,
    ensures
        holds_on_card(m, args, a, y),
{
    reveal(facts_known);
    reveal(has_fact);
    let i = choose|i: int| 0 <= i < pre.len() && #[trigger] pre[i].den() == a;
    assert(fact_known(m, args, pre[i].den(), y));
    if fact_holds(m, args, a) {
        reveal(holds_on_card);
        assert forall|pt: Point|
            pt.len() > 0 && y.c <= pt[0] < y.c + args.ints[y.own] implies #[trigger] holds_at(
            m,
            args,
            a,
            pt,
        ) by {
            reveal(holds_at);
            if in_box(args, pt, a->AllHold_rank, a->AllHold_bounds) {
                lemma_all_at(m, args, a, pt);
            }
        }
    }
}

// ---------------------------------------------------------------- What holds at the unit's tokens
/// The facts on the tables of the step hold.
proof fn lemma_step_facts(
    m: Mem,
    args: Args,
    pre: Seq<AssertData>,
    ps: Seq<Ivl>,
    x: ReadForm,
    y: CardTokens,
)
    requires
        facts_known(m, args, pre, y),
        x.facts(pre, ps) && params_in(args, ps),
        ParamId(x.r.s as nat) != y.step,
    ensures
        x.by_positions().held(m, args),
{
    let step = parameter_plus(y.step, 0);
    assert(step.terms.len() == 1 && step.terms[0] == (1int, Var::Param(y.step)));
    assert(lin_c(x.r.n).terms.len() == 0);
    assert(scaled_param(1, x.r.s).terms[0] == (1int, Var::Param(ParamId(x.r.s as nat))));
    reveal(ReadForm::facts);
    lemma_known_step(m, args, pre, y, x.r.grows());
    lemma_known_step(m, args, pre, y, x.starts_low());
    lemma_known_step(m, args, pre, y, x.starts_end());
    lemma_known_step(m, args, pre, y, x.len_high());
    lemma_known_step(m, args, pre, y, x.len_low());
    reveal(params_in);
    assert(within(args.ints[ParamId(x.r.s as nat)], ps[x.r.s as int]));
    assert(within(args.ints[ParamId(x.token_count_param as nat)], ps[x.token_count_param as int]));
    reveal(ReadForm::held);
    reveal(ReadForm::ends_held);
}

/// A fact over the step's tokens and their requests, at a token of the unit and its request.
proof fn lemma_own_token_fact(
    m: Mem,
    args: Args,
    x: ReadForm,
    c: Affine,
    y: CardTokens,
    at: (int, int),
)
    requires
        holds_on_card(m, args, x.for_tokens(Seq::empty(), c), y),
        x.by_positions().held(m, args),
        args.ints.contains_key(y.own) && y.c <= at.0 < y.c + args.ints[y.own],
        0 <= at.0 < x.live(args) && x.request_of(m, args, at.0, at.1),
    ensures
        eval_affine(m, args, seq![at.0, at.1], c) matches Some(v) && v >= 0,
{
    let (pt, f) = (seq![at.0, at.1], x.for_tokens(Seq::empty(), c));
    lemma_held_params(m, args, x.by_positions());
    lemma_param_at(args, pt, 1, x.token_count_param as nat);
    lemma_param_at(args, pt, 1, x.r.s as nat);
    assert(in_box(args, pt, 2, f->AllHold_bounds)) by {
        reveal(in_box);
    }
    lemma_own_token(m, args, x, at.0, at.1);
    assert(f->AllHold_guards =~= x.own_token());
    assert(holds_at(m, args, f, pt)) by {
        reveal(holds_on_card);
    }
    reveal(holds_at);
}

/// The word of a token of the unit is 0 or more.
proof fn lemma_own_closed_low(m: Mem, args: Args, x: ReadForm, w: ClosedAt, y: CardTokens, t: int)
    requires
        holds_on_card(m, args, x.closed_low(w), y),
        x.by_positions().held(m, args),
        args.ints.contains_key(y.own) && y.c <= t < y.c + args.ints[y.own],
        0 <= t < x.live(args),
    ensures
        entry(m, args, w.closed, t) matches Some(v) && v >= 0,
{
    let (pt, f, a) = (seq![t], x.closed_low(w), table(w.closed, 0, 0));
    lemma_held_params(m, args, x.by_positions());
    lemma_param_at(args, pt, 1, x.token_count_param as nat);
    assert(in_box(args, pt, 1, f->AllHold_bounds)) by {
        reveal(in_box);
    }
    assert(guards_hold(m, args, pt, Seq::empty())) by {
        reveal(guards_hold);
    }
    assert(holds_at(m, args, f, pt)) by {
        reveal(holds_on_card);
    }
    reveal(holds_at);
    lemma_one_word_at(m, args, pt, lin_c(0), 1, a);
    lemma_const_at(args, pt, 0);
    lemma_table_at(m, args, pt, w.closed, 0, 0);
}

/// **The read's facts hold as far as a token of the unit needs them**: of `pre`, those about the
/// tables of the step hold, and those about each token of the step hold at the unit's tokens.
pub proof fn lemma_held_on_card(
    m: Mem,
    args: Args,
    x: ReadForm,
    pre: Seq<AssertData>,
    ps: Seq<Ivl>,
    y: CardTokens,
    t: int,
)
    requires
        facts_known(m, args, pre, y),
        x.facts(pre, ps) && params_in(args, ps),
        ParamId(x.r.s as nat) != y.step,
        args.ints.contains_key(y.own) && y.c <= t < y.c + args.ints[y.own],
        0 <= t < x.live(args),
    ensures
        x.held_at(m, args, t),
{
    lemma_step_facts(m, args, pre, ps, x, y);
    reveal(ReadForm::held_at);
    if let Some(w) = x.ends {
        let (one, more) = (x.whole_blocks(w), x.no_block_more(w));
        assert(w.block >= 2 && has_fact(pre, x.closed_low(w)) && has_fact(
            pre,
            x.for_tokens(Seq::empty(), one),
        ) && has_fact(pre, x.for_tokens(Seq::empty(), more))) by {
            reveal(ReadForm::facts);
            reveal(ReadForm::ends_facts);
        }
        lemma_known_on_card(m, args, pre, y, x.closed_low(w));
        lemma_known_on_card(m, args, pre, y, x.for_tokens(Seq::empty(), one));
        lemma_known_on_card(m, args, pre, y, x.for_tokens(Seq::empty(), more));
        lemma_own_closed_low(m, args, x, w, y, t);
        reveal(ReadForm::closed_at);
        assert forall|q: int| #[trigger] x.request_of(m, args, t, q) implies {
            &&& eval_affine(m, args, seq![t, q], one) matches Some(v) && v >= 0
            &&& eval_affine(m, args, seq![t, q], more) matches Some(v) && v >= 0
        } by {
            lemma_own_token_fact(m, args, x, one, y, (t, q));
            lemma_own_token_fact(m, args, x, more, y, (t, q));
        }
    }
}

} // verus!

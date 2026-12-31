//! **A paged read of a GPU's unit, asked of the unit said as the step's** (`unit::unit_as_step`): a
//! point of the unit's own view is one of the said view, `c` tokens further (`lemma_point_said`),
//! and what the said unit starts with is known at each token that the unit has
//! (`lemma_said_facts`), so the read has all that it asks of such a token
//! (`card_facts::lemma_held_on_card`).
//!
//! The query starts and the lengths are the step's, so their facts hold whole. How many blocks are
//! closed is counted in a table of the GPU's own: its facts are the card's, said as the step's, and
//! say nothing of a token of another GPU.
#[cfg(verus_keep_ghost)]
use super::facts::*;
#[cfg(verus_keep_ghost)]
use super::unit::{carried_to, unit_as_step};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::moved_tokens::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::card_facts::{fact_known, facts_known};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **What the first event of a unit said as the step's starts with is known where the unit
/// starts**: whole, or at the tokens that the unit has.
pub proof fn lemma_said_facts(
    dx: DeploymentData,
    st: PlanInvocation,
    u: int,
    ks: (ContractData, BindingData),
    x: CardTokens,
)
    requires
        invocation_physical(dx.den(), st) && args_ok(dx.den(), st.plan, st.args),
        0 <= u < st.units.len() && st.args.ints.contains_key(x.own),
        unit_as_step(dx, st.plan as int, u, ks, x) && ks.0.events@.len() > 0,
    ensures
        facts_known(entry(st.units[u]), st.args, ks.0.events@[0].int_pre@, x),
{
    let (dd, q, m) = (dx.den(), st.plan, entry(st.units[u]));
    let pre = ks.0.events@[0].int_pre@;
    reveal(unit_as_step);
    assert forall|i: int| 0 <= i < pre.len() implies fact_known(
        m,
        st.args,
        (#[trigger] pre[i]).den(),
        x,
    ) by {
        let f2 = ks.0.events@[0].int_pre@[i].den();
        if carried_to(dd, q, u, f2) {
            lemma_carried_holds(dd, st, u, f2);
        } else {
            let f = choose|f: MemAssert| #[trigger]
                carried_to(dd, q, u, f) && fact_as_step(f, f2, x);
            lemma_carried_holds(dd, st, u, f);
            lemma_fact_whole(m, st.args, f, f2, x);
            reveal(fact_as_step);
        }
    }
    reveal(facts_known);
}

/// The fact that a unit's tokens are tokens of the step holds where the unit starts.
pub proof fn lemma_rows_carried(dd: Deployment, st: PlanInvocation, u: int, x: CardTokens) -> (some:
    bool)
    requires
        invocation_physical(dd, st) && args_ok(dd, st.plan, st.args),
        0 <= u < st.units.len(),
        has_tokens(dd, st.plan, u, x),
    ensures
        int_fact_holds(entry(st.units[u]), st.args, rows_fact(x, some)),
{
    reveal(has_tokens);
    let q = st.plan;
    let (more, some) = choose|more: Seq<(MemAssert, IntFactSource)>, some: bool| #[trigger]
        crate::words_live::all_live(more, u) && crate::words_live::facts_of(more) == seq![
            #[trigger] rows_fact(x, some),
        ] && forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> facts_quiet(dd, q, args, u, more);
    let (f, s) = more[0];
    assert(crate::words_live::facts_of(more).len() == 1 && crate::words_live::facts_of(more)[0]
        == f);
    assert(fact_live_at(s, u)) by {
        reveal(crate::words_live::all_live);
    }
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies int_quiet_from(
        dd,
        q,
        args,
        s,
        u,
        f,
    ) by {
        assert(facts_quiet(dd, q, args, u, more));
        reveal(facts_quiet);
        assert(int_quiet_from(dd, q, args, more[0].1, u, more[0].0));
    }
    assert(carried_to(dd, q, u, f)) by {
        reveal(carried_to);
    }
    lemma_carried_holds(dd, st, u, f);
    some
}

/// **A unit that has `n` tokens of the step from token `x.c` on**: the step has at least `x.c + n`.
pub proof fn lemma_items_of_step(dd: Deployment, st: PlanInvocation, u: int, x: CardTokens, n: int)
    requires
        invocation_physical(dd, st) && args_ok(dd, st.plan, st.args),
        0 <= u < st.units.len() && has_tokens(dd, st.plan, u, x),
        eval_linear(st.args, Seq::empty(), contract_of(dd, st.plan, u).items.linear) == Some(n) && 0
            < n,
    ensures
        eval_linear(st.args, Seq::empty(), all_tokens(x).linear) matches Some(m) && x.c + n <= m,
{
    let some = lemma_rows_carried(dd, st, u, x);
    reveal(has_tokens);
    lemma_token_bound(st.args, Seq::empty(), x.own);
    lemma_token_bound(st.args, Seq::empty(), x.step);
    lemma_rows_say(entry(st.units[u]), st.args, x, some);
}

/// **A point of a view is one of the view said as the step's, `x.c` tokens further**, and its token
/// is one that the GPU has.
pub proof fn lemma_point_said(
    m: Mem,
    args: Args,
    r: (View, TargetName),
    r2: (View, TargetName),
    x: CardTokens,
    some: bool,
    pt: Point,
)
    requires
        said_as_step(r, r.0.guards, r2, x),
        int_fact_holds(m, args, rows_fact(x, some)),
        point_ok(m, args, r.0, pt),
    ensures
        pt.len() == r.0.rank && point_ok(m, args, r2.0, step_point(pt, x.c)),
        args.ints.contains_key(x.own) && 0 <= pt[0] < args.ints[x.own],
        args.ints.contains_key(x.step) && x.c >= 0 && pt[0] + x.c < args.ints[x.step],
{
    reveal(point_ok);
    let v = r.0;
    assert(v.rank > 0 && v.bounds.len() == v.rank && v.bounds[0] == parameter_plus(x.own, 0) && x.c
        >= 0) by {
        reveal(said_as_step);
    }
    assert(pt.len() == v.rank && (eval_linear(args, pt, v.bounds[0]) matches Some(b) && 0 <= pt[0]
        < b)) by {
        reveal(in_box);
    }
    lemma_token_bound(args, pt, x.own);
    lemma_rows_say(m, args, x, some);
    lemma_point_in_step(args, r, v.guards, r2, x, pt);
    lemma_guards_move(m, args, r, v.guards, r2, x, pt);
}

} // verus!

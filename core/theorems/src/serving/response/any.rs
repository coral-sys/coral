//! **What one client read is its answer by every measure of what is an acceptable result**
//! (`theorem_client_answered`): `theorem_one_client` once for the trace and once for the trace by
//! each relation that fits, of which the claim holds as well (`theorem_release_any`). And all
//! clients have theirs on one valuation in common (`theorem_clients_answered`), by
//! `theorem_all_clients`.
#[cfg(verus_keep_ghost)]
use super::join::{theorem_all_clients, theorem_one_client};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{claimed_by_any, fits, judged_by};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{
    all_answered, all_answered_by_any, is_answer_so_far, answered_by_any,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{all_clients_on, graph_fits, one_client};
use coral_spec::serving::any_relation::Accepts;
use coral_spec::serving::session::ItemV;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{kernel_assumption, run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{client_may_have_read, one_word_place};
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
use vstd::prelude::*;

verus! {

/// By the trace's own relation, in every run at once.
proof fn lemma_answered(t: SessionTrace, q: ReqId, items: Seq<ItemV>)
    requires
        release_claim(t) && client_may_have_read(t, q, items),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
    ensures
        is_answer_so_far(t, q, items),
{
    assert forall|w: Served| #[trigger]
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ) implies one_client(t, w, q, items) by {
        theorem_one_client(t, w, q, items);
    }
    reveal(is_answer_so_far);
}

/// The trace by another relation has what the two theorems ask: the claim, and rules that fit the
/// graph.
proof fn lemma_judged(t: SessionTrace, rel: Accepts)
    requires
        claimed_by_any(t) && fits(t, rel),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
    ensures
        ({
            let t2 = judged_by(t, rel);
            release_claim(t2) && forall|k: int| #[trigger]
                t2.opened.rules.contains_key(k) ==> graph_fits(
                    t2.opened.d,
                    t2.opened.rules[k].links,
                )
        }),
{
    let t2 = judged_by(t, rel);
    assert(release_claim(t2)) by {
        reveal(claimed_by_any);
    }
    assert forall|k: int| #[trigger] t2.opened.rules.contains_key(k) implies graph_fits(
        t2.opened.d,
        t2.opened.rules[k].links,
    ) by {
        assert(t.opened.rules.contains_key(k));
    }
}

/// **The output of a client is its answer by every relation that fits**, if the claim holds by
/// each.
pub proof fn theorem_client_answered(t: SessionTrace, q: ReqId, items: Seq<ItemV>)
    requires
        release_claim(t) && claimed_by_any(t) && client_may_have_read(t, q, items),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
    ensures
        answered_by_any(t, q, items),
{
    lemma_answered(t, q, items);
    assert forall|rel: Accepts| #[trigger] fits(t, rel) implies is_answer_so_far(
        judged_by(t, rel),
        q,
        items,
    ) by {
        let t2 = judged_by(t, rel);
        lemma_judged(t, rel);
        assert(client_may_have_read(t2, q, items)) by {
            reveal(client_may_have_read);
        }
        lemma_answered(t2, q, items);
    }
    assert(one_word_place(t.opened)) by {
        reveal(release_claim);
    }
    reveal(answered_by_any);
}

/// All clients of the trace, by its own relation: in every run at once.
proof fn lemma_all_answered(t: SessionTrace)
    requires
        release_claim(t),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
    ensures
        all_answered(t),
{
    assert forall|w: Served| #[trigger]
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r) implies exists|
        env: Env,
    | #[trigger]
        all_clients_on(t, w, env) by {
        let env = theorem_all_clients(t, w);
        assert(all_clients_on(t, w, env));
    }
    reveal(all_answered);
}

/// **The outputs of all clients lie, in each run, on one valuation in common, by every relation
/// that fits**, if the claim holds by each.
pub proof fn theorem_clients_answered(t: SessionTrace)
    requires
        release_claim(t) && claimed_by_any(t),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
    ensures
        all_answered_by_any(t),
{
    lemma_all_answered(t);
    assert forall|rel: Accepts| #[trigger] fits(t, rel) implies all_answered(judged_by(t, rel)) by {
        lemma_judged(t, rel);
        lemma_all_answered(judged_by(t, rel));
    }
    assert(one_word_place(t.opened)) by {
        reveal(release_claim);
    }
    reveal(all_answered_by_any);
}

} // verus!

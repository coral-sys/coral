//! **No call of a session computes an item that its record does not list**
//! (`execution::session::computed_items_listed`), for the release claim of the session's trace. It
//! speaks of the trace alone, so any one run that the trace can be gives it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::clauses::{lemma_names_right_at, names_right, records_right};
use super::super::released::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::in_session::{lemma_rows_listed, lemma_steps_listed_once, names_recorded},
    names::plan_takes::plan_takes,
    opened_ok::{keys_opened, opened_ok},
    path::groups::path_state,
    producer::{lemma_records_args, records_args_ok},
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_plans::key_forms_ok;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, contract_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Mem;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    computed_items_listed, run_of, executions_match_trace, unit_items_listed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{plans_run, written, BodyValues};

verus! {

/// **No call of the trace computes an item that its record does not list**, from any run `w` that
/// it can be: each record, also one that failed half way, is named as its batched requests are, and
/// its arguments count them (`names_right`), and each plan opened to the kind of its records.
pub(super) proof fn lemma_rows_one_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        run_of(s.trace(pins), w),
    ensures
        computed_items_listed(s.trace(pins)),
{
    let (t, h, p, d) = (s.trace(pins), s.session(), s.path.view(), s.path.startup().served().d());
    lemma_projection(s, pins, w);
    s.lemma_trace_from(pins);
    assert(t.opened.d == d && t.submitted_invocations == h.lists.2 && w.d == d && h.lists == p.lists
        && h.opened == p.opened) by {
        reveal(trace_from);
        reveal(run_of);
    }
    assert(path_state(p, d)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(p, d);
    assert(key_forms_ok(d, h.opened.1.keys) && d == h.opened.1.raw.den() && plans_run(d, h.lists.2)
        && forall|q: int|
        0 <= q < d.plans.len() ==> plan_takes(
            d,
            h.opened.1.keys.parts,
            q as nat,
            (#[trigger] h.opened.0.spec_plans()[q]).spec_plan_invocation_kind(),
        )) by {
        reveal(opened_ok);
        reveal(keys_opened);
        reveal(run_of);
        reveal(executions_match_trace);
    }
    assert(names_right(h, w, h.lists.2.len()) && records_args_ok(w.d, w.r)) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
        reveal(records_right);
    }
    let r = w.r;
    assert(r.invocations.len() == t.submitted_invocations.len() && forall|k: int|
        0 <= k < t.submitted_invocations.len() ==> (#[trigger] t.submitted_invocations[k]).plan
            == r.invocations[k].plan && t.submitted_invocations[k].args == r.invocations[k].args)
        by {
        reveal(run_of);
        reveal(executions_match_trace);
        let b = choose|b: BodyValues|
            r.invocations == #[trigger] written(t.opened.d, t.submitted_invocations, r.trace, b);
        lemma_written_shape(t.opened.d, t.submitted_invocations, r.trace, b);
        assert forall|k: int| 0 <= k < t.submitted_invocations.len() implies (
        #[trigger] t.submitted_invocations[k]).plan == r.invocations[k].plan
            && t.submitted_invocations[k].args == r.invocations[k].args by {
            assert(written(t.opened.d, t.submitted_invocations, r.trace, b)[k].plan
                == t.submitted_invocations[k].plan);
        }
    }
    reveal(computed_items_listed);
    assert forall|k: int| 0 <= k < t.submitted_invocations.len() implies (
    #[trigger] t.submitted_invocations[k]).steps.no_duplicates() by {
        assert(names_recorded(h, r, k as nat)) by {
            reveal(names_right);
        }
        lemma_steps_listed_once(h, r, k);
    }
    assert forall|k: int, u: int, m: Mem|
        0 <= k < t.submitted_invocations.len() && 0 <= u
            < t.opened.d.plans[t.submitted_invocations[k].plan as int].units.len() && contract_of(
            t.opened.d,
            t.submitted_invocations[k].plan,
            u,
        ).body.len() > 0 implies #[trigger] unit_items_listed(
        t.opened.d,
        t.submitted_invocations[k],
        u,
        m,
    ) by {
        lemma_names_right_at(h, w, h.lists.2.len(), k as nat);
        assert(t.submitted_invocations[k].plan < d.plans.len()) by {
            reveal(plans_run);
        }
        assert(args_ok(d, t.submitted_invocations[k].plan, t.submitted_invocations[k].args)) by {
            lemma_records_args(d, r);
            assert(coral_spec::execution::plan_verifier::invocation_args_ok(d, r.invocations[k]));
        }
        assert(plan_takes(
            d,
            h.opened.1.keys.parts,
            t.submitted_invocations[k].plan,
            h.opened.0.spec_plans()[t.submitted_invocations[k].plan as int].spec_plan_invocation_kind(),
        ));
        lemma_rows_listed(h, d, r, k, u, m);
    }
}

} // verus!

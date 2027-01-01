//! **One run with a page table meets every premise of the end-to-end theorem** (`theorem_e2e`,
//! `coral-runtime-execution`): the clean run, at its last record, with the requests of `claim` and
//! the rule `ArgmaxOne`. `lemma_mini_together` gives each premise set; `lemma_mini_concludes` is
//! what the theorem then says. `joint::lemma_b1_joint` shows, for the same run, that both trusted
//! rows about host work hold.
//!
//! Two of the premises speak of integer entry facts, and here they are not met for nothing
//! (`lemma_mini_int_facts`): every record's entry states that the prefix's page word is 0, and the
//! page-table kernel of every serving record needs it.
//!
//! The lemmas take plan data, model data and one checkpoint file that say the deployment and its
//! weights (`given`). That there are such is not shown.
#[cfg(verus_keep_ghost)]
use crate::checkpoint::*;
#[cfg(verus_keep_ghost)]
use crate::claim::*;
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::e2e_parts::lemma_b1_int_carry_ok;
#[cfg(verus_keep_ghost)]
use crate::layout::b1_prefix_zero;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::place::*;
use crate::rule::*;
#[cfg(verus_keep_ghost)]
use crate::run_ingress::*;
use crate::run_with::*;
#[cfg(verus_keep_ghost)]
use crate::seal_t1::*;
#[cfg(verus_keep_ghost)]
use crate::t1_premises::lemma_b1_serve_premises;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use crate::run_with_wf::lemma_b1_rw_no_pad;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::kept::{all_alone, kept_by, lemma_kept_alone};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{output_chain_reads_own_only, group_of_one};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::checkpoint::weights_loaded;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::serves_checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::*;
use coral_runtime_execution::session::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{lemma_e2e_joined, theorem_e2e};
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::request_dependencies_and_leaves_valid;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_starts_placed, rule_place, rule_request};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::ValueId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **The given data**: plan data that says the deployment, model data that says the graph, and one
/// file with the weights.
pub open spec fn given<F: CheckpointFormat>(dd: DeploymentData, ck: Checkpoint<F>) -> bool {
    says_mini(dd) && says_checkpoint(ck)
}

/// **The integer facts are there**: the first record's entry has one, which holds before it
/// (`startup_ints_ok`), and every later record's has one, which comes from an earlier record's exit
/// (`int_carry_ok`).
pub proof fn lemma_mini_int_facts()
    ensures
        ({
            let (d, r) = (b1_deployment(), b1_run_with(true));
            &&& entry_of(d, r, 0)[6] == b1_prefix_zero() && !(b1_prefix_zero() is Stores)
            &&& startup_ints_ok(d, r) && int_carry_ok(d, r)
            &&& forall|k: int|
                0 < k < 4 ==> (#[trigger] entry_of(d, r, k))[crate::carry::b1_prefix_slot(
                    k as nat,
                ) as int] == b1_prefix_zero()
        }),
{
    lemma_b1_rw_startup_ints_ok(true);
    lemma_b1_int_carry_ok(true);
    lemma_b1_entries();
    crate::prefix_word::lemma_prefix_uses();
    crate::carry::lemma_w_lists(true, 0);
    assert forall|k: int| 0 < k < 4 implies (#[trigger] entry_of(
        b1_deployment(),
        b1_run_with(true),
        k,
    ))[crate::carry::b1_prefix_slot(k as nat) as int] == b1_prefix_zero() by {
        crate::carry::lemma_w_lists(true, k as nat);
    }
}

/// **The run meets every premise of `theorem_e2e`**, at its last record 3.
pub proof fn lemma_mini_together<F: CheckpointFormat>(dd: DeploymentData, ck: Checkpoint<F>)
    requires
        given(dd, ck),
    ensures
        ({
            let (d, r, w) = (b1_deployment(), b1_run_with(true), claim_served());
            let (pe, sem) = (b1_pe(mini_tol()), b1_sem(mini_tol()));
            &&& cut(r, 3) == r && cut_served(w, 3) == w
            &&& e2e_physical(d, r, 3)
            &&& e2e_serving(pe, sem, d, r, 3)
            &&& e2e_request_dependencies::<MiniOps, ArgmaxOne>(pe, w, ArgmaxOne, 3)
            &&& e2e_reference(pe, d) && exact_lens_all(pe.policy, d.reference_graph)
                && pad_slices_all(pe.policy, d.reference_graph, d.cert)
            &&& weights_loaded::<F, MiniNumbers>(
                d,
                r,
                ck,
            )
            // No value faulted or missed: so the claim speaks of its words. The premise about
            // kernels alone does not say it.
            &&& run_taint(sem, d, r) == ISet::<ValueId>::empty()
        }),
{
    lemma_b1_rw_fields(true);
    lemma_mini_verified();
    lemma_b1_serve_premises(mini_tol(), true);
    lemma_mini_requests();
    lemma_mini_rule_checked(dd);
    lemma_e2e_joined::<MiniOps, ArgmaxOne>(b1_pe(mini_tol()), claim_served(), ArgmaxOne);
    lemma_mini_weights_loaded(ck, true);
    lemma_b1_seal_physical();
    crate::device::lemma_b1_w_all_meet(mini_tol(), true);
    crate::device::lemma_b1_w_no_fault(mini_tol());
    coral_theorems::execution::run::run_miss::lemma_all_meet_taint(
        b1_sem(mini_tol()),
        b1_deployment(),
        b1_run_with(true),
    );
}

/// **Each client's token was computed from nothing but its own step and its prompt**
/// (`output_chain_reads_own_only`), as the release claim asks: the prompt's first step is shared by
/// the two requests, and is on the input chain of both.
pub proof fn lemma_mini_alone(dd: DeploymentData, s: nat)
    requires
        says_mini(dd),
        s == 2 || s == 3,
    ensures
        output_chain_reads_own_only(
            claim_served(),
            argmax_links(),
            claim_entry(s).req,
            seq![StepId(s)],
        ),
{
    let (w, l, h, q, c) = (
        claim_served(),
        argmax_links(),
        claim_history(),
        claim_entry(s).req,
        seq![StepId(s)],
    );
    lemma_mini_requests();
    lemma_mini_rule_checked(dd);
    lemma_b1_rw_no_pad(true);
    reveal(rule_checked);
    lemma_starts_placed(w, l);
    <ArgmaxOne as StepRule<MiniOps>>::lemma_committed_fed(&ArgmaxOne, w, h);
    assert(h[0] == claim_entry(2) && h[1] == claim_entry(3));
    assert(c[0] == StepId(s));
    assert forall|t: StepId| #[trigger] c.contains(t) <==> kept_by(h, q, t) by {
        reveal(kept_by);
        assert(h[s - 2].commit.steps[0] == StepId(s));
    }
    assert(all_alone(w.r.step_graph, c)) by {
        reveal(all_alone);
        lemma_b1_run_with(true);
        assert forall|t: StepId| #[trigger] c.contains(t) implies group_of_one(
            w.r.step_graph,
            t,
        ) by {
            assert(t == StepId(s));
        }
    }
    lemma_kept_alone(w, l, h, q, c);
}

/// **What the theorem says of the run**, each conclusion with its premises met.
pub proof fn lemma_mini_concludes<P: PageReusePolicy, F: CheckpointFormat>(
    dd: DeploymentData,
    ck: Checkpoint<F>,
)
    requires
        given(dd, ck),
    ensures
        ({
            let (d, r, w) = (b1_deployment(), b1_run_with(true), claim_served());
            let pe = b1_pe(mini_tol());
            &&& physical_safety_holds(d, r)
            &&& serve_holds(b1_sem(mini_tol()), d, r)
            &&& request_dependencies_and_leaves_valid(
                w,
                argmax_links(),
                rule_place::<MiniOps, ArgmaxOne>(ArgmaxOne),
                rule_request::<MiniOps, ArgmaxOne>(ArgmaxOne),
            )
            &&& reference_names_full(pe.policy, d.reference_graph, d.cert)
            &&& serves_checkpoint::<F, MiniNumbers>(d, r.weights, ck)
        }),
{
    lemma_mini_together(dd, ck);
    theorem_e2e::<P, MiniOps, ArgmaxOne, F, MiniNumbers>(
        b1_pe(mini_tol()),
        claim_served(),
        ArgmaxOne,
        ck,
        3,
    );
}

} // verus!

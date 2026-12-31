//! **The request's block was computed from nothing but its own two rounds and its prompt**
//! (`output_chain_reads_own_only`), of every run with the example's four steps: the load, the
//! prompt's token, and two rounds. It is what the release claim asks beside `chain_ok` of the steps
//! that a client's words come from.
use super::linked::*;
use super::world::*;
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::env::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::graph::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::kept::{all_alone, lemma_one_alone, serves_one};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::lemma_last_input_in_chain;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::output_chain_reads_own_only;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{last_input, ReqId, Served};
use vstd::prelude::*;

verus! {

/// **In every such run the chain of the two rounds stands alone**, for a request whose first output
/// step is the first round. The prompt's token is no step of the chain: it is on the request's
/// input chain.
pub proof fn lemma_one_request_alone(w: Served, rule: OneRule, q: ReqId)
    requires
        w.d == one_d() && w.r.step_graph == run_step_graph() && w.m[q].first_out == 2,
        rule_checked::<OneOps, OneRule>(one_d(), one_env(), rule),
    ensures
        output_chain_reads_own_only(
            w,
            <OneRule as DecodeSpec<OneOps>>::links(<OneRule as DecodeSpec<OneOps>>::words(&rule)),
            q,
            seq![StepId(2), StepId(3)],
        ),
{
    let (l, c) = (
        <OneRule as DecodeSpec<OneOps>>::links(<OneRule as DecodeSpec<OneOps>>::words(&rule)),
        seq![StepId(2), StepId(3)],
    );
    reveal(rule_checked);
    reveal(round_links);
    assert(c[0] == StepId(2) && c[1] == StepId(3));
    assert(parent(w.r.step_graph, StepId(2), prompt_edge()) == Some(StepId(1)));
    assert(last_input(w.r, l, w.m[q]) == Some(StepId(1)));
    lemma_last_input_in_chain(w, l, q);
    assert(serves_one(w, l, q, c)) by {
        reveal(serves_one);
        reveal(all_alone);
    }
    lemma_one_alone(w, l, q, c);
}

} // verus!

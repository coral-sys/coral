//! **The request's two tokens were computed from nothing but its own steps and its prompt**
//! (`output_chain_reads_own_only`), of every run with the example's three steps: the load, the
//! prompt's token, and the step that goes on from it. It is what the release claim asks beside
//! `chain_ok` of the steps that a client's words come from.
#[cfg(verus_keep_ghost)]
use {
    super::data::one_words,
    super::deploy::*,
    super::env::*,
    coral_decode_rules::token::rule::{lemma_token_links, token_links},
    coral_plan_ir::plugin::decode::DecodeSpec,
    coral_plan_ir::plugin::links::links_ok,
    coral_runtime_plugin::plugin::request_map::reach::kept::{
        all_alone, lemma_one_alone, serves_one,
    },
    coral_runtime_plugin::plugin::step_rule::rule_checked,
    coral_spec::execution::plan_verifier::{optimized_graph, Deployment, SemanticsEnv},
    coral_spec::model::graph::{EdgeId, StageId, Step, StepGraph, StepId},
    coral_spec::serving::session::output_chain_reads_own_only,
    coral_spec::serving::request::{ReqId, Served},
};
use super::linked::*;
use vstd::prelude::*;

verus! {

/// The example's steps: the load on stage 2; the prompt's one token; and the step after it. Each
/// reads the weights over edge 1.
pub open spec fn one_step_graph() -> StepGraph {
    let load = IMap::empty().insert(EdgeId(1), StepId(0));
    StepGraph {
        steps: seq![
            Step { stage: StageId(2), parents: IMap::empty(), last: StepId(0) },
            Step { stage: StageId(0), parents: load, last: StepId(1) },
            Step { stage: StageId(0), parents: load.insert(EdgeId(0), StepId(1)), last: StepId(2) },
        ],
        group: EdgeId(0),
    }
}

/// The rule's links, of any deployment that it was checked against.
proof fn lemma_one_links(d: Deployment, pe: SemanticsEnv, rule: OneRule)
    requires
        rule.words() == one_words() && rule_checked::<OneOps, OneRule>(d, pe, rule),
    ensures
        OneRule::links(rule.words()) == token_links(one_words()) && links_ok(
            optimized_graph(d),
            token_links(one_words()),
        ),
{
    reveal(rule_checked);
    rule.lemma_reads();
}

/// The three steps serve one request.
proof fn lemma_one_steps(w: Served, q: ReqId, c: Seq<StepId>)
    requires
        w.r.step_graph == one_step_graph() && c == seq![StepId(1), StepId(2)],
    ensures
        serves_one(w, token_links(one_words()), q, c),
{
    lemma_token_links(one_words());
    assert(c[0] == StepId(1) && c[1] == StepId(2));
    reveal(serves_one);
    reveal(all_alone);
}

/// **In every such run the chain of the two steps stands alone**, whatever request `q` it is of.
pub proof fn lemma_one_request_alone(w: Served, rule: OneRule, q: ReqId)
    requires
        w.d == one_d() && w.r.step_graph == one_step_graph(),
        rule.words() == one_words() && rule_checked::<OneOps, OneRule>(one_d(), one_env(), rule),
    ensures
        output_chain_reads_own_only(w, OneRule::links(rule.words()), q, seq![StepId(1), StepId(2)]),
{
    hide(one_d);
    let c = seq![StepId(1), StepId(2)];
    lemma_one_links(w.d, one_env(), rule);
    lemma_one_steps(w, q, c);
    lemma_one_alone(w, token_links(one_words()), q, c);
}

} // verus!

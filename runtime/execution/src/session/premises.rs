//! The conclusions of the end-to-end theorem (`serve_holds`, `physical_safety_holds`), its premise
//! sets, and `rule_checked` for the rule of a sealed deployment (`lemma_rule_checked`).
//!
//! The conclusions are exactly the ensures of `lemma_serve_holds` and `lemma_physical_safety` in
//! `coral-theorems`, which `theorem_e2e` calls on the run cut after its last finished record. The
//! premise sets are `e2e_physical`, `e2e_serving`, `e2e_request_dependencies` and `e2e_reference`:
//! each conclusion holds under its own.
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::cert_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::{lemma_links_ok_on_optimized_graph, lemma_output_alone, output_kept};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{
    device_feed_ok, joins_words, leaves_covered, links_ok, load_stage_ok, stages_ok,
    weights_loaded, word_node_ok,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::rewrite_of;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OperatorGraph, GraphNodeId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{leaf_read_with_output, reads_feed, LinksV};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::graph_fits;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeAt;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::{decode_ok, decode_spec_ok};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpList};
#[cfg(verus_keep_ghost)]
pub use coral_runtime_plugin::plugin::step_rule::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
pub use coral_spec::execution::run::physical_safety_holds;
#[cfg(verus_keep_ghost)]
pub use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::rule_requests_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{cut, unfinished_physical, unfinished_serving};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;
// The `@` of a Vec: vstd's View trait, which coral_spec::execution::memory's `View` type shadows in
// the globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{Served, requests_before_step};

verus! {

/// What physical safety needs, for a run read between records with records `0..=k` finished
/// (`unfinished_physical`): the physical half of the seal, the submitter's rules over every entry
/// made so far, records `0..=k` complete, the device facts, the arguments and ownership of the
/// whole run, and the integer carry of records `0..=k`. It contains no fact about numbers, tokens,
/// the policy or the step rule.
// verus-lint: allow(no-new-open-spec): theorem_e2e's premise set for physical safety, which callers read as stated
#[verifier::opaque]
pub open spec fn e2e_physical(d: Deployment, r: Run, k: nat) -> bool {
    &&& unfinished_physical(d, r, k)
}

/// What the serving conclusion needs, for a run read between records with records `0..=k` finished:
/// the seal, the policy check, the run's semantics and the served run up to record `k`
/// (`unfinished_serving`).
// verus-lint: allow(no-new-open-spec): theorem_e2e's premise set for serving, which callers read as stated
#[verifier::opaque]
pub open spec fn e2e_serving(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat) -> bool {
    &&& seal_data(d, pe)
    &&& policy_env_ok(pe)
    &&& env_matches(pe, sem)
    &&& unfinished_serving(sem, d, r, k)
}

/// **`rule_checked` from a sealed deployment.** It follows from the plan verifier's facts for a
/// deployment data `dd` (every decode row fits, `decode_ok`; the op ids are distinct; `dd` denotes
/// `d`; its certificate is admissible; the policy is the one that `dd`'s op rows give) and a rule
/// built from decode row `i`. The rule's words are the row's words, and the row's id names the
/// position of `R` in the decode list (`D: DecodeAt`). `Session::open` calls it with what
/// `verify_deployment` returns and how it builds its rule.
pub proof fn lemma_rule_checked<O: OpList, R: StepRule<O>, I, D: DecodeAt<O, R, I>>(
    d: Deployment,
    pe: SemanticsEnv,
    dd: DeploymentData,
    i: int,
    rule: R,
)
    requires
        decode_ok::<O, D>(dd),
        ids_distinct::<O>(),
        dd.den() == d,
        admissible_data(d.reference_graph, d.cert),
        pe.policy == operator_semantics_of::<O>(dd.policy.ops@),
        0 <= i < dd.policy.decode@.len(),
        rule.words() == attr_words(dd.policy.decode@[i].attributes@),
        // The row's id names the position of `R` in the decode list (`D: DecodeAt<O, R, I>` says
        // which type is at that position).
        D::index_of(dd.policy.decode@[i].id@) == D::pos(),
    ensures
        rule_checked::<O, R>(d, pe, rule),
{
    D::lemma_at();
    reveal(decode_ok);
    assert(decode_spec_ok::<O, D>(dd, i));
    assert(dd.den().reference_graph == dd.reference_graph.den() && dd.den().cert == cert_den(
        dd.cert@,
    ));
    let l = R::links(rule.words());
    // The links checked on the reference graph fit the optimized graph: the certificate keeps the
    // rule's output and does not slice it (`output_kept`).
    lemma_output_alone(d.reference_graph, d.cert, l);
    lemma_links_ok_on_optimized_graph(d.reference_graph, d.cert, l);
    reveal(rule_checked);
}

/// **What verified startup found about the graph and the rule is what the one-client theorem
/// requires of them** (`graph_fits`). It follows from the verified deployment and from the rule
/// that was checked against it, whose links fit the optimized graph and whose output the rewrite
/// keeps.
pub proof fn lemma_graph_opened<O: OpList, R: StepRule<O>>(d: Deployment, pe: SemanticsEnv, rule: R)
    requires
        coral_plan_verifier::verify::verified(d, pe),
        rule_checked::<O, R>(d, pe, rule),
    ensures
        graph_fits(d, R::links(rule.words())),
{
    let l = R::links(rule.words());
    assert(rewrite_of(d.cert, l.output) is Identity) by {
        reveal(rule_checked);
        let dd = choose|dd: DeploymentData|
            #![trigger dd.den()]
            dd.den() == d && pe.policy == operator_semantics_of::<O>(dd.policy.ops@) && links_ok(
                d.reference_graph,
                l,
            ) && output_kept(dd, l) && R::matches_deployment(rule.words(), dd);
        assert(d.cert == cert_den(dd.cert@));
    }
    assert(links_ok(optimized_graph(d), l)) by {
        reveal(rule_checked);
    }
    reveal(links_ok);
    reveal(stages_ok);
    reveal(device_feed_ok);
    reveal(leaves_covered);
    reveal(weights_loaded);
    reveal(load_stage_ok);
    lemma_leaf_read_with_output(optimized_graph(d), l);
}

/// The startup check of a feed edge determines who reads the input leaf: the node that joins the
/// two tokens, or a copy of it, and it reads both.
proof fn lemma_leaf_read_with_output(g: OperatorGraph, l: LinksV)
    requires
        device_feed_ok(g, l),
    ensures
        leaf_read_with_output(g, l),
{
    reveal(device_feed_ok);
    reveal(leaf_read_with_output);
    if l.feed is Some {
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
                && g.nodes[n].inputs[i].source == l.input_node implies {
            &&& g.nodes[n].inputs.len() == 2
            &&& g.nodes[n].inputs[0].source == l.input_node && is_cur(g.nodes[n].inputs[0].window)
            &&& reads_feed(g.nodes[n].inputs[1], l)
        } by {
            assert(word_node_ok(g, l, n));
            reveal(word_node_ok);
            reveal(joins_words);
        }
    }
}

/// The served run cut to its records `0..=k`: the run `cut(w.r, k)` and the request table cut to
/// its step graph (`requests_before_step`).
// verus-lint: allow(no-new-open-spec): the cut run the claim and `request_dependencies_and_leaves_valid` speak of, which callers read as stated
pub open spec fn cut_served(w: Served, k: nat) -> Served {
    Served { r: cut(w.r, k), m: requests_before_step(w.m, cut(w.r, k).step_graph.steps.len()), ..w }
}

/// The session delivers only from finished records: with `n` the length of the cut step graph,
/// every entry of `h` is of a request in the cut table (`requests_before_step(w.m, n)`: its first
/// output step is below `n`), and every step that it committed is below `n`.
// verus-lint: allow(no-new-open-spec): what the session says of its deliveries, which callers read as stated
#[verifier::opaque]
pub open spec fn delivered_upto<S>(w: Served, h: Deliveries<S>, k: nat) -> bool {
    entries_in(
        h,
        cut(w.r, k).step_graph.steps.len(),
        requests_before_step(w.m, cut(w.r, k).step_graph.steps.len()),
    )
}

/// What `request_dependencies_and_leaves_valid` needs, for a run read between records with records
/// `0..=k` finished: the run up to record `k` (`unfinished_physical`, which gives `run_wf` of the
/// cut), the request table of the cut run with the other leaves, and the rule's check against the
/// deployment. It contains no fact about kernels, numbers or the history, so a failure of such a
/// fact does not invalidate it.
// verus-lint: allow(no-new-open-spec): theorem_e2e's premise set for `request_dependencies_and_leaves_valid`, which callers read as stated
#[verifier::opaque]
pub open spec fn e2e_request_dependencies<O: OpList, R: StepRule<O>>(
    pe: SemanticsEnv,
    w: Served,
    rule: R,
    k: nat,
) -> bool {
    &&& unfinished_physical(w.d, w.r, k)
    &&& rule_requests_ok(cut_served(w, k), rule)
    &&& rule_checked::<O, R>(w.d, pe, rule)
}

/// What the reference link needs: the seal (its certificate and laws) and the policy check. No fact
/// about a run.
// verus-lint: allow(no-new-open-spec): theorem_e2e's premise set for the reference link, which callers read as stated
pub open spec fn e2e_reference(pe: SemanticsEnv, d: Deployment) -> bool {
    &&& seal_data(d, pe)
    &&& policy_env_ok(pe)
}

} // verus!

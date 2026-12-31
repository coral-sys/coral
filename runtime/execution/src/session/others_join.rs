//! **Where each stored entry fact outside the page pools comes from** (`lemma_others_sourced`): the
//! part of `stored_entries_sourced` that `sources::others_sourced` names.
//!
//! The plan verifier accepts only a few kinds of stored entry fact (`entry_kinds_known`). The paged
//! one is covered by `pages_ready`. Each other kind has its source:
//!
//! **A client input of a request** (its token, position or settings), named by a step of its own
//! record, arrives with the record (`client_inputs_arrive`). `lemma_client_inputs_arrive` proves it
//! from the record's check of its client leaves, which refuses a record if a point of the fact
//! names no step of it.
//!
//! **A value of the load step** is a weight. In the load record it is a file, which arrives
//! (`load_reads_weights`); `lemma_load_reads_weights` proves it from verified startup. In a later
//! record it is on devices, where the load put it (`weights_sourced`).
//!
//! **A value in a request's buffer part** was left there by the last record that used the buffer
//! part (`buffer_part_sources_known`). `lemma_buffer_part_sources_known` proves it from the buffer
//! part table, the homes and verified startup's check of the buffer parts
//! (`opened_plans::buffer_part::check_buffer_parts`). In a deployment without such a fact there is
//! nothing to prove.
//!
//! **An output kept on the device for the next record** (key group -4) was left there by the last
//! record that wrote the kept outputs (`kept_join::kept_sourced`, `lemma_kept_output_sourced`).
//!
//! These are the kinds of `StdStores`. **An auxiliary input of a request** (key group -5 and below)
//! was left by the record that computed it, in the unit that the batch token's word names
//! (`values_join::values_sourced`). For any other kind that the library lists, the kind itself
//! gives the source (`list_sourced`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use {
    super::cache_slots::block_everywhere,
    coral_runtime_plugin::plugin::checkpoint::served::Checkpoint,
    super::names::items::record_kind,
    super::names::kept_there::{lemma_carried_kept, lemma_kept_agree, lemma_leaf_kept},
    super::names::plan_takes::{kind_of, opened_kind},
    super::names::{
        SubmittedAs, lemma_value_steps, batched_requests_of_kind, is_value_record,
        step_across::names_over,
    },
    super::opened::{CheckedLoadPlan, lasting_off_host},
    super::opened_plans::buffer_part::buffer_parts_opened,
    super::kept_join::kept_sourced,
    super::copied_values_sourced::copied_values_sourced,
    super::opened_rule::last_pick_fact,
    super::buffer_part_sources::{
        BufferUseHistory, entry_data, kept_alike, lemma_buffer_part_sourced, buffer_part_held,
        buffer_part_source_known, buffer_part_record, step_of,
    },
    super::sources::{others_sourced, paged_entry},
    super::values_join::values_sourced,
    super::weights_sourced::{
        RunUpToInvocation, lemma_fact_stays, lemma_lasting_sourced, loads_first, weights_ready,
    },
    coral_runtime_table_checks::frame_names::kind::{
        InvocationKind, by_request, computes, has_group, in_group, is_target, stored,
    },
    coral_runtime_table_checks::frame_names::last_step::{InvocationBatch, lemma_last_step_names},
    coral_runtime_table_checks::frame_names::{
        lemma_frame_key, lemma_position_names_step, lemma_token_names, lemma_batch_token_in,
    },
    coral_runtime_table_checks::staged_facts::leaves::{
        LeafCheckInputs, client_fact, leaf_carried, leaf_earlier, leaf_fact_ok, leaf_point_ok,
        made_env,
    },
    coral_runtime_table_checks::staged_facts::params_are,
    coral_runtime_table_checks::staged_facts::record_check::{
        InvocationCheckInputs, block_checked, block_in, leaves_hold,
    },
    coral_runtime_table_checks::staged_facts::record_keys::{
        earlier_step, lemma_last_earlier_apart,
    },
    coral_runtime_runner::loader::entry::{entry_checked, fact_checked},
    coral_runtime_plugin::plugin::checkpoint::served::source_leaf,
    coral_graph_ir::data::*,
    coral_plan_ir::data::*,
    coral_plan_dataflow::entry_kinds::{entry_kinds_known, kind_known, names_own_items},
    coral_plan_dataflow::kept_covers::paged,
    coral_plan_dataflow::kept_picks::kept_pick,
    coral_runtime_table_checks::session_library::SessionLibrary,
    coral_runtime_table_checks::stores::{entry_fact, entry_there, list_sourced},
    coral_plan_dataflow::page_copies::{by_param, page_by_params},
    coral_plan_dataflow::std_stores::StdStores,
    coral_plan_dataflow::stores::StoreList,
    coral_plan_dataflow::kept_buffer_parts::{
        in_a_part, buffer_part_followed, buffer_part_form, buffer_part_param, buffer_parts_followed,
    },
    coral_plan_dataflow::kept_stated::{
        cells_on_host, kind_at, on_host, request_word, weight_file,
    },
    coral_plan_dataflow::kept_whole::{lasting, off_host},
    coral_plan_units::key_forms::{KeyParts, is_const},
    coral_plan_ir::model::{
        codecs_match, operator_graph_matches, is_weight, model_matches, weight_source_ok,
        weights_ok,
    },
    coral_plan_dataflow::param_parts::parts_kept,
    coral_plan_dataflow::proposals::{proposes, states_no_value},
    coral_plan_ir::plugin::codec::CodecList,
    coral_plan_ir::plugin::links::is_client_leaf,
    coral_plan_verifier::verify::readout_facts,
    coral_runtime_plugin::plugin::checkpoint::CheckpointFormat,
    coral_spec::execution::plan_verifier::*,
    coral_spec::optimization::preservation::{admissible_data, laws_wf, rewrite_ok},
    coral_spec::model::graph::{OperatorGraph, GraphNodeId, OpKind, StepId, base_id},
    coral_spec::optimization::rewrite::{RewriteCert, rewrite_of},
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::{
    lemma_admissible_rewrites_ok, lemma_classify, lemma_derive_fields, lemma_reference_node_kept,
    lemma_rewire,
};
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::run::unfinished_run::*, coral_theorems::execution::run::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the join takes
/// **The load record reads weights only**: each stored entry fact of record 0 is about a weight
/// leaf, which arrives there.
#[verifier::opaque]
pub open spec fn load_reads_weights(d: Deployment, r: Run) -> bool {
    forall|x: int|
        0 <= x < entry_of(d, r, 0).len() && (#[trigger] entry_of(d, r, 0)[x]) is Stores
            ==> is_ingress_assert(d, entry_of(d, r, 0)[x]) && !input_node(
            d,
            assert_node(entry_of(d, r, 0)[x]),
        )
}

/// **Each client input of a request that an entry fact of records 1 to `k` states as stored, under
/// a key of the record's own steps and outside the pages, arrives with the record.**
#[verifier::opaque]
pub open spec fn client_inputs_arrive(dx: DeploymentData, r: Run, k: nat) -> bool {
    forall|n: int, x: int|
        0 < n <= k && n < r.invocations.len() && 0 <= x
            < dx.plans@[r.invocations[n].plan as int].entry@.len() && request_word(
            dx,
            r.invocations[n].plan as int,
            #[trigger] entry_data(dx, r, n, x),
        ) && names_own_items(dx, r.invocations[n].plan as int, entry_data(dx, r, n, x)) && !paged(
            entry_data(dx, r, n, x),
        ) ==> is_ingress_assert(dx.den(), entry_of(dx.den(), r, n)[x]) && arrives(
            dx.den(),
            r,
            n,
            entry_of(dx.den(), r, n)[x],
        )
}

/// **Each value in a request's buffer part that an entry fact of records 1 to `k` reads has the
/// parts of its source** (`buffer_part_source_known`).
#[verifier::opaque]
pub open spec fn buffer_part_sources_known(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    k: nat,
) -> bool {
    forall|m: int, x: int|
        0 < m <= k && m < r.invocations.len() && 0 <= x
            < dx.plans@[r.invocations[m].plan as int].entry@.len() && in_a_part(
            #[trigger] entry_data(dx, r, m, x),
        ) ==> exists|by: (int, int)| #[trigger] buffer_part_source_known(dx, n, r, w, (m, x), by)
}

// ---------------------------------------------------------------- Leaves of the served graph
/// **A leaf of the model's graph is a leaf of the served one**, under its own id: no rewrite
/// changes a leaf.
proof fn lemma_leaf_served(d: Deployment, n: GraphNodeId)
    requires
        admissible_data(d.reference_graph, d.cert),
        n.sub == 0 && d.reference_graph.nodes.contains_key(n)
            && d.reference_graph.kinds.contains_key(d.reference_graph.nodes[n].op),
        d.reference_graph.kinds[d.reference_graph.nodes[n].op] is Weight
            || d.reference_graph.kinds[d.reference_graph.nodes[n].op] is ClientInput,
    ensures
        optimized_graph(d).nodes.contains_key(n) && optimized_graph(d).kinds.contains_key(
            optimized_graph(d).nodes[n].op,
        ),
        optimized_graph(d).kinds[optimized_graph(d).nodes[n].op]
            == d.reference_graph.kinds[d.reference_graph.nodes[n].op],
{
    let (g1, cert) = (d.reference_graph, d.cert);
    assert(base_id(n) == n);
    assert(rewrite_of(cert, n) is Identity) by {
        if cert.rewrites.contains_key(n) {
            assert(rewrite_ok(g1, n, cert.rewrites[n]));
            if cert.rewrites[n] is ProvedLaw {
                assert(laws_wf(
                    g1,
                    n,
                    cert.rewrites[n]->ProvedLaw_added,
                    (g1.laws.apply)(cert.rewrites[n]->ProvedLaw_law, g1.nodes, n),
                ));
            }
        }
    }
    lemma_reference_node_kept(g1, cert, n);
    lemma_classify(g1, cert, n);
    lemma_rewire(cert, n, n, g1.nodes[n]);
    lemma_derive_fields(g1, cert);
}

/// Entry fact `x` of record `n` is the one in its plan's data.
pub(super) proof fn lemma_entry_of(dx: DeploymentData, r: Run, n: int, x: int)
    requires
        0 <= n < r.invocations.len() && r.invocations[n].plan < dx.plans@.len(),
    ensures
        entry_of(dx.den(), r, n).len() == dx.plans@[r.invocations[n].plan as int].entry@.len(),
        0 <= x < entry_of(dx.den(), r, n).len() ==> entry_of(dx.den(), r, n)[x] == entry_data(
            dx,
            r,
            n,
            x,
        ).den(),
        entry_data(dx, r, n, x).den() is Stores <==> entry_data(dx, r, n, x) is Stores,
{
    reveal(PlanData::den);
    reveal(AssertData::den);
    assert(dx.den().plans[r.invocations[n].plan as int]
        == dx.plans@[r.invocations[n].plan as int].den());
}

/// A fact about a leaf of the model's graph is about that leaf of the served one.
proof fn lemma_kind_at(dx: DeploymentData, a: AssertData, k: OpKindData)
    requires
        admissible_data(dx.den().reference_graph, dx.den().cert),
        a matches AssertData::Stores { target, .. } && kind_at(dx, target.node) == Some(k),
        k is Weight || k is ClientInput,
    ensures
        is_ingress_assert(dx.den(), a.den()),
        input_node(dx.den(), assert_node(a.den())) <==> k is ClientInput,
        k is ClientInput && !paged(a) ==> client_fact(dx.den().reference_graph, a),
{
    reveal(AssertData::den);
    if let AssertData::Stores { target, .. } = a {
        let n = target.node.den();
        assert(assert_node(a.den()) == n && n == reference_node_id(target.node.base.0));
        assert(dx.den().reference_graph.nodes.contains_key(n)
            && dx.den().reference_graph.kinds.contains_key(dx.den().reference_graph.nodes[n].op)
            && dx.den().reference_graph.kinds[dx.den().reference_graph.nodes[n].op] == k.den()) by {
            reveal(GraphData::den);
        }
        lemma_leaf_served(dx.den(), n);
    }
}

// ---------------------------------------------------------------- The load record
/// **`load_reads_weights`, from verified startup's check of the load plan**
/// (`CheckedLoadPlan::checked`) and the match of the plan's graph with the model's: each entry fact
/// names the node of one of the model's weights.
pub proof fn lemma_load_reads_weights<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    dx: DeploymentData,
    load: int,
    ck: Checkpoint<F>,
    r: Run,
)
    requires
        model_matches(ck.model, dx),
        o.checked::<F, C>(ck.model, dx, load, ck.files, ck.pins),
        admissible_data(dx.den().reference_graph, dx.den().cert),
        r.invocations.len() > 0 && r.invocations[0].plan == load,
    ensures
        load_reads_weights(dx.den(), r),
{
    reveal(load_reads_weights);
    reveal(CheckedLoadPlan::checked);
    reveal(entry_checked);
    let m = ck.model;
    let entry = dx.plans@[load].entry@;
    assert forall|x: int|
        0 <= x < entry_of(dx.den(), r, 0).len() && (#[trigger] entry_of(
            dx.den(),
            r,
            0,
        )[x]) is Stores implies is_ingress_assert(dx.den(), entry_of(dx.den(), r, 0)[x])
        && !input_node(dx.den(), assert_node(entry_of(dx.den(), r, 0)[x])) by {
        lemma_entry_of(dx, r, 0, x);
        let f = o.facts()[x];
        let source = m.weights@[f.0 as int];
        let n = source_leaf(source);
        assert(fact_checked::<F, C>(
            entry[x],
            m,
            ck.files,
            o.places(),
            dx.policy.codecs@,
            (f.0 as int, f.1),
        ));
        assert(0 <= f.0 < m.weights@.len() && entry[x].den()->Stores_target.node == n) by {
            reveal(fact_checked);
        }
        assert(dx.den().reference_graph.nodes.contains_key(n)
            && dx.den().reference_graph.kinds.contains_key(dx.den().reference_graph.nodes[n].op)
            && dx.den().reference_graph.kinds[dx.den().reference_graph.nodes[n].op] is Weight) by {
            reveal(codecs_match);
            reveal(weights_ok);
            reveal(operator_graph_matches);
            reveal(GraphData::den);
            assert(weight_source_ok(m.graph, source));
            assert(is_weight(m.graph, source.node.0 as int));
            assert(m.graph.den().nodes.contains_key(n));
        }
        lemma_leaf_served(dx.den(), n);
    }
}

// ---------------------------------------------------------------- A request's words
/// **Record `n` after the load, submitted as `kind`, was sent with its client leaves checked**, for
/// what `l` says. Its plan is of the record's kind. A table update, a pass that only proposes and a
/// copy have no such leaves, and nothing more is said of them. For any other record, `l` has the
/// plan's entry facts and the record's batched requests, names and steps. When the record starts,
/// each client leaf fact holds in memory or, in a record of one request, names a step of an earlier
/// record. The leaves are compared under the names of the record's batched requests; the record
/// itself also names `prev`, the outputs that the GPU held when it started. The batched request of
/// a record that computes a value is its one step.
#[verifier::opaque]
pub open spec fn leaves_there(
    dx: DeploymentData,
    r: Run,
    n: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
    l: LeafCheckInputs,
) -> bool {
    let st = r.invocations[n];
    let p = dx.plans@[st.plan as int];
    &&& st.plan < dx.plans@.len() && record_kind(kind) == opened_kind(
        dx,
        st.plan as int,
        false,
        by_request(p),
    )
    &&& !(kind is Update || kind is Proposes || kind is Copies) ==> {
        let e = made_env(l, invocation_entry(st), st.args);
        &&& l.facts == p.entry@ && l.graph == dx.den().reference_graph && names_over(
            st.names,
            kind,
            l.names,
            prev,
        ) && l.steps == st.steps
        &&& l.batch == batched_requests_of_kind(kind) && l.names == l.batch.names(l.load) && l.steps
            == l.batch.steps()
        &&& l.batch matches InvocationBatch::Last(x) ==> x.wf(l.load)
        &&& kind matches SubmittedAs::Values(b) ==> b.wf() && is_value_record(b)
        &&& forall|x: int|
            0 <= x < l.facts.len() && client_fact(l.graph, #[trigger] l.facts[x]) ==> leaf_fact_ok(
                e,
                l.facts[x].den(),
            ) || kind is OneRequest && leaf_carried(e, l.batch, l.facts[x].den())
    }
}

/// **`leaves_there`, from the record's checked block**, which is in memory where every unit of the
/// record starts (`block_everywhere`).
pub proof fn lemma_leaves_there(
    dx: DeploymentData,
    r: Run,
    n: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
    made: InvocationCheckInputs,
    block: Seq<u8>,
)
    requires
        0 <= n < r.invocations.len() && r.invocations[n].plan < dx.plans@.len(),
        record_kind(kind) == opened_kind(
            dx,
            r.invocations[n].plan as int,
            false,
            by_request(dx.plans@[r.invocations[n].plan as int]),
        ),
        block_checked(block, made) && block_everywhere(r, n, made.parts, block) && params_are(
            made.params,
            r.invocations[n].args,
        ),
        r.invocations[n].units.len() > 0 && r.invocations[n].units[0].events.len() > 0,
        ({
            let l = made.leaves;
            &&& l.facts == dx.plans@[r.invocations[n].plan as int].entry@ && l.graph
                == dx.den().reference_graph
            &&& names_over(r.invocations[n].names, kind, l.names, prev) && l.steps
                == r.invocations[n].steps
            &&& l.batch == batched_requests_of_kind(kind) && l.names == l.batch.names(l.load)
                && l.steps == l.batch.steps()
            &&& l.batch matches InvocationBatch::Last(x) ==> x.wf(l.load)
            &&& kind matches SubmittedAs::Values(b) ==> b.wf() && is_value_record(b)
        }),
        made.carried.len() > 0 ==> kind is OneRequest,
    ensures
        leaves_there(dx, r, n, kind, prev, made.leaves),
{
    let (st, l) = (r.invocations[n], made.leaves);
    let e = made_env(l, invocation_entry(st), st.args);
    reveal(leaves_there);
    assert(block_in(invocation_entry(st), st.args, made.parts, block)) by {
        reveal(block_everywhere);
        assert(invocation_entry(st) == st.units[0].events[0].m0);
    }
    assert(leaves_hold(block, made)) by {
        reveal(block_checked);
    }
    reveal(leaves_hold);
    assert(l.facts.len() == dx.plans@[st.plan as int].entry.len());
    assert forall|x: int|
        0 <= x < l.facts.len() && client_fact(l.graph, #[trigger] l.facts[x]) implies leaf_fact_ok(
        e,
        l.facts[x].den(),
    ) || kind is OneRequest && leaf_carried(e, l.batch, l.facts[x].den()) by {
        if made.carried.contains(x as usize) {
            let j = choose|j: int| 0 <= j < made.carried.len() && made.carried[j] == x as usize;
            assert(l.facts[made.carried[j] as int] == l.facts[x]);
        }
    }
}

/// **Each step that the record names under a key of its own steps is one that it runs**: group -2,
/// and group 0 if the plan takes a request's input. In a plan for tokens, group 0 holds the
/// positions of the first batched request, which may be older steps.
#[verifier::opaque]
pub(crate) open spec fn own_keys_run(dx: DeploymentData, st: PlanInvocation) -> bool {
    forall|k: ItemKey| #[trigger]
        st.names.contains_key(k) && (k.group == -2 || k.group == 0 && takes_input(
            dx.plans@[st.plan as int],
        )) ==> st.steps.contains(st.names[k])
}

/// The plan's records take a request's input.
// verus-lint: allow(no-new-open-spec): two facts of the plan
pub(crate) open spec fn takes_input(p: PlanData) -> bool {
    by_request(p) && !computes(p)
}

/// A plan that computes nothing and has a fact about a request's positions takes an input.
proof fn lemma_own_word_takes(dx: DeploymentData, q: int, x: int)
    requires
        0 <= q < dx.plans@.len() && 0 <= x < dx.plans@[q].entry@.len() && names_own_items(
            dx,
            q,
            dx.plans@[q].entry@[x],
        ) && !computes(dx.plans@[q]),
    ensures
        takes_input(dx.plans@[q]),
{
    let (p, a) = (dx.plans@[q], dx.plans@[q].entry@[x]);
    if let AssertData::Stores { target, .. } = a {
        assert(stored(p.entry@[x]) == Some(target));
        let (g, gd) = (target.group.den(), target.group);
        assert(is_const(g, 0));
        assert(g.linear.terms.len() == gd.linear.terms@.len() && g.linear.stride_terms.len()
            == gd.linear.stride_terms@.len() && g.words.len() == gd.words@.len());
        assert(in_group(target, 0));
        assert(is_target(p, target)) by {
            reveal(is_target);
        }
        assert(has_group(p, 0)) by {
            reveal(has_group);
        }
    }
}

/// `own_keys_run`, from the names of the record's batched requests. A plan that takes an input runs
/// no record of tokens, so there group 0, the positions of the first batched request, is not a key
/// of the record's own steps. In a record that computes a value, group 0 has one position, which is
/// the record's step.
proof fn lemma_own_keys_run(
    dx: DeploymentData,
    r: Run,
    n: int,
    kind: SubmittedAs,
    prev: Seq<StepId>,
    l: LeafCheckInputs,
)
    requires
        leaves_there(dx, r, n, kind, prev, l),
        !(kind is Update || kind is Proposes || kind is Copies),
    ensures
        own_keys_run(dx, r.invocations[n]),
{
    let st = r.invocations[n];
    reveal(leaves_there);
    reveal(own_keys_run);
    assert forall|k: ItemKey| #[trigger]
        st.names.contains_key(k) && (k.group == -2 || k.group == 0 && takes_input(
            dx.plans@[st.plan as int],
        )) implies st.steps.contains(st.names[k]) by {
        lemma_kept_agree(st.names, kind, l.names, prev, k);
        match l.batch {
            InvocationBatch::Tokens(b) => if k.group == 0 {
                assert(kind is Values);
                let bt = kind->Values_0;
                bt.lemma_batch();
                lemma_value_steps(bt);
                lemma_frame_key(b, l.load, k);
                assert(k == ItemKey { group: 0, index: 0 });
                lemma_position_names_step(b, l.load, 0, 0);
                assert(st.steps[0] == st.names[k]);
            } else {
                assert(k == ItemKey { group: -2, index: k.index });
                lemma_batch_token_in(b, l.load, k.index);
                lemma_token_names(b, l.load, k.index);
                assert(st.steps[k.index] == st.names[k]);
            },
            InvocationBatch::Last(x) => {
                lemma_last_step_names(x, l.load);
                if k.group == -2 {
                    assert(st.steps[0] == st.names[k]);
                } else {
                    assert(k == ItemKey { group: 0, index: k.index } && x.input[k.index]
                        == st.names[k]);
                    assert(st.steps[k.index] == st.names[k]);
                }
            },
        }
    }
}

/// The value of a term without variables and words is its constant.
proof fn lemma_const_term(m: Mem, args: Args, pt: Point, a: Affine)
    ensures
        a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0 && a.words.len() == 0
            ==> eval_affine(m, args, pt, a) == Some(a.linear.constant),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// **A client input of a request arrives with its own record.** For each such fact, the record's
/// check of its client leaves says one of two things. Either every point of the fact's box that
/// satisfies its guards names a step of the record, whatever its index and box are, or the fact is
/// carried: some point names a step of an earlier record. `names_own_items` excludes the second,
/// since such a key names a step of the record.
proof fn lemma_own_client_input_arrives(
    dx: DeploymentData,
    r: Run,
    n: int,
    x: int,
    l: LeafCheckInputs,
)
    requires
        0 <= n < r.invocations.len() && r.invocations[n].plan < dx.plans@.len() && 0 <= x
            < entry_of(dx.den(), r, n).len(),
        entry_of(dx.den(), r, n)[x] == entry_data(dx, r, n, x).den(),
        names_own_items(dx, r.invocations[n].plan as int, entry_data(dx, r, n, x)),
        computes(dx.plans@[r.invocations[n].plan as int]) || takes_input(
            dx.plans@[r.invocations[n].plan as int],
        ),
        input_node(dx.den(), assert_node(entry_of(dx.den(), r, n)[x])),
        own_keys_run(dx, r.invocations[n]),
        l.names == r.invocations[n].names && l.steps == r.invocations[n].steps,
        ({
            let e = made_env(l, invocation_entry(r.invocations[n]), r.invocations[n].args);
            leaf_fact_ok(e, entry_of(dx.den(), r, n)[x]) || leaf_carried(
                e,
                l.batch,
                entry_of(dx.den(), r, n)[x],
            ) && forall|st: StepId| #[trigger]
                earlier_step(l.batch, st) ==> !r.invocations[n].steps.contains(st)
        }),
    ensures
        arrives(dx.den(), r, n, entry_of(dx.den(), r, n)[x]),
{
    let (st, a) = (r.invocations[n], entry_of(dx.den(), r, n)[x]);
    let (m, e) = (invocation_entry(st), made_env(l, invocation_entry(st), st.args));
    reveal(AssertData::den);
    if let MemAssert::Stores { view, target } = a {
        assert(leaf_fact_ok(e, a)) by {
            if !leaf_fact_ok(e, a) {
                reveal(leaf_carried);
                let q = choose|q: Point| #[trigger] leaf_earlier(e, view, target, l.batch, q);
                lemma_const_term(m, st.args, q, target.group);
                reveal(own_keys_run);
                let k = ItemKey {
                    group: eval_affine(m, st.args, q, target.group)->0,
                    index: eval_affine(m, st.args, q, target.index)->0,
                };
                assert(st.names.contains_key(k) && earlier_step(l.batch, st.names[k]));
            }
        }
        reveal(leaf_fact_ok);
        assert forall|pt: Point| #[trigger] point_ok(m, st.args, view, pt) implies match target_id(
            m,
            st.args,
            st.names,
            target,
            pt,
        ) {
            Some((id, el)) => st.steps.contains(id.step),
            None => false,
        } by {
            assert(in_box(e.args, pt, view.rank, view.bounds));
            assert(leaf_point_ok(e, view, target, pt));
        }
    }
}

/// The plan of a table update or of a copy has no token of its own steps: a plan that computes
/// nothing and names a request's positions takes an input.
pub proof fn lemma_update_no_word(dx: DeploymentData, q: int, x: int)
    requires
        0 <= q < dx.plans@.len() && 0 <= x < dx.plans@[q].entry@.len(),
        kind_of(dx.plans@[q], false, by_request(dx.plans@[q])) is Update || kind_of(
            dx.plans@[q],
            false,
            by_request(dx.plans@[q]),
        ) is Copies,
    ensures
        !names_own_items(dx, q, dx.plans@[q].entry@[x]),
{
    let (p, a) = (dx.plans@[q], dx.plans@[q].entry@[x]);
    if names_own_items(dx, q, a) {
        if let AssertData::Stores { target, .. } = a {
            assert(stored(p.entry@[x]) == Some(target));
            let (g, gd) = (target.group.den(), target.group);
            assert(is_const(g, 0));
            assert(g.linear.terms.len() == gd.linear.terms@.len() && g.linear.stride_terms.len()
                == gd.linear.stride_terms@.len() && g.words.len() == gd.words@.len());
            assert(in_group(target, 0));
            assert(is_target(p, target)) by {
                reveal(is_target);
            }
            assert(has_group(p, 0)) by {
                reveal(has_group);
            }
        }
    }
}

/// **`client_inputs_arrive`, from the records' checked leaves**: `kinds` is what each record was
/// submitted as, `leaves` what its leaves were checked for.
pub proof fn lemma_client_inputs_arrive(
    dx: DeploymentData,
    r: Run,
    k: nat,
    kinds: Seq<SubmittedAs>,
    prevs: spec_fn(int) -> Seq<StepId>,
    leaves: spec_fn(int) -> LeafCheckInputs,
)
    requires
        admissible_data(dx.den().reference_graph, dx.den().cert),
        forall|n: int|
            0 < n <= k && n < r.invocations.len() ==> leaves_there(
                dx,
                r,
                n,
                #[trigger] kinds[n],
                prevs(n),
                leaves(n),
            ),
    ensures
        client_inputs_arrive(dx, r, k),
{
    reveal(client_inputs_arrive);
    assert forall|n: int, x: int|
        0 < n <= k && n < r.invocations.len() && 0 <= x
            < dx.plans@[r.invocations[n].plan as int].entry@.len() && request_word(
            dx,
            r.invocations[n].plan as int,
            #[trigger] entry_data(dx, r, n, x),
        ) && names_own_items(dx, r.invocations[n].plan as int, entry_data(dx, r, n, x)) && !paged(
            entry_data(dx, r, n, x),
        ) implies is_ingress_assert(dx.den(), entry_of(dx.den(), r, n)[x]) && arrives(
        dx.den(),
        r,
        n,
        entry_of(dx.den(), r, n)[x],
    ) by {
        let (st, l, kind, prev) = (r.invocations[n], leaves(n), kinds[n], prevs(n));
        let a = entry_data(dx, r, n, x);
        assert(leaves_there(dx, r, n, kind, prev, l));
        assert(st.plan < dx.plans@.len() && record_kind(kind) == opened_kind(
            dx,
            st.plan as int,
            false,
            by_request(dx.plans@[st.plan as int]),
        )) by {
            reveal(leaves_there);
        }
        if kind is Proposes {
            // Its plan states no value, so it has no token of any request.
            assert(a == dx.plans@[st.plan as int].entry@[x] && !(a is Stores)) by {
                reveal(states_no_value);
            }
        }
        if kind is Update {
            lemma_update_no_word(dx, st.plan as int, x);
        }
        if kind is Copies {
            // A plan that computes nothing and names a request's token by its position takes an
            // input, so it does not copy.
            assert(!computes(dx.plans@[st.plan as int]) && !by_request(dx.plans@[st.plan as int]));
            lemma_own_word_takes(dx, st.plan as int, x);
        }
        lemma_entry_of(dx, r, n, x);
        lemma_kind_at(dx, a, OpKindData::ClientInput);
        lemma_own_keys_run(dx, r, n, kind, prev, l);
        reveal(leaves_there);
        assert(client_fact(l.graph, l.facts[x]));
        if let InvocationBatch::Last(y) = l.batch {
            assert forall|s: StepId| #[trigger] earlier_step(l.batch, s) implies !st.steps.contains(
                s,
            ) by {
                lemma_last_earlier_apart(y, l.load, s);
            }
        }
        // The check read the fact under the names of the batched requests alone; the record runs
        // under those and the names of the kept outputs.

        let (e, d0) = (made_env(l, invocation_entry(st), st.args), l.facts[x].den());
        if leaf_fact_ok(e, d0) {
            lemma_leaf_kept(e, st.names, l.load, kind, prev, d0);
        } else {
            lemma_carried_kept(e, st.names, l.load, kind, prev, d0);
        }
        assert(computes(dx.plans@[st.plan as int]) || takes_input(dx.plans@[st.plan as int])) by {
            assert(a == dx.plans@[st.plan as int].entry@[x]);
            if !computes(dx.plans@[st.plan as int]) {
                lemma_own_word_takes(dx, st.plan as int, x);
            }
        }
        lemma_own_client_input_arrives(dx, r, n, x, LeafCheckInputs { names: st.names, ..l });
    }
}

// ---------------------------------------------------------------- A request's buffer part
/// **What the session keeps of the buffer parts, for records 0 to `k`.** Each record's plan is of
/// the kind that it was submitted as (record 0 is the load). The records of one request, and no
/// others, use a buffer part, and run the step that the use has. The arguments of such a record
/// name its buffer part at the parameter by which every plan's facts find it
/// (`buffer_part_record`). When a record runs a step, the buffer part has held its request's input
/// since one record, and the step before (`buffer_part_held`).
#[verifier::opaque]
pub open spec fn buffer_part_uses_valid(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    kinds: Seq<SubmittedAs>,
    k: nat,
) -> bool {
    &&& k < w.uses.len() && k < w.last_steps.len()
    &&& forall|m: int|
        0 <= m <= k && m < r.invocations.len() ==> {
            let p = dx.plans@[(#[trigger] r.invocations[m]).plan as int];
            &&& r.invocations[m].plan < dx.plans@.len() && record_kind(kinds[m]) == opened_kind(
                dx,
                r.invocations[m].plan as int,
                m == 0,
                by_request(p),
            )
            &&& kinds[m] is Proposes ==> !by_request(p)
            &&& w.uses[m] is Some <==> kinds[m] is OneRequest
            &&& w.uses[m] matches Some(u) ==> kinds[m]->last_step.last == step_of(u)
        }
    &&& forall|m: int, q: int, x: int|
        0 <= m <= k && m < r.invocations.len() && (#[trigger] w.uses[m]) is Some && 0 <= q
            < dx.plans@.len() && 0 <= x < dx.plans@[q].entry@.len() && in_a_part(
            #[trigger] dx.plans@[q].entry@[x],
        ) ==> buffer_part_record(
            r.invocations[m],
            w.uses[m]->0,
            w.last_steps[m],
            w.load_step,
            n,
            buffer_part_param(dx.plans@[q].entry@[x]),
        )
    &&& forall|m: int|
        0 <= m <= k && ((#[trigger] w.uses[m]) matches Some(u) && u.step is Some) ==> exists|
            by: (int, int),
        |
            {
                &&& #[trigger] buffer_part_held(w, m, by)
                &&& forall|i: int|
                    by.0 <= i <= m && (#[trigger] w.uses[i]) is Some && w.uses[i]->0.req
                        == w.uses[m]->0.req ==> w.last_steps[i].input == w.last_steps[m].input
            }
}

/// Every finished record has the buffers of a value on devices at one place.
proof fn lemma_buffer_part_alike(dx: DeploymentData, w: RunUpToInvocation, m: int, x: int)
    requires
        weights_ready(dx, w),
        0 <= m <= w.last_record && w.r.invocations[m].plan < dx.plans@.len() && 0 <= x
            < dx.plans@[w.r.invocations[m].plan as int].entry@.len(),
        off_host(dx, w.r.invocations[m].plan as int, entry_data(dx, w.r, m, x)),
    ensures
        entry_data(dx, w.r, m, x) matches AssertData::Stores { view, .. } && forall|i: int|
            0 <= i <= m ==> kept_alike(
                dx.den(),
                view,
                w.r.invocations[m],
                #[trigger] w.r.invocations[i],
            ),
{
    let q = w.r.invocations[m].plan as int;
    lemma_fact_stays(dx, w, (q, x), m, m);
    if let AssertData::Stores { view, .. } = entry_data(dx, w.r, m, x) {
        assert forall|i: int| 0 <= i <= m implies kept_alike(
            dx.den(),
            view,
            w.r.invocations[m],
            #[trigger] w.r.invocations[i],
        ) by {
            lemma_fact_stays(dx, w, (q, x), m, i);
            reveal(kept_alike);
        }
    }
}

/// **`buffer_part_sources_known`, from the buffer part table, the records' kinds and the homes.** A
/// plan with a fact in a buffer part runs a step of one request (`buffer_part_form`), so its record
/// used the buffer part, and the source is what the buffer part held then.
pub proof fn lemma_buffer_part_sources_known(
    dx: DeploymentData,
    w: RunUpToInvocation,
    n: KeyParts,
    s: BufferUseHistory,
    kinds: Seq<SubmittedAs>,
)
    requires
        buffer_parts_followed(dx, n),
        weights_ready(dx, w),
        buffer_parts_opened(dx, w.r.invocations[0].plan as int),
        buffer_part_uses_valid(dx, n, w.r, s, kinds, w.last_record),
    ensures
        buffer_part_sources_known(dx, n, w.r, s, w.last_record),
{
    let (r, k) = (w.r, w.last_record);
    reveal(buffer_part_sources_known);
    assert(k < r.invocations.len()) by {
        reveal(weights_ready);
        reveal(unfinished_physical);
    }
    assert forall|m: int, x: int|
        0 < m <= k && m < r.invocations.len() && 0 <= x
            < dx.plans@[r.invocations[m].plan as int].entry@.len() && in_a_part(
            #[trigger] entry_data(dx, r, m, x),
        ) implies exists|by: (int, int)| #[trigger]
        buffer_part_source_known(dx, n, r, s, (m, x), by) by {
        let q = r.invocations[m].plan as int;
        let a = dx.plans@[q].entry@[x];
        assert(entry_data(dx, r, m, x) == a);
        reveal(buffer_part_uses_valid);
        assert(q < dx.plans@.len());
        assert(off_host(dx, q, a) && !by_request(dx.plans@[r.invocations[0].plan as int])) by {
            reveal(buffer_parts_opened);
        }
        assert(by_request(dx.plans@[q]) && computes(dx.plans@[q])) by {
            reveal(buffer_parts_followed);
            assert(buffer_part_followed(dx, n, q, x));
            reveal(buffer_part_followed);
            reveal(buffer_part_form);
        }
        // Its plan states this value, so it is not one that only proposes.
        assert(!proposes(dx, q)) by {
            reveal(states_no_value);
        }
        assert(kinds[m] is OneRequest && s.uses[m] is Some && s.uses[m]->0.step is Some);
        let by = choose|by: (int, int)|
            {
                &&& #[trigger] buffer_part_held(s, m, by)
                &&& forall|i: int|
                    by.0 <= i <= m && (#[trigger] s.uses[i]) is Some && s.uses[i]->0.req
                        == s.uses[m]->0.req ==> s.last_steps[i].input == s.last_steps[m].input
            };
        lemma_buffer_part_alike(dx, w, m, x);
        assert(buffer_part_source_known(dx, n, r, s, (m, x), by)) by {
            assert forall|i: int| 0 <= i <= m && (#[trigger] s.uses[i]) is None implies !by_request(
                dx.plans@[r.invocations[i].plan as int],
            ) by {
                assert(r.invocations[i].plan < dx.plans@.len());
            }
            assert forall|i: int| 0 <= i <= m implies ((#[trigger] s.uses[i]) matches Some(u)
                ==> by_request(dx.plans@[r.invocations[i].plan as int]) && (u.step is Some
                <==> computes(dx.plans@[r.invocations[i].plan as int])) && buffer_part_record(
                r.invocations[i],
                u,
                s.last_steps[i],
                s.load_step,
                n,
                buffer_part_param(a),
            )) by {
                assert(r.invocations[i].plan < dx.plans@.len());
            }
            reveal(buffer_part_source_known);
        }
    }
}

// ---------------------------------------------------------------- The join
/// In a plan other than the load plan, a value of the load step is on devices.
proof fn lemma_no_file(d: DeploymentData, load: int, q: int, x: int)
    requires
        lasting_off_host(d, load),
        0 <= q < d.plans@.len() && q != load && 0 <= x < d.plans@[q].entry@.len(),
        lasting(d.den(), d.plans@[q].entry@[x].den()),
    ensures
        off_host(d, q, d.plans@[q].entry@[x]) && !weight_file(d, q, d.plans@[q].entry@[x]),
{
    reveal(lasting_off_host);
    let a = d.plans@[q].entry@[x];
    assert(off_host(d, q, a));
    if weight_file(d, q, a) {
        reveal(cells_on_host);
        reveal(off_host);
        if let AssertData::Stores { view, .. } = a {
            assert(on_host(d, q, view.cells@[0].buffer.0));
        }
    }
}

/// **An output that the last record left on the device for the next one has its source** at record
/// `at.0` (`kept_sourced`). The case of key group -4 in the join uses only this lemma.
proof fn lemma_kept_output_sourced(dx: DeploymentData, r: Run, k: nat, at: (int, int))
    requires
        kept_sourced(dx, r, k),
        0 < at.0 <= k && at.0 < r.invocations.len() && 0 <= at.1
            < dx.plans@[r.invocations[at.0].plan as int].entry@.len(),
        last_pick_fact(entry_data(dx, r, at.0, at.1)),
    ensures
        entry_sourced(dx.den(), r, at.0, at.1),
{
    reveal(kept_sourced);
    reveal(AssertData::den);
    assert(kept_pick(entry_data(dx, r, at.0, at.1).den()));
}

/// **Every stored entry fact outside the page pools has its source** (`others_sourced`), each kind
/// by its own premise.
pub proof fn lemma_others_sourced<L: SessionLibrary>(
    dx: DeploymentData,
    w: RunUpToInvocation,
    n: KeyParts,
    s: BufferUseHistory,
)
    requires
// From the plan verifier.

        entry_kinds_known::<L::Stores>(dx) && readout_facts(dx) && buffer_parts_followed(dx, n)
            && parts_kept(dx),
        // The weights' part, which other lemmas prove.
        weights_ready(dx, w),
        // One for each kind, from the lemmas above.
        load_reads_weights(dx.den(), w.r) && client_inputs_arrive(dx, w.r, w.last_record)
            && buffer_part_sources_known(dx, n, w.r, s, w.last_record),
        // The kept outputs, from `kept_join`.
        kept_sourced(dx, w.r, w.last_record),
        // The pages and states that a copy reads, from `copied_values_sourced`.
        copied_values_sourced(dx, w.r, w.last_record),
        // The library's own kinds.
        list_sourced::<L::Kinds>(dx, w.r, w.last_record),
        // The auxiliary inputs of requests, from `values_join`.
        values_sourced::<L::Kinds>(dx, w.r, w.last_record),
    ensures
        others_sourced(dx, w.r, w.last_record),
{
    let (d, r, k) = (dx.den(), w.r, w.last_record);
    let load = r.invocations[0].plan as int;
    assert(unfinished_physical(d, r, k) && lasting_off_host(dx, load) && loads_first(r, load)) by {
        reveal(weights_ready);
    }
    lemma_finished_invocations(d, r, k);
    reveal(others_sourced);
    assert forall|m: int, x: int|
        0 <= m <= k && m < r.invocations.len() && 0 <= x < entry_of(d, r, m).len() && (entry_of(
            d,
            r,
            m,
        )[x] is Stores) && !paged_entry(dx, r, m, x) implies #[trigger] entry_sourced(
        d,
        r,
        m,
        x,
    ) by {
        if m == 0 {
            reveal(load_reads_weights);
        } else {
            let q = r.invocations[m].plan as int;
            assert(invocation_physical(d, r.invocations[m]));
            assert(args_ok(d, r.invocations[m].plan, r.invocations[m].args)) by {
                reveal(invocation_physical);
            }
            assert(q < dx.plans@.len() && q != load) by {
                reveal(loads_first);
            }
            let a = dx.plans@[q].entry@[x];
            lemma_entry_of(dx, r, m, x);
            assert(kind_known::<L::Stores>(dx, q, a)) by {
                reveal(entry_kinds_known);
            }
            L::lemma_kinds(dx, n, a);
            assert(entry_data(dx, r, m, x) == a);
            let kept = last_pick_fact(a);
            if request_word(dx, q, a) && names_own_items(dx, q, a) && !paged(a) {
                reveal(client_inputs_arrive);
            } else if lasting(d, a.den()) {
                lemma_no_file(dx, load, q, x);
                lemma_lasting_sourced(dx, w, (m, x));
            } else if kept {
                lemma_kept_output_sourced(dx, r, k, (m, x));
            } else if by_param(a) {
                reveal(copied_values_sourced);
            } else if !in_a_part(a) {
                assert(!page_by_params(a)) by {
                    reveal(page_by_params);
                }
                assert(!paged(a) && !StdStores::knows(a));
                assert(entry_there(dx, r, k, (m, x)) && entry_fact(dx, r, (m, x)) == a);
                reveal(list_sourced);
                reveal(values_sourced);
            } else {
                reveal(buffer_part_sources_known);
                let by = choose|by: (int, int)| #[trigger]
                    buffer_part_source_known(dx, n, r, s, (m, x), by);
                lemma_buffer_part_sourced(dx, n, r, s, (m, x), by, k);
            }
        }
    }
}

} // verus!

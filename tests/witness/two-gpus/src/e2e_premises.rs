//! **Every premise of the end-to-end theorem, asked of one run.** `theorem_e2e`
//! (`coral-runtime-execution`, `session.rs`) takes each of its conclusions under a set of premises.
//! `every_premise` lists what is in those sets, one line a premise, in the order of
//! `core/spec/premises`. `lemma_list_is_whole` shows that the list gives every set: a premise that
//! joins a set and not the list breaks that proof. `lemma_run_premises_together` shows the list of
//! one run, the two-GPU token run at its last record, so the premises can all be true at once;
//! `lemma_run_concludes` is what the theorem then says of that run.
//!
//! What the lemmas take is in `given`: plan data, model data and one checkpoint file that say the
//! run's deployment and weights. They hold vectors, which no proof can build, so that there are
//! such is not shown. The two trusted rows about host work come from `path_premises_host`.
use crate::claim::*;
#[cfg(verus_keep_ghost)]
use crate::block::word_of;
#[cfg(verus_keep_ghost)]
use crate::copy::copy_contract;
#[cfg(verus_keep_ghost)]
use crate::deploy::buffer_device;
use crate::deploy::*;
#[cfg(verus_keep_ghost)]
use crate::launches::{lemma_block_on, lemma_on_touches, view_on};
#[cfg(verus_keep_ghost)]
use crate::log_entries::lemma_witness_tail_contracts;
#[cfg(verus_keep_ghost)]
use crate::log_order::*;
#[cfg(verus_keep_ghost)]
use crate::path_premises_host::{
    lemma_kept, lemma_memory_truthful, lemma_names_honest, lemma_sources_apart,
    lemma_thread_logged, lemma_works_in_views,
};
#[cfg(verus_keep_ghost)]
use crate::run_log::{copy_lands, is_staged};
#[cfg(verus_keep_ghost)]
use crate::serve_trace::*;
#[cfg(verus_keep_ghost)]
use crate::serve_witness::*;
#[cfg(verus_keep_ghost)]
use crate::submissions::lemma_sub_host;
#[cfg(verus_keep_ghost)]
use crate::token::b_token;
#[cfg(verus_keep_ghost)]
use crate::unit::lemma_same_times;
#[cfg(verus_keep_ghost)]
use crate::e2e::lemma_run_e2e_sets;
use crate::full::*;
#[cfg(verus_keep_ghost)]
use crate::head_model::n_hw;
use crate::instance::*;
#[cfg(verus_keep_ghost)]
use crate::model::n_w;
#[cfg(verus_keep_ghost)]
use crate::path_premises::{lemma_run_premises, run_did};
#[cfg(verus_keep_ghost)]
use crate::past_rows::lemma_witness_device_duties;
#[cfg(verus_keep_ghost)]
use crate::path_premises_host_work::{lemma_ranges, wit_ran};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_run;
use crate::rule_from_list::*;
use crate::serve_run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_work_facts::sources_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::first::host_entries::lemma_host_entries_own;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::theorem_e2e;
#[cfg(verus_keep_ghost)]
use coral_format_tensor::numeric::Bf16;
use coral_runtime_execution::session::{checkpoint::*, premises::*, PageReusePolicy};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::loader::{lemma_one_tensor, lemma_source_of_one, weights_from_checkpoint};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::{
    files_pinned, names_tensor, listed_as_source_says, source_holds, source_leaf,
    serves_checkpoint, stored_element, Checkpoint,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::GraphData;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::{elements, operator_graph_matches, is_weight, weight_source_ok, weights_ok};
use coral_plan_ir::model::{ModelData, WeightSourceData};
use coral_plan_ir::plugin::codec::*;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_graph_ir::plugin::list::*;
use coral_graph_ir::plugin::op::*;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::{nats, GhostTensorEntry};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_entries_own, host_memory_truthful, host_thread_logged, host_works_in_views,
    kept_slots_truthful, names_honest, sources_apart,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{Served, request_dependencies_and_leaves_valid};
use coral_runtime_plugin::plugin::request_map::*;
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::{BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

verus! {

// ---------------------------------------------------------------- The list
/// Physical safety's premises.
pub open spec fn physical_premises(d: Deployment, r: Run, k: nat) -> bool {
    &&& invocation_exists(r, k)
    &&& seal_physical(d)
    &&& submission_prefix_rules(d, r)
    &&& invocations_complete(d, r, last_complete_invocation(k))
    &&& run_wf_through(d, r, k)
    &&& device_trace_wf_ok(d, r)
    &&& back_to_back(d, r)
    &&& host_back_to_back(d, r)
    &&& device_ran_logged_calls(d, r)
    &&& staged_ops_ok(d, r)
    &&& device_respects_waits(d, r)
    &&& completion_reports_truthful(d, r)
    &&& ops_in_events(d, r)
    &&& startup_ints_ok(d, r)
    &&& invocations_args_ok(d, r)
    &&& int_carry_ok_through(d, r, k)
    &&& contracts_apart(d, r)
    &&& unordered_invocations_disjoint(d, r)
}

/// What serving takes beside them.
pub open spec fn serving_premises(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: nat,
) -> bool {
    &&& seal_data(d, pe)
    &&& policy_env_ok(pe)
    &&& env_matches(pe, sem)
    &&& kernel_units_ok(sem, d, r)
    &&& host_built_ok_through(sem, d, r, k)
    &&& ingress_ok_through(sem.codecs, d, r, k)
    &&& engine_protocol_ok_through(sem.codecs, d, r, k)
}

/// What `request_dependencies_and_leaves_valid` takes beside them.
pub open spec fn rule_premises<O: OpList, R: StepRule<O>>(
    pe: SemanticsEnv,
    w: Served,
    rule: R,
    k: nat,
) -> bool {
    &&& rule_requests_ok(cut_served(w, k), rule)
    &&& rule_checked::<O, R>(w.d, pe, rule)
}

/// What the reference link takes beside the seal and the policy check.
pub open spec fn reference_premises(pe: SemanticsEnv, d: Deployment) -> bool {
    &&& exact_lens_all(pe.policy, d.reference_graph)
    &&& pad_slices_all(pe.policy, d.reference_graph, d.cert)
}

/// What the checkpoint's conclusion takes.
pub open spec fn checkpoint_premises<F: CheckpointFormat, C: CodecList>(
    d: Deployment,
    r: Run,
    ck: Checkpoint<F>,
) -> bool {
    &&& files_pinned(ck.files, ck.pins)
    &&& operator_graph_matches(d.reference_graph, ck.model.graph.den())
    &&& weights_ok(ck.model)
    &&& weights_from_checkpoint::<F, C>(ck.model, ck.files, r.weights)
}

/// **Every premise of `theorem_e2e`**, of one run and one last record.
pub open spec fn every_premise<O: OpList, R: StepRule<O>, F: CheckpointFormat, C: CodecList>(
    pe: SemanticsEnv,
    w: Served,
    rule: R,
    ck: Checkpoint<F>,
    k: nat,
) -> bool {
    &&& physical_premises(w.d, w.r, k)
    &&& serving_premises(pe, w.sem, w.d, w.r, k)
    &&& rule_premises::<O, R>(pe, w, rule, k)
    &&& reference_premises(pe, w.d)
    &&& checkpoint_premises::<F, C>(w.d, w.r, ck)
}

/// **The list is whole**: it gives every set that `theorem_e2e` takes a conclusion under.
pub proof fn lemma_list_is_whole<O: OpList, R: StepRule<O>, F: CheckpointFormat, C: CodecList>(
    pe: SemanticsEnv,
    w: Served,
    rule: R,
    ck: Checkpoint<F>,
    k: nat,
)
    requires
        every_premise::<O, R, F, C>(pe, w, rule, ck, k),
    ensures
        e2e_physical(w.d, w.r, k),
        e2e_serving(pe, w.sem, w.d, w.r, k),
        e2e_request_dependencies::<O, R>(pe, w, rule, k),
        e2e_reference(pe, w.d) && exact_lens_all(pe.policy, w.d.reference_graph) && pad_slices_all(
            pe.policy,
            w.d.reference_graph,
            w.d.cert,
        ),
        weights_loaded::<F, C>(w.d, w.r, ck),
{
    assert(unfinished_physical(w.d, w.r, k)) by {
        reveal(unfinished_physical);
    }
    assert(unfinished_serving(w.sem, w.d, w.r, k)) by {
        reveal(unfinished_serving);
    }
    reveal(e2e_physical);
    reveal(e2e_serving);
    reveal(e2e_request_dependencies);
    reveal(coral_runtime_execution::session::checkpoint::weights_loaded);
}

// ---------------------------------------------------------------- What is given
/// Row `source` names weight `b` of the model, one tensor of two numbers in the run's first number
/// format.
pub open spec fn weight_source(source: WeightSourceData, b: nat) -> bool {
    &&& source.node.0 == b && source.tensors@.len() == 1 && source.tensors@[0].shape@ == seq![2u64]
    &&& source.codec.id@ == Bf16::id() && attr_words(source.codec.attributes@) == Seq::<
        nat,
    >::empty()
    &&& source.scales is None
}

/// `m` is the run's model: its graph, but for the laws, which are the plan's, and a row for each of
/// its two weights.
pub open spec fn says_model(m: ModelData) -> bool {
    &&& m.graph.den() == (OperatorGraph { laws: m.graph.den().laws, ..run_reference_graph() })
    &&& m.weights@.len() == 2 && weight_source(m.weights@[0], n_w().base) && weight_source(
        m.weights@[1],
        n_hw().base,
    )
}

/// The bytes of both weights: the numbers 1 and 2.
// verus-lint: allow(bytes): a checkpoint file's tensor bytes, as `CheckpointFile::tensor_bytes` gives them
pub open spec fn weight_bytes() -> Seq<u8> {
    seq![lo_byte(1), hi_byte(1), lo_byte(2), hi_byte(2)]
}

/// A listed tensor has the row's name, number format and shape.
pub open spec fn lists_row(e: GhostTensorEntry, source: WeightSourceData) -> bool {
    e.name == encode_utf8(source.tensors@[0].name@) && e.dtype == encode_utf8(source.dtype@)
        && e.shape == nats(source.tensors@[0].shape@)
}

/// `f` lists the tensors of the two rows, under two names, each with a weight's bytes.
pub open spec fn says_file<F: CheckpointFormat>(f: CheckpointFile<F>, m: ModelData) -> bool {
    &&& f.listing().len() == 2 && f.listing()[0].name != f.listing()[1].name
    &&& forall|t: int|
        0 <= t < 2 ==> lists_row(#[trigger] f.listing()[t], m.weights@[t])
            && f.listing()[t].elem_bytes == 2 && f.tensor_bytes(t) == weight_bytes()
}

/// **The given data**: plan data and model data that say the run's deployment, and one file with
/// its weights, pinned to its own digest.
pub open spec fn given<F: CheckpointFormat>(dd: DeploymentData, ck: Checkpoint<F>) -> bool {
    &&& says_run(dd)
    &&& says_model(ck.model)
    &&& ck.files.len() == 1 && says_file(ck.files[0], ck.model) && files_pinned(ck.files, ck.pins)
}

// ---------------------------------------------------------------- The checkpoint
/// The rows' number format is the run's first one: two bytes a number.
proof fn lemma_run_row_codec(source: WeightSourceData, b: nat)
    requires
        weight_source(source, b),
    ensures
        RunNumbers::index_of(source.codec.id@) == 0 && RunNumbers::len() == 3,
        RunNumbers::cells_at(0, attr_words(source.codec.attributes@)) == seq![2nat],
        forall|cells: Seq<Seq<u8>>| #[trigger]
            RunNumbers::decode_at(0, attr_words(source.codec.attributes@), 0, cells) == wit_decode(
                CodecId(0),
                0,
                cells,
            ),
{
    lemma_run_numbers();
}

/// Row `t`'s tensor is the only one of its name.
proof fn lemma_run_row_tensor<F: CheckpointFormat>(ck: Checkpoint<F>, t: int)
    requires
        says_model(ck.model),
        ck.files.len() == 1,
        says_file(ck.files[0], ck.model),
        0 <= t < 2,
    ensures
        names_tensor(ck.files, ck.model.weights@[t].tensors@[0].name@, (0, t)),
        listed_as_source_says(ck.model.weights@[t], 0, ck.files[0].listing()[t]),
        RunNumbers::index_of(ck.model.weights@[t].codec.id@) == 0 && RunNumbers::len() == 3,
        RunNumbers::cells_at(0, attr_words(ck.model.weights@[t].codec.attributes@)) == seq![
            ck.files[0].listing()[t].elem_bytes,
        ],
{
    let (f, sources) = (ck.files[0], ck.model.weights@);
    assert(lists_row(f.listing()[0], sources[0]) && lists_row(f.listing()[1], sources[1]));
    lemma_run_row_codec(
        sources[t],
        if t == 0 {
            n_w().base
        } else {
            n_hw().base
        },
    );
    reveal(names_tensor);
}

/// Both weights have two numbers.
proof fn lemma_run_row_count(shape: Seq<u64>)
    requires
        shape == seq![2u64],
    ensures
        numel(nats(shape)) == 2,
        elements(shape) == 2,
{
    reveal_with_fuel(numel, 2);
    reveal_with_fuel(elements, 2);
    assert(nats(shape) =~= seq![2nat]);
    assert(seq![2nat].drop_last() =~= Seq::<nat>::empty());
    assert(seq![2u64].drop_last() =~= Seq::<u64>::empty());
    assert(seq![2nat].last() == 2 && seq![2u64].last() == 2);
    lemma_same_times(numel(seq![2nat].drop_last()) as int, 1, seq![2nat].last() as int);
    lemma_same_times(elements(seq![2u64].drop_last()) as int, 1, seq![2u64].last() as int);
}

/// Number `e` of a weight is `e + 1`.
proof fn lemma_run_weight_number(e: int)
    requires
        0 <= e < 2,
    ensures
        wit_decode(CodecId(0), 0, seq![cell_at(weight_bytes(), 2, e)]) == Scalar::Finite(
            (e + 1) as real,
        ),
{
    let n = (e + 1) as nat;
    lemma_bf16_value(n);
    let cell = cell_at(weight_bytes(), 2, e);
    assert(cell =~= seq![lo_byte(n), hi_byte(n)]);
    assert(seq![cell][0] == cell);
}

/// Element `e` of row `t`'s tensor is `e + 1`.
proof fn lemma_run_row_element<F: CheckpointFormat>(ck: Checkpoint<F>, t: int, e: int)
    requires
        says_model(ck.model),
        says_file(ck.files[0], ck.model),
        0 <= t < 2,
        0 <= e < 2,
    ensures
        stored_element::<F, RunNumbers>(ck.files[0], ck.model.weights@[t], t, e) == Scalar::Finite(
            (e + 1) as real,
        ),
{
    lemma_run_row_codec(
        ck.model.weights@[t],
        if t == 0 {
            n_w().base
        } else {
            n_hw().base
        },
    );
    assert(lists_row(ck.files[0].listing()[t], ck.model.weights@[t]));
    lemma_run_weight_number(e);
}

/// Row `t`'s tensor has the weight's numbers.
proof fn lemma_run_row<F: CheckpointFormat>(ck: Checkpoint<F>, t: int)
    requires
        says_model(ck.model),
        ck.files.len() == 1,
        says_file(ck.files[0], ck.model),
        0 <= t < 2,
    ensures
        source_holds::<F, RunNumbers>(ck.files, ck.model.weights@[t], seq![1real, 2real]),
{
    let (source, v) = (ck.model.weights@[t], seq![1real, 2real]);
    lemma_run_row_tensor(ck, t);
    lemma_run_row_count(source.tensors@[0].shape@);
    lemma_run_row_element(ck, t, 0);
    lemma_run_row_element(ck, t, 1);
    assert forall|e: int| 0 <= e < v.len() implies stored_element::<F, RunNumbers>(
        ck.files[0],
        source,
        t,
        e,
    ) == Scalar::Finite(#[trigger] v[e]) by {
        assert(e == 0 || e == 1);
    }
    lemma_source_of_one::<F, RunNumbers>(ck.files, source, (0, t), v);
}

/// Node `b` of the model data is a weight exactly when the run's graph says so.
proof fn lemma_run_is_weight(m: ModelData, b: int)
    requires
        says_model(m),
    ensures
        is_weight(m.graph, b) <==> b == n_w().base || b == n_hw().base,
        b == n_w().base || b == n_hw().base ==> b < m.graph.lens@.len() && m.graph.lens@[b] == 2,
{
    reveal(GraphData::den);
    let (g, d) = (m.graph, m.graph.den());
    let n = GraphNodeId { base: b as nat, sub: 0 };
    if 0 <= b {
        assert(d.nodes.contains_key(n) == is_reference_graph_full(n));
        assert((d.lens)(ValueId { step: StepId(0), node: n }) == run_len(b as nat));
    }
    if 0 <= b < g.nodes@.len() {
        let op = g.nodes@[b].op;
        assert(d.nodes[n] == g.nodes@[b].den() && d.nodes[n] == reference_graph_full(n));
        assert(reference_graph_full(n).op == OpId(op as nat));
        assert(d.kinds.contains_key(OpId(op as nat)) == full_kinds().contains_key(OpId(op as nat)));
        assert(full_kinds().contains_key(reference_graph_full(n).op));
        assert(d.kinds[OpId(op as nat)] == g.kinds@[op as int].den());
        assert(d.kinds[OpId(op as nat)] == full_kinds()[OpId(op as nat)]);
    }
}

/// The two rows are the model's two weights.
proof fn lemma_run_weight_sources(m: ModelData)
    requires
        says_model(m),
    ensures
        weights_ok(m),
{
    reveal(weights_ok);
    let g = m.graph;
    assert(weight_source(m.weights@[0], n_w().base) && weight_source(m.weights@[1], n_hw().base));
    assert forall|i: int| 0 <= i < 2 implies weight_source_ok(g, #[trigger] m.weights@[i]) by {
        lemma_run_is_weight(m, m.weights@[i].node.0 as int);
        lemma_run_row_count(m.weights@[i].tensors@[0].shape@);
        lemma_one_tensor(m.weights@[i].tensors@);
    }
    assert(m.weights@[0].node != m.weights@[1].node);
    assert forall|b: int| #[trigger] is_weight(g, b) implies exists|i: int|
        0 <= i < m.weights@.len() && (#[trigger] m.weights@[i]).node.0 == b by {
        lemma_run_is_weight(m, b);
        assert(m.weights@[if b == n_w().base {
            0int
        } else {
            1int
        }].node.0 == b);
    }
}

/// The model data's graph is the deployment's.
proof fn lemma_run_graph(m: ModelData)
    requires
        says_model(m),
    ensures
        operator_graph_matches(run_deployment().reference_graph, m.graph.den()),
{
    reveal(operator_graph_matches);
    let k = m.graph.den();
    assert forall|n: GraphNodeId| #[trigger] k.nodes.contains_key(n) implies k.kinds.contains_key(
        k.nodes[n].op,
    ) by {
        assert(is_reference_graph_full(n) && k.nodes[n] == reference_graph_full(n));
    }
}

/// Weight `i` of the run is what row `i`'s tensor holds.
proof fn lemma_run_weight_held<F: CheckpointFormat>(ck: Checkpoint<F>, i: int)
    requires
        says_model(ck.model),
        ck.files.len() == 1,
        says_file(ck.files[0], ck.model),
        0 <= i < 2,
    ensures
        ({
            let (source, ws) = (ck.model.weights@[i], wit_run().weights);
            ws.contains_key(source_leaf(source)) && source_holds::<F, RunNumbers>(
                ck.files,
                source,
                ws[source_leaf(source)],
            )
        }),
{
    lemma_wit_run();
    lemma_run_row(ck, i);
    assert(source_leaf(ck.model.weights@[i]) == if i == 0 {
        n_w()
    } else {
        n_hw()
    });
}

/// **The run's weights are the given file's.**
pub proof fn lemma_run_checkpoint<F: CheckpointFormat>(ck: Checkpoint<F>)
    requires
        says_model(ck.model),
        ck.files.len() == 1,
        says_file(ck.files[0], ck.model),
        files_pinned(ck.files, ck.pins),
    ensures
        checkpoint_premises::<F, RunNumbers>(run_deployment(), wit_run(), ck),
{
    lemma_run_weight_sources(ck.model);
    lemma_run_graph(ck.model);
    reveal(weights_from_checkpoint);
    assert forall|i: int| 0 <= i < ck.model.weights@.len() implies {
        &&& wit_run().weights.contains_key(source_leaf(#[trigger] ck.model.weights@[i]))
        &&& source_holds::<F, RunNumbers>(
            ck.files,
            ck.model.weights@[i],
            wit_run().weights[source_leaf(ck.model.weights@[i])],
        )
    } by {
        lemma_run_weight_held(ck, i);
    }
}

// ---------------------------------------------------------------- One use a host buffer
/// Host buffer `b` is a staging slot, which the host fills and a GPU's copy reads.
pub open spec fn is_slot(b: BufferId) -> bool {
    70 <= b.0 < 80
}

/// How event `e` uses host buffer `b`. Our own code or a driver copy runs it. Of a staging slot the
/// host is the writer, and of any other buffer it is a reader. It reads the outbox (86) on row 3
/// and works on the others on row 2.
pub open spec fn used_right(d: Deployment, e: AtomicEvent, b: BufferId) -> bool {
    &&& event_touches(e, b)
    &&& host_run(d, e) || driver_copy(d, e)
    &&& !(host_run(d, e) && driver_copy(d, e))
    &&& host_run(d, e) <==> (event_writes_buffer(e, b) <==> is_slot(b))
    &&& host_run(d, e) ==> e.launches[0].device == DeviceId(
        if b.0 == 86 {
            3
        } else {
            2
        },
    )
}

/// An event that moves `a` to `t` touches both and writes `t` alone.
proof fn lemma_moved(e: AtomicEvent, a: BufferId, t: Option<BufferId>)
    requires
        moves(e, a, t),
    ensures
        event_touches(e, a),
        t matches Some(b) ==> event_touches(e, b) && event_writes_buffer(e, b),
        forall|x: BufferId| #[trigger] event_writes_buffer(e, x) ==> t == Some(x),
        forall|x: BufferId| #[trigger]
            event_touches(e, x) || event_states(e, x) ==> x == a || t == Some(x),
{
    reveal(view_on);
    reveal(event_writes_buffer);
    assert(e.reads[0].cells[0].buffer == a);
    assert(view_touches(e.reads[0], a));
    if let Some(b) = t {
        assert(e.writes[0].write_units[0].buffer == b);
        assert(cells_in(e.writes[0].write_units, b));
        assert(view_touches(e.writes[0], b));
    }
    assert forall|x: BufferId| #[trigger] event_touches(e, x) || event_states(e, x) implies x == a
        || t == Some(x) by {
        if event_touches(e, x) {
            if view_touches(e.reads[0], x) {
                lemma_on_touches(e.reads[0], a, x);
            } else {
                lemma_on_touches(e.writes[0], t->0, x);
            }
        }
    }
    assert forall|x: BufferId| #[trigger] event_writes_buffer(e, x) implies t == Some(x) by {
        let k = choose|k: int|
            0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, x);
        assert(k == 0);
    }
}

/// The slot of the fill or the staged copy `j`.
pub open spec fn slot_at(j: nat) -> BufferId {
    BufferId(
        (if j < 8 {
            70 + lane(j as int)
        } else {
            74 + lane(op_place(j) as int)
        }) as nat,
    )
}

/// What fill `j` reads: a weight or an inbox.
pub open spec fn fill_source(j: nat) -> BufferId {
    BufferId(
        if j < 4 {
            26
        } else if j < 8 {
            32
        } else {
            80 + op_place(j) / 4
        },
    )
}

/// A fill moves its source to its slot.
proof fn lemma_fill_moves(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 36,
        is_fill(j),
    ensures
        moves(op_event(j), fill_source(j), Some(slot_at(j))),
        is_slot(slot_at(j)) && !is_slot(fill_source(j)) && fill_source(j).0 != 86,
{
    if j < 8 {
        lemma_load_moves(g1, p, j);
    } else {
        lemma_client_moves(g1, p, j);
    }
}

/// The unit two before a copying one fills, and serves the same value and rank.
proof fn lemma_lane_before(u: int)
    requires
        0 <= u < 12,
        !host_place(u),
    ensures
        u >= 2 && host_place(u - 2),
        lane(u - 2) == lane(u),
{
    assert(u == 2 || u == 3 || u == 6 || u == 7 || u == 10 || u == 11);
}

/// The event two before a staged copy is the fill of its slot, in the same plan.
proof fn lemma_fill_before(j: nat)
    requires
        j < 36,
        is_staged(j),
    ensures
        j >= 2 && is_fill((j - 2) as nat),
        slot_at((j - 2) as nat) == slot_at(j),
        plan_at((j - 2) as nat) == plan_at(j),
{
    if j < 8 {
        lemma_lane_before(j as int);
    } else {
        assert(op_place(j) == j - 8);
        lemma_lane_before(j - 8);
        assert(op_place((j - 2) as nat) == j - 10);
    }
}

/// A staged copy moves its slot to a GPU.
proof fn lemma_copy_moves(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 36,
        is_staged(j),
    ensures
        moves(op_event(j), slot_at(j), Some(BufferId(copy_lands(j)))),
        is_slot(slot_at(j)) && buffer_device(copy_lands(j)).0 < 2,
{
    if j < 8 {
        lemma_load_moves(g1, p, j);
    } else {
        lemma_client_moves(g1, p, j);
    }
}

/// The readback moves the token to the outbox, and the host's read reads the outbox.
proof fn lemma_outbox_moves()
    ensures
        moves(op_event(34), BufferId(42), Some(BufferId(86))),
        moves(op_event(35), BufferId(86), None),
{
    lemma_witness_tail_contracts();
    lemma_block_on(word_of(b_readback()));
    lemma_block_on(word_of(b_token(0)));
    reveal(copy_contract);
}

/// An event that names a host buffer is a fill, a staged copy, the readback or the host's read.
proof fn lemma_host_kinds(g1: OperatorGraph, p: WeightCuts, j: nat, b: BufferId)
    requires
        j < 36,
        buffer_device(b.0).0 >= 2,
        event_touches(op_event(j), b) || event_states(op_event(j), b),
    ensures
        is_fill(j) || is_staged(j) || j == 34 || j == 35,
{
    assert(event_touches(op_event(j), b) || event_accesses(op_event(j), b)) by {
        reveal(event_accesses);
    }
    lemma_op_pos(j);
    lemma_host_buffer(g1, p, j, b);
}

/// Who runs each of them: the host its fills on row 2 and its read on row 3, a driver copy the
/// others.
proof fn lemma_host_runs(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 36,
        is_fill(j) || is_staged(j) || j == 34 || j == 35,
    ensures
        host_run(wit_d(g1, p), op_event(j)) <==> is_fill(j) || j == 35,
        driver_copy(wit_d(g1, p), op_event(j)) <==> is_staged(j) || j == 34,
        is_fill(j) ==> op_event(j).launches[0].device == DeviceId(2),
        j == 35 ==> op_event(j).launches[0].device == DeviceId(3),
{
    lemma_op_pos(j);
    lemma_op_tab(g1, p, j);
    lemma_sub_host(g1, p, op_event(j).launches[0].device);
    if op_event(j).launches[0].peer is Some {
        lemma_sub_host(g1, p, op_event(j).launches[0].peer->0);
    }
}

/// **Each event uses each host buffer that it names in the one way.**
proof fn lemma_used_right(g1: OperatorGraph, p: WeightCuts, j: nat, b: BufferId)
    requires
        j < 36,
        buffer_device(b.0).0 >= 2,
        event_touches(op_event(j), b) || event_states(op_event(j), b),
    ensures
        used_right(wit_d(g1, p), op_event(j), b),
        driver_copy(wit_d(g1, p), op_event(j)) && !event_writes_buffer(op_event(j), b)
            ==> is_staged(j) && b == slot_at(j),
{
    lemma_host_kinds(g1, p, j, b);
    lemma_host_runs(g1, p, j);
    if is_fill(j) {
        lemma_fill_moves(g1, p, j);
        lemma_moved(op_event(j), fill_source(j), Some(slot_at(j)));
    } else if is_staged(j) {
        lemma_copy_moves(g1, p, j);
        lemma_moved(op_event(j), slot_at(j), Some(BufferId(copy_lands(j))));
    } else {
        lemma_outbox_moves();
        lemma_moved(op_event(34), BufferId(42), Some(BufferId(86)));
        lemma_moved(op_event(35), BufferId(86), None);
    }
}

/// An event of a plan is one of the first 36 of the run, by its unit and place.
proof fn lemma_plan_event_at(g1: OperatorGraph, p: WeightCuts, q: nat, u: int, l: int) -> (j: nat)
    requires
        q < 2,
        plan_event(wit_d(g1, p), q, u, l),
    ensures
        j < 36,
        plan_at(j) == q && op_unit(j) == u && op_local(j) == l,
        contract_of(wit_d(g1, p), q, u).events[l] == op_event(j),
{
    let r = wit_run();
    lemma_wit_run();
    lemma_witness_contract_of(g1, p, q, u as nat);
    lemma_load_plan_len(wit_codec());
    lemma_serve_units(wit_codec());
    lemma_witness_all_meet(g1, p);
    assert(r.invocations[q as int] == wit_invocation(q));
    assert(u < wit_n_units(q));
    lemma_witness_unit(q, u as nat);
    assert(meets(
        contract_of(wit_d(g1, p), r.invocations[q as int].plan, u),
        wit_sem(),
        r.invocations[q as int].units[u],
    ));
    assert(l < wit_n_events(q, u as nat));
    lemma_op_index(q, u as nat, l as nat);
    op_index(q, u as nat, l as nat)
}

/// Event `j` names what it touches: a buffer of its plan's frame.
proof fn lemma_names(g1: OperatorGraph, p: WeightCuts, q: nat, b: BufferId, j: nat)
    requires
        j < 36,
        plan_at(j) == q,
        buffer_device(b.0).0 >= 2,
        event_touches(op_event(j), b),
    ensures
        names_host_buffer(wit_d(g1, p), q, op_unit(j) as int, op_local(j) as int, b),
{
    lemma_op_pos(j);
    lemma_event_frame(g1, p, j, b);
    lemma_witness_contract_of(g1, p, q, op_unit(j));
    lemma_witness_unit_in(g1, p, j);
    lemma_witness_contract_events(g1, p, j);
    lemma_frame_device(g1, p, q, b);
    lemma_sub_host(g1, p, buffer_device(b.0));
    reveal(names_host_buffer);
}

/// A buffer of a plan's frame is on the device that the deployment gives it.
proof fn lemma_frame_device(g1: OperatorGraph, p: WeightCuts, q: nat, b: BufferId)
    requires
        q < 2,
        wit_d(g1, p).plans[q as int].frame.buffers.contains_key(b),
    ensures
        coral_spec::execution::plan_verifier::buffer_device(wit_d(g1, p).plans[q as int].frame, b)
            == buffer_device(b.0),
{
    lemma_split_frames(g1, p, run_shape(), wit_codec());
    lemma_load_frame(run_shape());
    lemma_serve_frame(run_shape());
    let f = wit_d(g1, p).plans[q as int].frame;
    assert(f.buffers[b] == own_buffer(b.0) && f.allocs[AllocId(b.0)] == own_alloc(b.0));
}

/// The slot of fill `j` was written by the host.
proof fn lemma_filled(g1: OperatorGraph, p: WeightCuts, q: nat, b: BufferId, j: nat)
    requires
        j < 36,
        plan_at(j) == q,
        is_fill(j) && slot_at(j) == b,
    ensures
        host_buffer_written(wit_d(g1, p), q, b, true),
{
    lemma_op_pos(j);
    lemma_fill_moves(g1, p, j);
    lemma_moved(op_event(j), fill_source(j), Some(b));
    lemma_names(g1, p, q, b, j);
    lemma_host_runs(g1, p, j);
    lemma_witness_contract_of(g1, p, q, op_unit(j));
    reveal(host_buffer_written);
    assert(names_host_buffer(wit_d(g1, p), q, op_unit(j) as int, op_local(j) as int, b));
}

/// The event for a name, and how it uses the buffer.
proof fn lemma_named_use(
    g1: OperatorGraph,
    p: WeightCuts,
    q: nat,
    u: int,
    l: int,
    b: BufferId,
) -> (j: nat)
    requires
        names_host_buffer(wit_d(g1, p), q, u, l, b),
    ensures
        q < 2 && j < 36 && plan_at(j) == q,
        contract_of(wit_d(g1, p), q, u).events[l] == op_event(j),
        buffer_device(b.0).0 >= 2,
        used_right(wit_d(g1, p), op_event(j), b),
        driver_copy(wit_d(g1, p), op_event(j)) && !event_writes_buffer(op_event(j), b)
            ==> host_buffer_written(wit_d(g1, p), q, b, true),
{
    let d = wit_d(g1, p);
    lemma_witness_contract_of(g1, p, 0, 0);
    reveal(names_host_buffer);
    let j = lemma_plan_event_at(g1, p, q, u, l);
    lemma_frame_device(g1, p, q, b);
    lemma_sub_host(g1, p, buffer_device(b.0));
    lemma_used_right(g1, p, j, b);
    if driver_copy(d, op_event(j)) && !event_writes_buffer(op_event(j), b) {
        lemma_fill_before(j);
        lemma_filled(g1, p, q, b, (j - 2) as nat);
    }
    j
}

/// Who names host buffer `b`.
proof fn lemma_run_users(g1: OperatorGraph, p: WeightCuts, q: nat, b: BufferId)
    ensures
        host_buffer_users(wit_d(g1, p), q, b),
{
    reveal(host_buffer_users);
    assert forall|u: int, l: int| #[trigger] names_host_buffer(wit_d(g1, p), q, u, l, b) implies {
        let e = contract_of(wit_d(g1, p), q, u).events[l];
        &&& host_run(wit_d(g1, p), e) || driver_copy(wit_d(g1, p), e)
        &&& event_touches(e, b)
        &&& driver_copy(wit_d(g1, p), e) && !event_writes_buffer(e, b) ==> host_buffer_written(
            wit_d(g1, p),
            q,
            b,
            true,
        )
    } by {
        let j = lemma_named_use(g1, p, q, u, l, b);
    }
}

/// Two events that name host buffer `b` use it alike.
proof fn lemma_run_alike(g1: OperatorGraph, p: WeightCuts, q: nat, b: BufferId)
    ensures
        host_buffer_one_use(wit_d(g1, p), q, b),
{
    reveal(host_buffer_one_use);
    assert forall|u: int, l: int, u2: int, l2: int|
        #![trigger names_host_buffer(wit_d(g1, p), q, u, l, b), names_host_buffer(wit_d(g1, p), q, u2, l2, b)]
        names_host_buffer(wit_d(g1, p), q, u, l, b) && names_host_buffer(
            wit_d(g1, p),
            q,
            u2,
            l2,
            b,
        ) implies {
        let (e, e2) = (
            contract_of(wit_d(g1, p), q, u).events[l],
            contract_of(wit_d(g1, p), q, u2).events[l2],
        );
        &&& (host_run(wit_d(g1, p), e) <==> host_run(wit_d(g1, p), e2)) <==> (event_writes_buffer(
            e,
            b,
        ) <==> event_writes_buffer(e2, b))
        &&& host_run(wit_d(g1, p), e) && host_run(wit_d(g1, p), e2) ==> e.launches[0].device
            == e2.launches[0].device
    } by {
        let j = lemma_named_use(g1, p, q, u, l, b);
        let j2 = lemma_named_use(g1, p, q, u2, l2, b);
    }
}

/// **Each host buffer of the two plans has one use.**
pub proof fn lemma_run_one_use(g1: OperatorGraph, p: WeightCuts)
    ensures
        host_buffers_have_one_use(wit_d(g1, p)),
{
    reveal(host_buffers_have_one_use);
    assert forall|q: nat, b: BufferId|
        q < wit_d(g1, p).plans.len() implies #[trigger] host_buffer_users(wit_d(g1, p), q, b)
        && host_buffer_one_use(wit_d(g1, p), q, b) by {
        lemma_run_users(g1, p, q, b);
        lemma_run_alike(g1, p, q, b);
    }
}

// ---------------------------------------------------------------- The run
/// The trusted rows that say something of a run beside the premises above: the log of all work,
/// what the host did, and what a slot that goes back held. No upload of this run sends such a slot
/// back, so the last of them holds for nothing.
pub open spec fn trusted_rows(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& device_trace_logged(d, r)
    &&& host_thread_logged(d, r, ran)
    &&& host_memory_truthful(d, r, ran)
    &&& kept_slots_truthful(d, r, ran)
}

/// The conditions under which the log's row and the two rows about host work say something, beside
/// those that are premises above. Without them the rows would hold for nothing.
pub open spec fn rows_apply(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& submissions_at_most_once(r) && submitted_launches_ok(d, r) && replays_match(d, r)
        && comm_ordered(d, r)
    &&& host_buffers_have_one_use(d) && host_entries_own(d, r)
    &&& host_works_in_views(d, r, ran)
    &&& engine_duties(d, r) && entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
        && unordered_ops_apart_before(
        d,
        past_run(d, r),
        r.trace.ops.len() as int,
    )
    // With these three the memory's row also says that each source held what it was given.
    &&& names_honest(ran) && sources_apart(ran) && sources_kept(d, r, ran)
}

/// The trusted rows hold of the run, and each but the one about kept slots says something of it.
proof fn lemma_run_rows() -> (ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        physical_premises(run_deployment(), wit_run(), 2),
    ensures
        trusted_rows(run_deployment(), wit_run(), ran),
        rows_apply(run_deployment(), wit_run(), ran),
{
    lemma_run_premises();
    assert(device_trace_logged(run_deployment(), wit_run())) by {
        reveal(run_did);
    }
    lemma_submission_prefix_rules(run_deployment(), wit_run());
    lemma_run_one_use(run_reference_graph(), run_split());
    lemma_host_entries_own(run_deployment(), wit_run());
    assert(unfinished_physical(run_deployment(), wit_run(), 2)) by {
        reveal(unfinished_physical);
    }
    lemma_unfinished(run_deployment(), wit_run(), 2);
    lemma_run_device_safe();
    lemma_witness_device_duties(run_reference_graph(), run_split());
    let rs = lemma_ranges();
    lemma_thread_logged(rs, run_reference_graph(), run_split());
    lemma_memory_truthful(rs, run_reference_graph(), run_split());
    lemma_works_in_views(rs, run_reference_graph(), run_split());
    lemma_names_honest(rs);
    lemma_sources_apart(rs);
    lemma_kept(rs, run_reference_graph(), run_split());
    lemma_sub_kept(run_reference_graph(), run_split());
    coral_theorems::execution::run::past_run::lemma_none_sent_back(
        run_deployment(),
        wit_run(),
        wit_ran(rs),
    );
    wit_ran(rs)
}

/// **One run meets every premise of `theorem_e2e`, and the trusted rows hold of it.** The run is
/// the two-GPU token run, at its last record. `ran` is what the host did in it (`wit_ran`).
pub proof fn lemma_run_premises_together<F: CheckpointFormat>(
    dd: DeploymentData,
    ck: Checkpoint<F>,
    rule: RunRule,
) -> (ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        given(dd, ck),
        rule.words() == claim_words(),
    ensures
        every_premise::<RunOps, RunRule, F, RunNumbers>(run_env(), claim_served(), rule, ck, 2),
        trusted_rows(run_deployment(), wit_run(), ran) && rows_apply(
            run_deployment(),
            wit_run(),
            ran,
        ),
        cut_served(claim_served(), 2) == claim_served(),
        // No item faulted or missed, so the claim speaks of its words: the premise about kernels
        // alone does not say that.
        run_taint(wit_sem(), run_deployment(), wit_run()) == ISet::<ValueId>::empty(),
{
    let w = claim_served();
    lemma_wit_run();
    lemma_run_e2e_sets();
    lemma_run_rule_checked(dd, rule);
    lemma_run_checkpoint(ck);
    assert(physical_premises(w.d, w.r, 2)) by {
        reveal(e2e_physical);
        reveal(unfinished_physical);
    }
    let ran = lemma_run_rows();
    assert(serving_premises(run_env(), w.sem, w.d, w.r, 2)) by {
        reveal(e2e_serving);
        reveal(unfinished_serving);
    }
    let l = <RunRule as DecodeSpec<RunOps>>::links(rule.words());
    rule.lemma_reads();
    lemma_run_requests::<RunOps, RunHeld>(rule);
    assert(request_map_ok(w, l)) by {
        reveal(rule_requests_ok);
    }
    lemma_map_upto_whole(w, l);
    assert(rule_premises::<RunOps, RunRule>(run_env(), w, rule, 2));
    // What `lemma_run_premises` says of it.
    lemma_run_premises();
    ran
}

/// **What the theorem says of that run**, each conclusion with its premises met.
pub proof fn lemma_run_concludes<P: PageReusePolicy, F: CheckpointFormat>(
    dd: DeploymentData,
    ck: Checkpoint<F>,
    rule: RunRule,
)
    requires
        given(dd, ck),
        rule.words() == claim_words(),
    ensures
        physical_safety_holds(run_deployment(), wit_run()),
        serve_holds(wit_sem(), run_deployment(), wit_run()),
        request_dependencies_and_leaves_valid(
            claim_served(),
            <RunRule as DecodeSpec<RunOps>>::links(rule.words()),
            rule_place::<RunOps, RunRule>(rule),
            rule_request::<RunOps, RunRule>(rule),
        ),
        reference_names_full(run_env().policy, run_reference_graph(), full_cert(run_split())),
        serves_checkpoint::<F, RunNumbers>(run_deployment(), wit_run().weights, ck),
{
    let w = claim_served();
    lemma_run_premises_together(dd, ck, rule);
    lemma_list_is_whole::<RunOps, RunRule, F, RunNumbers>(run_env(), w, rule, ck, 2);
    theorem_e2e::<P, RunOps, RunRule, F, RunNumbers>(run_env(), w, rule, ck, 2);
}

} // verus!

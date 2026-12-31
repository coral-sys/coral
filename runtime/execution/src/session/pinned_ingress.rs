//! **The engine's pinned ingress, for records `0..=k`**: the half of `engine_ingress_ok` about
//! leaves at nodes that are no input node (the first part of `lemma_engine_ingress_upto`). Those
//! are the weights, and the zeros of a padding step.
//!
//! It covers two things: every such leaf value has its node's length, and the entry facts of record
//! 0 about weights hold where they arrive. A weight arrives only at record 0, so nothing has to be
//! shown for later records, and what is read is the trace's first memory, which no op changes. It
//! is only about runs whose record 0 has finished. It says nothing of a load that stopped half way,
//! and neither does any conclusion about serving.
//!
//! It follows from three named facts and what the producer already has of the run.
//!
//! `weights_fixed`: what startup fixed (`LoadedWeights`: the load plan, the weights, each entry
//! fact's buffer and bytes) has the right lengths, and each entry fact holds wherever the buffer
//! has those bytes. It involves no run and no file format. It follows from `check_startup`
//! (`lemma_opened_weights_fixed`).
//!
//! `starts_with`: the run has those weights, and its first record is the load step's, of the load
//! plan. The session provides it.
//!
//! `facts_given`: once record 0 was submitted completely, some host unit of it read all bytes of
//! each fact as its source, at the first record's address of the fact's buffer. The path provides
//! it (`lemma_path_holds`): it gives each weight a name above its memory, puts that name in the
//! load record's frame, and hands the checkpoint's bytes to the unit under it. Several units may
//! read one weight, each a part of it for its own device: the source of each is the whole weight.
//!
//! The bytes are in the first memory for this reason: a finished unit's source held its bytes when
//! the unit started (trusted, `host_memory_truthful`), and no op before it stored into a source
//! (`host_works_did`).
//!
//! **Nothing that helps to prove `unfinished_physical` may use this file**, since
//! `lemma_pinned_ingress_through` assumes it.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::checkpoint::lemma_weight_length;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use super::opened::{lemma_opened_weights, CheckedLoadPlan};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{frame_names, lemma_load_name};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::held::logs_extended;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::loader::entry::{
    entry_checked, entry_loaded, fact_checked, weight_buffer_bytes, leaf_named, leaf_of,
    leaf_value, lemma_entry_lands, array_at, EntryState, CheckedCheckpoint,
};
#[cfg(verus_keep_ghost)]
use crate::session::block_stays::{block_given, part_given};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::{runs_agree_on_path, same_shape};
#[cfg(verus_keep_ghost)]
use crate::session::path::run_same::lemma_same_sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::{host_works_did, source_unwritten};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{HostWorkEntry, holds_at, host_work_did, source_byte};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{agree_on, DeviceId, MemRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::seal_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{invocations_replay_through, unfinished_physical};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_unfinished;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    EventRef, finished, has_op, logged, op_ref, parts, invocations_complete, invocations_args_ok,
    device_trace_wf,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lemma_invocations_complete;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::loader::{checkpoint_weights, lemma_weight_source};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::source_leaf;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::GraphData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{asserts_den, DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::{
    codecs_match, operator_graph_matches, is_weight, model_matches, weight_source_ok, weights_ok,
    ModelData,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{links_ok, load_stage_ok, weights_loaded as weights_at_load};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::records_extend;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, is_host, invocation_entry, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{ok_value, CodecEnv, Outcome};
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId, instantiated, is_pad};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::step_graph_extends;
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, holds, Addr, ItemKey, Mem};
use coral_spec::execution::memory::BufferId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::leaf_ingress_ok_through;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    arrives, assert_node, entry_of, holds_for, in_invocation, input_node, is_ingress_assert,
    leaf_env, run_wf, Run,
};
use vstd::prelude::*;

verus! {

/// What startup fixed about the weights, without any file format.
pub ghost struct LoadedWeights {
    /// The load plan, which record 0 runs.
    pub plan: nat,
    /// The run's weights.
    pub weights: IMap<GraphNodeId, Tensor>,
    /// Each entry fact of the load plan, in order: the host buffer that it reads, and the bytes
    /// that this buffer starts with.
    // verus-lint: allow(bytes): a weight file's bytes, as the core memory model's Mem.bytes holds them
    pub facts: Seq<(BufferId, Seq<u8>)>,
}

/// What the verified startup `o` fixed, for the checkpoint files `files`.
pub closed spec fn loaded_weights<F: CheckpointFormat>(
    o: CheckedLoadPlan,
    files: Seq<CheckpointFile<F>>,
) -> LoadedWeights {
    LoadedWeights {
        plan: o.plan(),
        weights: o.weights(),
        facts: Seq::new(
            o.facts().len(),
            |i: int|
                {
                    (
                        BufferId(o.facts()[i].1.buffer as nat),
                        weight_buffer_bytes(
                            files,
                            o.places().of(o.facts()[i].0 as int),
                            o.facts()[i].1,
                        ),
                    )
                },
        ),
    }
}

/// What `loaded_weights` says of the entry facts: fact `x` has the buffer of verified startup's
/// fact `x`, with the bytes of its weight in the files. Its load plan and weights are verified
/// startup's, which `lemma_starts_with_of` compares with the run's.
pub proof fn lemma_load_fix<F: CheckpointFormat>(o: CheckedLoadPlan, files: Seq<CheckpointFile<F>>)
    ensures
        loaded_weights(o, files).plan == o.plan() && loaded_weights(o, files).weights
            == o.weights(),
        loaded_weights(o, files).facts.len() == o.facts().len(),
        forall|x: int|
            #![trigger loaded_weights(o, files).facts[x]]
            #![trigger o.facts()[x]]
            0 <= x < o.facts().len() ==> loaded_weights(o, files).facts[x] == (
                BufferId(o.facts()[x].1.buffer as nat),
                weight_buffer_bytes(files, o.places().of(o.facts()[x].0 as int), o.facts()[x].1),
            ),
{
}

/// The key under which every record names the load step.
pub closed spec fn load_name() -> ItemKey {
    ItemKey { group: -1, index: 0 }
}

/// Memory `m` has the bytes `b` from address `at` on.
#[verifier::opaque]
// verus-lint: allow(bytes): repeats the core memory model's bytes (Mem.bytes)
pub closed spec fn bytes_at(m: Mem, at: Addr, b: Seq<u8>) -> bool {
    forall|k: int|
        0 <= k < b.len() ==> #[trigger] m.bytes.contains_key(addr_plus(at, k)) && m.bytes[addr_plus(
            at,
            k,
        )] == b[k]
}

/// `at` is a place where the load plan's fact about leaf node `n` has to hold: buffer `im.0` has
/// the bytes `im.1`, and the load key names a step at which the leaf's value is `v`.
#[verifier::opaque]
// verus-lint: allow(bytes): a weight file's bytes, as the core memory model's Mem.bytes holds them
pub closed spec fn weight_there(
    at: EntryState,
    n: GraphNodeId,
    v: Tensor,
    im: (BufferId, Seq<u8>),
) -> bool {
    let id = ValueId { step: at.names[load_name()], node: n };
    &&& at.args.base.contains_key(im.0) && bytes_at(at.m, at.args.base[im.0], im.1)
    &&& at.names.contains_key(load_name())
    &&& at.env.contains_key(id) && at.env[id] == Outcome::Ok(v)
}

/// **What startup fixed is right**: each weight has its node's length, and each entry fact of the
/// load plan is about a weight and holds wherever its buffer has its bytes and the load key names a
/// step with that weight.
#[verifier::opaque]
pub closed spec fn weights_fixed(cx: CodecEnv, d: Deployment, f: LoadedWeights) -> bool {
    &&& f.plan < d.plans.len() && f.facts.len() == d.plans[f.plan as int].entry.len()
    &&& forall|id: ValueId|
        f.weights.contains_key(id.node) ==> f.weights[id.node].len() == #[trigger] (optimized_graph(
            d,
        ).lens)(id)
    &&& forall|x: int|
        0 <= x < f.facts.len() ==> f.weights.contains_key(
            assert_node(#[trigger] d.plans[f.plan as int].entry[x]),
        )
    &&& forall|x: int, at: EntryState|
        0 <= x < f.facts.len() && #[trigger] weight_there(
            at,
            assert_node(d.plans[f.plan as int].entry[x]),
            f.weights[assert_node(d.plans[f.plan as int].entry[x])],
            f.facts[x],
        ) ==> holds(cx, at.m, at.args, at.names, d.plans[f.plan as int].entry[x], at.env)
}

/// The run starts with the weights that startup fixed, and its first record, if it has one, is the
/// load: it runs the load plan and the step graph's step 0, a step of the load stage, which the
/// load key names.
#[verifier::opaque]
pub closed spec fn starts_with(r: Run, l: LinksV, f: LoadedWeights) -> bool {
    &&& r.weights == f.weights
    &&& r.invocations.len() > 0 ==> {
        &&& r.invocations[0].plan == f.plan
        &&& r.invocations[0].steps.contains(StepId(0))
        &&& r.invocations[0].names.contains_key(load_name()) && r.invocations[0].names[load_name()]
            == StepId(0)
        &&& r.step_graph.steps.len() > 0 && r.step_graph.steps[0].stage == l.load_stage
    }
}

/// A run that satisfies `starts_with` and has a record has the load's step.
pub proof fn lemma_starts_loaded(r: Run, l: LinksV, f: LoadedWeights)
    requires
        starts_with(r, l, f) && r.invocations.len() > 0,
    ensures
        r.step_graph.steps.len() > 0,
{
    reveal(starts_with);
}

/// **`starts_with`, from its clauses**, for the session, which has the run, the load plan and the
/// weights. The key `(-1, 0)` is the load key; `lemma_load_name` (`frame_names` in
/// coral-runtime-table-checks) shows that the names of a load record contain it.
pub proof fn lemma_starts_with_of(r: Run, l: LinksV, f: LoadedWeights)
    requires
        r.weights == f.weights,
        r.invocations.len() > 0 ==> {
            &&& r.invocations[0].plan == f.plan
            &&& r.invocations[0].steps.contains(StepId(0))
            &&& r.invocations[0].names.contains_key(ItemKey { group: -1, index: 0 })
                && r.invocations[0].names[ItemKey { group: -1, index: 0 }] == StepId(0)
            &&& r.step_graph.steps.len() > 0 && r.step_graph.steps[0].stage == l.load_stage
        },
    ensures
        starts_with(r, l, f),
{
    reveal(starts_with);
}

/// **If a run satisfies `starts_with`, so does a run that extends it**: its weights are the same,
/// and its first record and step are kept. A run without a record must be extended to one without a
/// record.
pub proof fn lemma_starts_later(r0: Run, r1: Run, l: LinksV, f: LoadedWeights)
    requires
        starts_with(r0, l, f),
        r0.invocations.len() > 0 || r1.invocations.len() == 0,
        r1.weights == r0.weights,
        step_graph_extends(r0.step_graph, r1.step_graph),
        records_extend(r0.invocations, r1.invocations),
    ensures
        starts_with(r1, l, f),
{
    reveal(starts_with);
    reveal(records_extend);
    if r1.invocations.len() > 0 {
        assert(r1.invocations[0].plan == r0.invocations[0].plan);
        assert(r1.step_graph.steps[0] == r0.step_graph.steps[0]);
    }
}

/// The names of a record that runs no request's step give the load step under the load key.
pub proof fn lemma_load_names()
    ensures
        frame_names(Seq::empty(), StepId(0)).contains_key(load_name()),
        frame_names(Seq::empty(), StepId(0))[load_name()] == StepId(0),
{
    lemma_load_name(Seq::empty(), StepId(0));
}

// ---------------------------------------------------------------- From verified startup's checks
/// **`weights_fixed`, from what `check_startup` checked** and the plan verifier's match of the plan
/// and the model.
pub proof fn lemma_opened_weights_fixed<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    dd: DeploymentData,
    load: int,
    k: Checkpoint<F>,
)
    requires
        model_matches(k.model, dd),
        o.checked::<F, C>(k.model, dd, load, k.files, k.pins),
    ensures
        weights_fixed(codecs_of::<C>(dd.policy.codecs@), dd.den(), loaded_weights(o, k.files)),
{
    let (d, f, cx) = (dd.den(), loaded_weights(o, k.files), codecs_of::<C>(dd.policy.codecs@));
    reveal(weights_fixed);
    reveal(CheckedLoadPlan::checked);
    reveal(entry_checked);
    let entry = dd.plans@[load].entry@;
    assert(d.plans[load].entry =~= asserts_den(entry) && d.plans.len() == dd.plans@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert forall|id: ValueId| f.weights.contains_key(id.node) implies f.weights[id.node].len()
        == #[trigger] (optimized_graph(d).lens)(id) by {
        lemma_opened_length::<F, C>(o, dd, load, k, id);
    }
    assert forall|x: int| 0 <= x < f.facts.len() implies f.weights.contains_key(
        assert_node(#[trigger] d.plans[load].entry[x]),
    ) by {
        lemma_fact_node::<F, C>(o, dd, load, k, x);
        assert(d.plans[load].entry[x] == entry[x].den());
    }
    assert forall|x: int, at: EntryState|
        0 <= x < f.facts.len() && #[trigger] weight_there(
            at,
            assert_node(d.plans[load].entry[x]),
            f.weights[assert_node(d.plans[load].entry[x])],
            f.facts[x],
        ) implies holds(cx, at.m, at.args, at.names, d.plans[load].entry[x], at.env) by {
        assert(d.plans[load].entry[x] == entry[x].den());
        lemma_fact_lands::<F, C>(o, dd, load, k, x, at);
    }
}

/// A weight of verified startup has the length of its node.
proof fn lemma_opened_length<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    dd: DeploymentData,
    load: int,
    k: Checkpoint<F>,
    id: ValueId,
)
    requires
        model_matches(k.model, dd),
        o.checked::<F, C>(k.model, dd, load, k.files, k.pins),
        o.weights().contains_key(id.node),
    ensures
        o.weights()[id.node].len() == (optimized_graph(dd.den()).lens)(id),
{
    // Any run that starts with the checked weights will do: the length does not depend on the rest
    // of it.
    let r = Run { weights: o.weights(), ..arbitrary::<Run>() };
    lemma_opened_weights::<F, C>(o, k.model, dd, load, r, k);
    reveal(CheckedLoadPlan::checked);
    let m = k.model;
    let i = lemma_weight_source::<F, C>(m, k.files, id.node);
    assert(coral_runtime_plugin::plugin::checkpoint::served::weight_leaf(
        dd.den().reference_graph,
        id.node,
    )) by {
        reveal(codecs_match);
        reveal(weights_ok);
        reveal(operator_graph_matches);
        reveal(DeploymentData::den);
        reveal(GraphData::den);
        assert(weight_source_ok(m.graph, m.weights@[i]));
        assert(is_weight(m.graph, id.node.base as int));
        assert(m.graph.den().nodes.contains_key(id.node));
    }
    lemma_weight_length::<F, C>(dd.den(), r, k, id);
}

/// Entry fact `x` of the load plan is about the leaf of its weight row, which is among verified
/// startup's weights.
proof fn lemma_fact_node<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    dd: DeploymentData,
    load: int,
    k: Checkpoint<F>,
    x: int,
)
    requires
        model_matches(k.model, dd),
        o.checked::<F, C>(k.model, dd, load, k.files, k.pins),
        0 <= x < dd.plans@[load].entry@.len(),
    ensures
        assert_node(dd.plans@[load].entry@[x].den()) == source_leaf(
            k.model.weights@[o.facts()[x].0 as int],
        ),
        o.weights().contains_key(assert_node(dd.plans@[load].entry@[x].den())),
{
    let r = Run { weights: o.weights(), ..arbitrary::<Run>() };
    lemma_opened_weights::<F, C>(o, k.model, dd, load, r, k);
    reveal(crate::session::checkpoint::weights_loaded);
    reveal(coral_runtime_runner::loader::weights_from_checkpoint);
    reveal(CheckedLoadPlan::checked);
    reveal(entry_checked);
    reveal(fact_checked);
    let entry = dd.plans@[load].entry@;
    let f = o.facts()[x];
    assert(fact_checked::<F, C>(
        entry[x],
        k.model,
        k.files,
        o.places(),
        dd.policy.codecs@,
        (f.0 as int, f.1),
    ));
}

/// Entry fact `x` of the load plan holds where its buffer has its bytes and the load key names its
/// weight.
proof fn lemma_fact_lands<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    dd: DeploymentData,
    load: int,
    k: Checkpoint<F>,
    x: int,
    at: EntryState,
)
    requires
        model_matches(k.model, dd),
        o.checked::<F, C>(k.model, dd, load, k.files, k.pins),
        0 <= x < dd.plans@[load].entry@.len(),
        weight_there(
            at,
            assert_node(dd.plans@[load].entry@[x].den()),
            o.weights()[assert_node(dd.plans@[load].entry@[x].den())],
            loaded_weights(o, k.files).facts[x],
        ),
    ensures
        holds(
            codecs_of::<C>(dd.policy.codecs@),
            at.m,
            at.args,
            at.names,
            dd.plans@[load].entry@[x].den(),
            at.env,
        ),
{
    // The fact is taken alone, since the others may be about leaves of which this place says
    // nothing.
    let a = dd.plans@[load].entry@[x];
    let g = o.facts()[x];
    let one = CheckedCheckpoint {
        model: k.model,
        files: k.files,
        at: o.places(),
        table: dd.policy.codecs@,
        found: seq![g],
    };
    lemma_fact_node::<F, C>(o, dd, load, k, x);
    reveal(CheckedLoadPlan::checked);
    assert(entry_checked::<F, C>(seq![a], one.model, one.files, one.at, one.table, one.found)
        && g.1.key == (-1i64, 0i64)) by {
        reveal(entry_checked);
        reveal(fact_checked);
        assert(fact_checked::<F, C>(
            a,
            k.model,
            k.files,
            o.places(),
            dd.policy.codecs@,
            (g.0 as int, g.1),
        ));
    }
    assert(leaf_of(at, a, g.1) == ValueId {
        step: at.names[load_name()],
        node: assert_node(a.den()),
    }) by {
        reveal(fact_checked);
        reveal(entry_checked);
        assert(fact_checked::<F, C>(
            a,
            k.model,
            k.files,
            o.places(),
            dd.policy.codecs@,
            (g.0 as int, g.1),
        ));
    }
    let im = loaded_weights(o, k.files).facts[x];
    assert(x < o.facts().len()) by {
        reveal(entry_checked);
    }
    assert(leaf_named(at, a, g.1) && leaf_value(at, a, g.1) == o.weights()[assert_node(a.den())])
        by {
        reveal(weight_there);
        reveal(leaf_named);
    }
    assert(at.args.base.contains_key(im.0) && array_at(at.m, at.args.base[im.0], im.1)) by {
        reveal(weight_there);
        reveal(array_at);
        reveal(bytes_at);
    }
    assert(entry_loaded::<F, C>(at, seq![a], one)) by {
        reveal(entry_loaded);
        assert(seq![a][0] == a && one.found[0] == g);
    }
    reveal(codecs_match);
    lemma_entry_lands::<F, C>(at, seq![a], one);
    assert(seq![a][0] == a);
}

// ---------------------------------------------------------------- Where the facts' bytes are
/// The first record starts with each fact's bytes at the address of its buffer.
#[verifier::opaque]
spec fn facts_there(r: Run, f: LoadedWeights) -> bool {
    forall|x: int|
        0 <= x < f.facts.len() ==> r.invocations[0].args.base.contains_key(
            (#[trigger] f.facts[x]).0,
        ) && bytes_at(
            invocation_entry(r.invocations[0]),
            r.invocations[0].args.base[f.facts[x].0],
            f.facts[x].1,
        )
}

/// Part `p` is the whole of the fact `im`: all its bytes, for its buffer.
// verus-lint: allow(bytes): a weight file's bytes, as the core memory model's Mem.bytes holds them
spec fn whole_part(p: InboxPart, im: (BufferId, Seq<u8>)) -> bool {
    BufferId(p.buffer.0 as nat) == im.0 && p.start == 0 && p.end == im.1.len()
}

/// The first record was submitted completely: every part of each of its events is in its row's log.
/// This is false of a load that stopped half way.
#[verifier::opaque]
pub closed spec fn first_whole(d: Deployment, r: Run) -> bool {
    &&& r.invocations.len() > 0
    &&& forall|u: int, j: int, dev: DeviceId|
        0 <= u < r.invocations[0].units.len() && 0 <= j < r.invocations[0].units[u].events.len()
            && #[trigger] parts(
            d,
            r,
            EventRef { step: 0, unit: u as nat, local: j as nat },
        ).contains(dev) ==> exists|n: int| #[trigger]
            logged(r.logs, dev, n, EventRef { step: 0, unit: u as nat, local: j as nat })
}

/// The entry fact `im` was given to a host unit of record 0 as its source, with all of its bytes.
/// `facts_given` uses this name so that a proof can establish it one fact at a time.
// verus-lint: allow(bytes): a weight file's bytes, as the core memory model's Mem.bytes holds them
pub closed spec fn fact_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    im: (BufferId, Seq<u8>),
) -> bool {
    exists|p: InboxPart| #[trigger] whole_part(p, im) && block_given(d, r, ran, 0, seq![p], im.1)
}

/// If the first record was submitted completely, each entry fact of the load plan was given to a
/// host unit of it as its source, with the fact's bytes: the unit reads the weight from the
/// checkpoint's own bytes, under the name that the record's arguments have for the buffer. Nothing
/// is said of a load that stopped half way, since some of its units never ran.
#[verifier::opaque]
pub closed spec fn facts_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    f: LoadedWeights,
) -> bool {
    first_whole(d, r) ==> forall|x: int|
        #![trigger f.facts[x]]
        #![trigger fact_given(d, r, ran, f.facts[x])]
        0 <= x < f.facts.len() ==> fact_given(d, r, ran, f.facts[x])
}

/// One fact of `facts_given`: entry `at` of a host's log gave the whole fact `im`, as part
/// `p` of the block `im.1`, to a unit of record 0.
// verus-lint: allow(bytes): a weight file's bytes, as the core memory model's Mem.bytes holds them
pub proof fn lemma_fact_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    im: (BufferId, Seq<u8>),
    p: InboxPart,
    at: (DeviceId, int, EventRef),
)
    requires
        BufferId(p.buffer.0 as nat) == im.0 && p.start == 0 && p.end == im.1.len(),
        part_given(d, r, ran, 0, p, im.1, at),
    ensures
        fact_given(d, r, ran, im),
{
    reveal(block_given);
    assert(whole_part(p, im));
    assert(seq![p][0] == p && part_given(d, r, ran, 0, seq![p][0], im.1, at));
}

/// What `fact_given` says, for a proof outside this module: the part and the entry that
/// `lemma_fact_given` takes.
pub(crate) proof fn lemma_fact_given_at(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    im: (BufferId, Seq<u8>),
) -> (o: (InboxPart, (DeviceId, int, EventRef)))
    requires
        fact_given(d, r, ran, im),
    ensures
        BufferId(o.0.buffer.0 as nat) == im.0 && o.0.start == 0 && o.0.end == im.1.len(),
        part_given(d, r, ran, 0, o.0, im.1, o.1),
{
    let p = choose|p: InboxPart| #[trigger]
        whole_part(p, im) && block_given(d, r, ran, 0, seq![p], im.1);
    reveal(block_given);
    assert(seq![p][0] == p);
    let at = choose|at: (DeviceId, int, EventRef)| #[trigger]
        part_given(d, r, ran, 0, seq![p][0], im.1, at);
    (p, at)
}

/// **`facts_given`, from each fact** (`lemma_fact_given`). This is for a load that was submitted
/// completely; for one that stopped, `lemma_stopped_load_keeps` gives the clause.
pub proof fn lemma_facts_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    f: LoadedWeights,
)
    requires
        forall|x: int| 0 <= x < f.facts.len() ==> #[trigger] fact_given(d, r, ran, f.facts[x]),
    ensures
        facts_given(d, r, ran, f),
{
    reveal(facts_given);
}

/// Run `after` starts with the record that `before` starts with: with the same plan and arguments,
/// and as many units and events. If `after` has no record, nothing is required.
#[verifier::opaque]
pub open spec fn first_kept(r0: Run, r1: Run) -> bool {
    r1.invocations.len() > 0 ==> {
        let (a, b) = (r0.invocations[0], r1.invocations[0]);
        &&& r0.invocations.len() > 0 && b.plan == a.plan && b.args == a.args && b.units.len()
            == a.units.len()
        &&& forall|u: int|
            0 <= u < a.units.len() ==> (#[trigger] b.units[u]).events.len()
                == a.units[u].events.len()
    }
}

/// A part that the first record's block gave stays given while the logs and the host's work only
/// grow.
proof fn lemma_part_kept(
    d: Deployment,
    r: (Run, Run),
    ran: (IMap<(DeviceId, int), HostWorkEntry>, IMap<(DeviceId, int), HostWorkEntry>),
    p: InboxPart,
    block: Seq<u8>,
    at: (DeviceId, int, EventRef),
)
    requires
        part_given(d, r.0, ran.0, 0, p, block, at),
        r.1.invocations.len() > 0 && first_kept(r.0, r.1),
        logs_extended(r.0.logs, r.1.logs) && ran.0.submap_of(ran.1),
    ensures
        part_given(d, r.1, ran.1, 0, p, block, at),
{
    let (h, n, e) = at;
    reveal(part_given);
    assert(r.1.invocations[0].args == r.0.invocations[0].args && r.1.invocations[0].units.len()
        == r.0.invocations[0].units.len()) by {
        reveal(first_kept);
    }
    assert(r.1.invocations[0].units[e.unit as int].events.len()
        == r.0.invocations[0].units[e.unit as int].events.len()) by {
        reveal(first_kept);
    }
    assert(logged(r.1.logs, h, n, e)) by {
        reveal(logs_extended);
        assert(r.0.logs.contains_key(h));
        let (l0, l1) = (r.0.logs[h], r.1.logs[h]);
        assert(l0.is_prefix_of(l1) && l1.subrange(0, l0.len() as int)[n] == l1[n]);
    }
    assert(ran.1.contains_key((h, n)) && ran.1[(h, n)] == ran.0[(h, n)]) by {
        assert(ran.0.contains_key((h, n)));
    }
}

/// **A fact that was given stays given** as the logs, and what the hosts ran, grow. `r` and
/// `ran`: before and after a call.
// verus-lint: allow(bytes): a weight file's bytes, as the core memory model's Mem.bytes holds them
pub proof fn lemma_fact_kept(
    d: Deployment,
    r: (Run, Run),
    ran: (IMap<(DeviceId, int), HostWorkEntry>, IMap<(DeviceId, int), HostWorkEntry>),
    im: (BufferId, Seq<u8>),
)
    requires
        fact_given(d, r.0, ran.0, im),
        r.1.invocations.len() > 0 && first_kept(r.0, r.1),
        logs_extended(r.0.logs, r.1.logs) && ran.0.submap_of(ran.1),
    ensures
        fact_given(d, r.1, ran.1, im),
{
    let p = choose|p: InboxPart| #[trigger]
        whole_part(p, im) && block_given(d, r.0, ran.0, 0, seq![p], im.1);
    reveal(block_given);
    assert(seq![p][0] == p);
    let at = choose|at: (DeviceId, int, EventRef)| #[trigger]
        part_given(d, r.0, ran.0, 0, seq![p][0], im.1, at);
    lemma_part_kept(d, r, ran, p, im.1, at);
    lemma_fact_given(d, r.1, ran.1, im, p, at);
}

/// **`facts_given` is preserved if no log changed** and the first record is the same, as after a
/// refused call.
pub proof fn lemma_facts_same(
    d: Deployment,
    r: (Run, Run),
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    f: LoadedWeights,
)
    requires
        facts_given(d, r.0, ran, f),
        first_kept(r.0, r.1) && r.1.logs == r.0.logs,
    ensures
        facts_given(d, r.1, ran, f),
{
    reveal(facts_given);
    if first_whole(d, r.1) {
        assert(first_whole(d, r.0)) by {
            reveal(first_whole);
            reveal(first_kept);
            assert forall|u: int, j: int, dev: DeviceId|
                0 <= u < r.0.invocations[0].units.len() && 0 <= j
                    < r.0.invocations[0].units[u].events.len() && #[trigger] parts(
                    d,
                    r.0,
                    EventRef { step: 0, unit: u as nat, local: j as nat },
                ).contains(dev) implies exists|n: int| #[trigger]
                logged(r.0.logs, dev, n, EventRef { step: 0, unit: u as nat, local: j as nat }) by {
                let e = EventRef { step: 0, unit: u as nat, local: j as nat };
                assert(r.1.invocations[0].units[u].events.len()
                    == r.0.invocations[0].units[u].events.len());
                assert(parts(d, r.1, e) == parts(d, r.0, e));
                assert(parts(d, r.1, e).contains(dev));
            }
        }
        assert(r.1.invocations.len() > 0) by {
            reveal(first_whole);
        }
        assert(logs_extended(r.0.logs, r.1.logs)) by {
            reveal(logs_extended);
            assert forall|x: DeviceId| #[trigger]
                r.0.logs.contains_key(x) implies r.0.logs[x].is_prefix_of(r.1.logs[x]) by {
                assert(r.0.logs[x].subrange(0, r.0.logs[x].len() as int) =~= r.0.logs[x]);
            }
        }
        assert forall|x: int| 0 <= x < f.facts.len() implies #[trigger] fact_given(
            d,
            r.1,
            ran,
            f.facts[x],
        ) by {
            assert(fact_given(d, r.0, ran, f.facts[x]));
            lemma_fact_kept(d, r, (ran, ran), f.facts[x]);
        }
    }
}

/// For a run without a record `facts_given` holds trivially.
pub proof fn lemma_facts_none(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    f: LoadedWeights,
)
    requires
        r.invocations.len() == 0,
    ensures
        facts_given(d, r, ran, f),
{
    reveal(facts_given);
    reveal(first_whole);
}

/// A first record that finished was submitted completely.
proof fn lemma_finished_whole(d: Deployment, r: Run, k: nat)
    requires
        invocations_complete(d, r, k as int),
        r.invocations.len() > 0,
    ensures
        first_whole(d, r),
{
    lemma_invocations_complete(d, r, k as int);
    assert forall|u: int, j: int, dev: DeviceId|
        0 <= u < r.invocations[0].units.len() && 0 <= j < r.invocations[0].units[u].events.len()
            && #[trigger] parts(
            d,
            r,
            EventRef { step: 0, unit: u as nat, local: j as nat },
        ).contains(dev) implies exists|n: int| #[trigger]
        logged(r.logs, dev, n, EventRef { step: 0, unit: u as nat, local: j as nat }) by {
        let k2 = 0int;
        assert(EventRef { step: 0, unit: u as nat, local: j as nat } == EventRef {
            step: k2 as nat,
            unit: u as nat,
            local: j as nat,
        });
        assert(parts(d, r, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }).contains(
            dev,
        ));
    }
    reveal(first_whole);
}

/// If the load stopped before event `e` was handed to row `dev`, `facts_given` holds, whatever its
/// units were given. So a session keeps the clause through a failed load.
pub proof fn lemma_stopped_load_keeps(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    f: LoadedWeights,
    e: EventRef,
    dev: DeviceId,
)
    requires
        e.step == 0 && r.invocations.len() > 0,
        e.unit < r.invocations[0].units.len() && e.local
            < r.invocations[0].units[e.unit as int].events.len(),
        parts(d, r, e).contains(dev),
        forall|n: int| !#[trigger] logged(r.logs, dev, n, e),
    ensures
        facts_given(d, r, ran, f),
{
    reveal(facts_given);
    if first_whole(d, r) {
        reveal(first_whole);
        let (u, j) = (e.unit as int, e.local as int);
        assert(e == EventRef { step: 0, unit: u as nat, local: j as nat });
        assert(parts(d, r, EventRef { step: 0, unit: u as nat, local: j as nat }).contains(dev));
        let n = choose|n: int| #[trigger]
            logged(r.logs, dev, n, EventRef { step: 0, unit: u as nat, local: j as nat });
        assert(logged(r.logs, dev, n, e));
    }
}

/// The finished op of event `e` of the first record.
proof fn lemma_first_op(d: Deployment, r: Run, k: nat, e: EventRef) -> (x: int)
    requires
        invocations_complete(d, r, k as int),
        e.step == 0 && r.invocations.len() > 0,
        e.unit < r.invocations[0].units.len(),
        e.local < r.invocations[0].units[e.unit as int].events.len(),
    ensures
        0 <= x < r.trace.ops.len(),
        op_ref(r.trace.ops[x]) == e,
        finished(r.trace.ops[x]),
{
    reveal(invocations_complete);
    assert(has_op(r, 0, e.unit as int, e.local as int));
    reveal(has_op);
    let x = choose|x: int|
        0 <= x < r.trace.ops.len() && #[trigger] r.trace.ops[x].step == 0 && r.trace.ops[x].unit
            == e.unit && r.trace.ops[x].local == e.local;
    assert(r.trace.ops[x].step <= k);
    x
}

/// No op before `x` stored into the range of source `w`, so the range held at the start of the
/// trace what it held at op `x`.
proof fn lemma_back_to_first(r: Run, w: HostWorkEntry, x: int)
    requires
        device_trace_wf(r.trace),
        0 <= x < r.trace.ops.len(),
        source_unwritten(r, w, x),
        w matches HostWorkEntry::Unit { src, from, .. } && from.len() == src.len,
    ensures
        agree_on(r.trace.ops[x].event.m0, r.trace.mem0, w->Unit_src.addrs()),
    decreases x,
{
    if x > 0 {
        let e = r.trace.ops[x - 1].event;
        assert(e.m1 == r.trace.ops[x - 1 + 1].event.m0);
        assert(source_unwritten(r, w, x - 1)) by {
            reveal(source_unwritten);
        }
        lemma_back_to_first(r, w, x - 1);
        assert forall|a: Addr| #[trigger]
            w->Unit_src.addrs().contains(a) implies e.stores.complement().contains(a) by {
            reveal(source_unwritten);
            assert(source_byte(w, a) is Some);
        }
    }
}

/// **From where the units read**: a source holds its bytes when its unit starts, and no op before
/// the unit stored into it, so the trace's first memory has them. That memory is the first record's
/// entry.
proof fn lemma_there_from_sources(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    f: LoadedWeights,
    k: nat,
)
    requires
        unfinished_physical(d, r, k),
        host_works_did(d, r, ran),
        facts_given(d, r, ran, f),
    ensures
        facts_there(r, f),
{
    reveal(facts_there);
    reveal(facts_given);
    let (ran, args) = (ran, r.invocations[0].args);
    lemma_unfinished(d, r, k);
    lemma_finished_whole(d, r, k);
    assert forall|x: int| 0 <= x < f.facts.len() implies args.base.contains_key(
        (#[trigger] f.facts[x]).0,
    ) && bytes_at(invocation_entry(r.invocations[0]), args.base[f.facts[x].0], f.facts[x].1) by {
        let im = f.facts[x];
        let p = choose|p: InboxPart| #[trigger]
            whole_part(p, im) && block_given(d, r, ran, 0, seq![p], im.1);
        lemma_given_first(d, r, ran, k, p, im);
        assert(r.trace.mem0 == invocation_entry(r.invocations[0])) by {
            reveal(invocations_replay_through);
        }
    }
}

/// `lemma_there_from_sources`, for one fact.
proof fn lemma_given_first(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
    p: InboxPart,
    im: (BufferId, Seq<u8>),
)
    requires
        unfinished_physical(d, r, k),
        host_works_did(d, r, ran),
        whole_part(p, im),
        block_given(d, r, ran, 0, seq![p], im.1),
    ensures
        r.invocations[0].args.base.contains_key(im.0),
        bytes_at(r.trace.mem0, r.invocations[0].args.base[im.0], im.1),
{
    lemma_unfinished(d, r, k);
    reveal(block_given);
    assert(seq![p][0] == p);
    let g = choose|g: (DeviceId, int, EventRef)| #[trigger]
        part_given(d, r, ran, 0, seq![p][0], im.1, g);
    let (h, n, e) = g;
    let w = ran[(h, n)];
    let (src, from, at) = (w->Unit_src, w->Unit_from, r.invocations[0].args.base[im.0]);
    assert(is_host(d.devices, h) && logged(r.logs, h, n, e) && ran.contains_key((h, n)) && w is Unit
        && e.step == 0 && e.unit < r.invocations[0].units.len() && e.local
        < r.invocations[0].units[e.unit as int].events.len()) by {
        reveal(part_given);
    }
    assert(r.invocations[0].args.base.contains_key(im.0) && from =~= im.1 && src.len == from.len()
        && src.addr() == at) by {
        reveal(part_given);
    }
    let x = lemma_first_op(d, r, k, e);
    assert(logged(r.logs, h, n, op_ref(r.trace.ops[x])));
    assert(host_work_did(w, r.trace.ops[x], true) && source_unwritten(r, w, x)) by {
        reveal(host_works_did);
    }
    assert(holds_at(r.trace.ops[x].event.m0, src, from)) by {
        reveal(host_work_did);
    }
    lemma_back_to_first(r, w, x);
    lemma_range_bytes(r.trace.ops[x].event.m0, r.trace.mem0, src, from);
}

/// If memory `m` holds `b` in range `x` and `m0` agrees with it there, then `m0` has the bytes `b`
/// from the range's first address on.
proof fn lemma_range_bytes(m: Mem, m0: Mem, x: MemRange, b: Seq<u8>)
    requires
        holds_at(m, x, b),
        agree_on(m, m0, x.addrs()),
    ensures
        bytes_at(m0, x.addr(), b),
{
    reveal(holds_at);
    reveal(bytes_at);
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m0.bytes.contains_key(
        addr_plus(x.addr(), i),
    ) && m0.bytes[addr_plus(x.addr(), i)] == b[i] by {
        let a = Addr { device: x.device(), offset: x.base() + i };
        assert(addr_plus(x.addr(), i) == a);
        assert(m.bytes[a] == b[i]);
        assert(x.addrs().contains(a));
    }
}

/// Control of `facts_given`: it is false if the first record was submitted completely and each unit
/// that read at the address of a fact's buffer was given other bytes than the fact's.
proof fn lemma_other_bytes_given(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    f: LoadedWeights,
    x: int,
)
    requires
        first_whole(d, r),
        0 <= x < f.facts.len(),
        forall|hn: (DeviceId, int)| #[trigger]
            ran.contains_key(hn) && ran[hn] is Unit && ran[hn]->Unit_src.addr()
                == r.invocations[0].args.base[f.facts[x].0] ==> ran[hn]->Unit_from != f.facts[x].1,
    ensures
        !facts_given(d, r, ran, f),
{
    if facts_given(d, r, ran, f) {
        reveal(facts_given);
        let im = f.facts[x];
        let p = choose|p: InboxPart| #[trigger]
            whole_part(p, im) && block_given(d, r, ran, 0, seq![p], im.1);
        reveal(block_given);
        assert(seq![p][0] == p);
        let g = choose|g: (DeviceId, int, EventRef)| #[trigger]
            part_given(d, r, ran, 0, seq![p][0], im.1, g);
        reveal(part_given);
        assert(ran.contains_key((g.0, g.1)));
        assert(ran[(g.0, g.1)]->Unit_from =~= im.1);
    }
}

// ---------------------------------------------------------------- The run
/// The load plan's fact `x` in a run's first record is about a leaf whose value is the weight, and
/// its place satisfies `weight_there`.
proof fn lemma_first_record_there(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    l: LinksV,
    f: LoadedWeights,
    x: int,
)
    requires
        weights_fixed(cx, d, f),
        links_ok(optimized_graph(d), l),
        run_wf(d, r),
        starts_with(r, l, f),
        facts_there(r, f),
        r.invocations.len() > 0,
        0 <= x < entry_of(d, r, 0).len(),
        is_ingress_assert(d, entry_of(d, r, 0)[x]),
        !input_node(d, assert_node(entry_of(d, r, 0)[x])),
    ensures
        weight_there(
            EntryState {
                m: invocation_entry(r.invocations[0]),
                args: r.invocations[0].args,
                names: r.invocations[0].names,
                env: leaf_env(d, r),
            },
            assert_node(entry_of(d, r, 0)[x]),
            f.weights[assert_node(entry_of(d, r, 0)[x])],
            f.facts[x],
        ),
{
    reveal(weights_fixed);
    reveal(starts_with);
    let n = assert_node(entry_of(d, r, 0)[x]);
    let id = ValueId { step: StepId(0), node: n };
    assert(f.weights.contains_key(n)) by {
        assert(entry_of(d, r, 0)[x] == d.plans[f.plan as int].entry[x]);
    }
    assert(!is_pad(optimized_graph(d), r.step_graph, StepId(0))) by {
        assert(in_invocation(r, 0, StepId(0)));
    }
    assert(instantiated(optimized_graph(d), r.step_graph, id)) by {
        reveal(links_ok);
        reveal(weights_at_load);
        reveal(load_stage_ok);
    }
    assert(leaf_env(d, r).contains_key(id) && leaf_env(d, r)[id] == Outcome::Ok(f.weights[n]));
    let (b, bytes) = f.facts[x];
    assert(r.invocations[0].args.base.contains_key(b) && bytes_at(
        invocation_entry(r.invocations[0]),
        r.invocations[0].args.base[b],
        bytes,
    )) by {
        reveal(facts_there);
        assert(f.facts[x].0 == b);
    }
    reveal(weight_there);
}

/// The pinned half, given that the first record finds the facts' bytes.
proof fn lemma_ingress_there(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    l: LinksV,
    f: LoadedWeights,
    k: nat,
)
    requires
        weights_fixed(cx, d, f),
        links_ok(optimized_graph(d), l),
        run_wf(d, r),
        starts_with(r, l, f),
        r.invocations.len() > 0 ==> facts_there(r, f),
    ensures
        leaf_ingress_ok_through(
            cx,
            d,
            r,
            |n: GraphNodeId| !input_node(d, n),
            |id: ValueId| !input_node(d, id.node),
            k,
        ),
{
    let of = |id: ValueId| !input_node(d, id.node);
    reveal(leaf_ingress_ok_through);
    assert forall|id: ValueId| #[trigger]
        leaf_env(d, r).contains_key(id) && of(id) implies ok_value(leaf_env(d, r)[id]).len() == (
    optimized_graph(d).lens)(id) by {
        reveal(weights_fixed);
        reveal(starts_with);
    }
    assert forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
            && is_ingress_assert(d, #[trigger] entry_of(d, r, k2)[x]) && !input_node(
            d,
            assert_node(entry_of(d, r, k2)[x]),
        ) && arrives(d, r, k2, entry_of(d, r, k2)[x]) implies holds_for(
        cx,
        invocation_entry(#[trigger] r.invocations[k2]),
        r.invocations[k2].args,
        r.invocations[k2].names,
        entry_of(d, r, k2)[x],
        leaf_env(d, r),
        of,
    ) by {
        assert(k2 == 0);
        let at = EntryState {
            m: invocation_entry(r.invocations[0]),
            args: r.invocations[0].args,
            names: r.invocations[0].names,
            env: leaf_env(d, r),
        };
        lemma_first_record_there(cx, d, r, l, f, x);
        assert(holds(cx, at.m, at.args, at.names, entry_of(d, r, 0)[x], at.env)) by {
            reveal(weights_fixed);
            reveal(starts_with);
        }
    }
}

/// **The pinned half of the engine's ingress for records `0..=k`**, of which the first has
/// finished: the weights, and the zeros of padding steps.
pub proof fn lemma_pinned_ingress_through(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    l: LinksV,
    f: LoadedWeights,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
)
    requires
        weights_fixed(cx, d, f),
        links_ok(optimized_graph(d), l),
        run_wf(d, r),
        starts_with(r, l, f),
        facts_given(d, r, ran, f),
        unfinished_physical(d, r, k),
        host_works_did(d, r, ran),
    ensures
        leaf_ingress_ok_through(
            cx,
            d,
            r,
            |n: GraphNodeId| !input_node(d, n),
            |id: ValueId| !input_node(d, id.node),
            k,
        ),
{
    lemma_there_from_sources(d, r, ran, f, k);
    lemma_ingress_there(cx, d, r, l, f, k);
}

// ---------------------------------------------------------------- Another run submitted the same
/// **If the clause about the weights holds of one run of the path, it holds of every run**: the
/// same was submitted in both, and their records have the same shape. Used by `lemma_path_holds`
/// (`path/run_half.rs`).
pub proof fn lemma_same_facts(
    d: Deployment,
    r0: Run,
    r1: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    f: LoadedWeights,
)
    requires
        runs_agree_on_path(r0, r1),
        same_shape(r0, r1),
        facts_given(d, r0, ran, f),
    ensures
        facts_given(d, r1, ran, f),
{
    lemma_same_sent(r0, r1);
    assert(first_kept(r0, r1)) by {
        reveal(first_kept);
    }
    lemma_facts_same(d, (r0, r1), ran, f);
}

} // verus!

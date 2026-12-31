//! **What the session keeps of its startup, without a type of a checkpoint format or codec**
//! (`opened_ok`): the hosts and, for each plan, its entry facts, its host units and the
//! other results of `open_plans`. It is stated over the parts of the verified deployment that
//! `plans_opened` reads (`OpenCtx`). `Running` keeps the `OpenedPlans` unchanged after startup, so
//! this holds at every call.
//!
//! `lemma_opened_ok` gives `opened_ok` from `plans_opened`. Each of the other lemmas gives one part
//! of it, in the form that a later proof reads.
//!
//! The checkpoint half of `plans_opened` (`CheckedLoadPlan::checked`) is not kept here. The
//! session's outermost type, which knows the format of the weight files and the codecs, shows
//! `weights_loaded` (`session/startup_gives.rs`).
#[cfg(verus_keep_ghost)]
use super::opened::{leaves_fit, lemma_rows_fit, rows_fit_leaf};
#[cfg(verus_keep_ghost)]
use super::opened_plans::buffer_part::buffer_parts_opened;
use super::opened::LeafShapes;
#[cfg(verus_keep_ghost)]
use super::names::{
    edges::edges_fit,
    every_plan::plans_serve,
    readers::readers_serve,
    plan_takes::{copies_plan, plan_takes},
    words::names_words,
};
#[cfg(verus_keep_ghost)]
use super::opened_plans::{
    copy_stream_eligible::copy_stream_eligible,
    host_free::host_units_free,
    olds::olds_named,
    outputs::{output_opened, outputs_sized},
    pages::{cells_in_pool, pool_read},
    value_unit::{makes_opened, unit_named, unit_opened},
};
#[cfg(verus_keep_ghost)]
use super::opened_plans::{
    backs_opened, readbacks_match_reads, readbacks_read_or_copied, hosts_idle, says_no_word,
    hosts_are, kinds_opened, params_opened, plain_opened, plan_opened, plans_opened, OpenedPlans,
    PlanOpened,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::by_request;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::places_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{
    host_units_match_policy, host_units_ok, on_host, on_device, HostWork, PlanRead,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_uploads::uploads_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::contract_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::{events_match, one_fill_owner, pairs_ok};
#[cfg(verus_keep_ghost)]
use super::control::record_works::launches_kept;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{
    meet_cases, preds_share,
    readbacks::{readback_count, reads_paired},
    reads::reads_have_own_hosts,
};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::FrameData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::kept_stated;
#[cfg(verus_keep_ghost)]
use super::startup::counts::plans_counted;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::{lemma_proposes_no_value, proposes};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::{output_fact_ok, OutputFact};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::keeps_outputs;
use coral_plan_units::key_plans::KeyForms;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{name_facts, readout_facts, VerifiedDeployment};
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::windows_held;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, optimized_graph, is_host};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// The parts of a verified deployment that the facts of verified startup read.
pub ghost struct OpenCtx {
    /// The deployment (`VerifiedDeployment::d`).
    pub deployment: Deployment,
    /// Its plan data (`VerifiedDeployment::raw`).
    pub raw: DeploymentData,
    /// Its policy environment (`VerifiedDeployment::pe`).
    pub policy_env: SemanticsEnv,
    /// The forms of its plans' keys (`VerifiedDeployment::keys`).
    pub keys: KeyForms,
    /// The index of the plan that loads the weights.
    pub load_plan: int,
    /// The rule's links, and the shape of the values that each client leaf is given, as
    /// `open_plans` checked them.
    pub leaves: (LinksV, LeafShapes),
}

/// Each parameter of a plan with frame `f` at the top of its range, as the load record sets it.
// verus-lint: allow(no-new-open-spec): one field of each parameter
pub open spec fn top_ints_of(f: FrameData) -> Seq<i64> {
    Seq::new(f.params@.len(), |i: int| f.params@[i].1)
}

/// The context of verified deployment `v`, load plan `load` and client leaves `leaves`.
// verus-lint: allow(no-new-open-spec): its fields, read as stated
pub open spec fn ctx_of<'a, L: SessionLibrary>(
    v: VerifiedDeployment<'a, L>,
    load: int,
    leaves: (LinksV, LeafShapes),
) -> OpenCtx {
    OpenCtx {
        deployment: v.d(),
        raw: v.raw(),
        policy_env: v.pe(),
        keys: v.keys(),
        load_plan: load,
        leaves,
    }
}

/// Plan `p` opened to `po` over context `c` and host kernel `k`: `plan_opened`, stated over the
/// deployment's parts, for what the session's proofs read. Its places and parameters are those that
/// verified startup found. Its events are the plan's, with their launches kept. Its names read
/// their words there, unless it copies. Each read of an exit fact is a unit of the host
/// listed for it.
#[verifier::opaque]
pub open spec fn plan_ok<B: Backend, K: HostKernel<B>>(
    po: PlanOpened<K::Unit>,
    c: OpenCtx,
    k: K,
    hosts: Seq<u64>,
    p: int,
) -> bool {
    &&& po.spec_plan_entry_facts().wf()
    &&& po.spec_plan_entry_facts().facts() == c.raw.plans@[p].entry@
    &&& po.spec_plan_entry_facts().graph() == c.raw.reference_graph.den()
    &&& po.spec_plan_entry_facts().cx() == c.policy_env.codecs
    &&& po.spec_host_units().len() == hosts.len()
    &&& forall|i: int|
        #![trigger po.spec_host_units()[i]]
        0 <= i < hosts.len() ==> {
            let hu = po.spec_host_units()[i];
            &&& hu.deployment() == c.deployment
            &&& hu.plan() == p as nat
            &&& hu.host() == DeviceId(hosts[i] as nat)
            &&& host_units_ok::<B, K>(hu, k)
            &&& host_units_match_policy::<B, K>(hu, k, c.policy_env.policy, c.policy_env.codecs)
        }
    &&& events_match(c.raw, p, po.spec_plan_host_reads(), po.spec_events().events@) && pairs_ok(
        po.spec_events().events@,
    ) && one_fill_owner(po.spec_events().events@)
    &&& launches_kept(c.raw, p, po.spec_events().events@, po.spec_launches())
    &&& po.spec_plan_host_reads().len() <= 1
    &&& reads_have_own_hosts(c.raw, p, po.spec_plan_host_reads())
    &&& readbacks_read_or_copied(po)
    &&& reads_paired(c.raw, p, po.spec_plan_host_reads(), po.spec_events())
    &&& meet_cases(c.raw, p, po.spec_plan_host_reads())
    &&& preds_share(c.raw, p)
    &&& po.spec_params() is Some ==> uploads_opened(
        c.raw,
        p,
        po.spec_table_places(),
        po.spec_uploads(),
    )
    &&& po.spec_plan_invocation_kind() is Proposes ==> plain_opened(c.raw, po, p)
    &&& po.spec_plan_invocation_kind() is Copies ==> says_no_word(c.raw, p) && olds_named(c.raw, p)
    &&& host_units_free(c.raw, p) && cells_in_pool(c.raw, po.spec_table_places())
    &&& po.spec_one_request() == by_request(c.raw.plans@[p])
    &&& po.spec_table_places().gives == !(po.spec_plan_invocation_kind() is TakesValue) && (
    po.spec_plan_invocation_kind() is TakesValue ==> !po.spec_writes_kept_outputs())
    &&& places_opened(c.raw, p, po.spec_table_places()) && (po.spec_plan_invocation_kind() is Copies
        || names_words(c.raw, p, po.spec_table_places()))
    &&& params_opened(
        c.raw.plans@[p],
        c.keys.parts,
        po.spec_table_places(),
        po.spec_plan_invocation_kind(),
        po.spec_params(),
    ) && unit_opened(c.raw, p, po.spec_plan_invocation_kind(), po.spec_params())
    &&& makes_opened(c.raw, p, po.spec_plan_invocation_kind(), po.spec_computed_value_kind())
    &&& po.spec_read_hosts().len() == po.spec_plan_host_reads().len() && forall|x: int|
        #![trigger po.spec_plan_host_reads()[x]]
        0 <= x < po.spec_plan_host_reads().len() ==> po.spec_read_hosts()[x] < hosts.len()
            && po.spec_host_units()[po.spec_read_hosts()[x] as int].has(
            po.spec_plan_host_reads()[x].0 as int,
            HostWork::Read(po.spec_plan_host_reads()[x].1),
        ) && (po.spec_plan_host_reads()[x].1 is Bytes ==> proposes(c.raw, p))
    &&& output_opened(c.deployment, c.leaves.0, p as nat, po.spec_output())
        && po.spec_writes_kept_outputs() == keeps_outputs(c.raw, p)
    &&& outputs_sized(
        c.deployment,
        c.leaves.0,
        p as nat,
        po.spec_plan_invocation_kind(),
        po.spec_table_places().picks,
        c.keys.parts.token_count_param,
    )
    &&& backs_opened(c.raw, c.leaves.0, po, p)
}

/// **What verified startup checked of the plans' keys**, over the opened plans `ps`. The keys have
/// known forms and each unit fits the graph (`name_facts`). What a window reads at an earlier step,
/// that step has. The keys stand for the rule's edges. Each plan fits the kind that it was opened
/// with, which is the load kind exactly for the load plan, and its stages serve what its records
/// name.
#[verifier::opaque]
pub open spec fn keys_opened<U>(ps: Seq<PlanOpened<U>>, c: OpenCtx) -> bool {
    &&& name_facts(c.raw, c.keys)
    &&& windows_held(optimized_graph(c.deployment), c.leaves.0)
    &&& edges_fit(c.deployment, c.keys.parts, c.leaves.0, c.load_plan)
    &&& plans_serve(ps, c.keys, c.leaves.0) && readers_serve(c.raw, ps, c.keys, c.leaves.0)
    &&& kinds_opened(ps, c.raw, c.load_plan)
    &&& forall|p: int|
        0 <= p < ps.len() ==> plan_takes(
            c.deployment,
            c.keys.parts,
            p as nat,
            (#[trigger] ps[p]).spec_plan_invocation_kind(),
        )
}

/// **What the session keeps of its startup.** The plan data denotes the deployment, and the plan
/// checks hold (`readout_facts`: each plan and contract runs something, and every write is inside
/// its buffer; `copies_ok`: a copy has the one form that a record gives it). Every plan has the
/// same kept buffers (`kept_stated`), each client leaf fits what it is given, the hosts are
/// listed, each plan was opened (`plan_ok`), and its keys were checked (`keys_opened`). A `usize`
/// holds every `u64`, what a plan keeps in a request's buffer part is on devices, and the load plan
/// uses no buffer part (`buffer_parts_opened`). If copies use the copy stream, the deployment
/// allows it (`copy_stream_eligible`).
#[verifier::opaque]
pub open spec fn opened_ok<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
) -> bool {
    &&& c.raw.den() == c.deployment && readout_facts(c.raw) && copies_ok(c.raw) && kept_stated(
        c.raw,
    )
    &&& leaves_fit(c.deployment, c.leaves.0, c.leaves.1)
    &&& hosts_are(c.raw, o.spec_hosts())
    &&& o.spec_plans().len() == c.raw.plans@.len()
    &&& forall|p: int|
        0 <= p < o.spec_plans().len() ==> #[trigger] plan_ok::<B, K>(
            o.spec_plans()[p],
            c,
            k,
            o.spec_hosts(),
            p,
        )
    &&& keys_opened(o.spec_plans(), c)
    &&& buffer_parts_opened(c.raw, c.load_plan)
    &&& plans_counted(c.raw, c.policy_env, o.spec_plans())
    &&& o.spec_uses_copy_stream() ==> copy_stream_eligible(c.raw, o.spec_plans())
}

/// **Verified startup's facts, kept**: `plans_opened` gives `opened_ok` at the context of its
/// verified deployment. The other premises come from the verified deployment itself or from checks
/// of `VerifiedStartup::open`.
pub proof fn lemma_opened_ok<
    'a,
    F: CheckpointFormat,
    L: SessionLibrary,
    B: Backend,
    K: HostKernel<B>,
>(
    o: OpenedPlans<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    load: int,
    ck: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    leaves: (LinksV, LeafShapes),
)
    requires
        plans_opened::<F, L, B, K>(o, v, k, load, ck, leaves),
        v.raw().den() == v.d() && readout_facts(v.raw()) && copies_ok(v.raw()) && kept_stated(
            v.raw(),
        ),
        name_facts(v.raw(), v.keys()),
        windows_held(optimized_graph(v.d()), leaves.0),
        edges_fit(v.d(), v.keys().parts, leaves.0, load),
        plans_serve(o.spec_plans(), v.keys(), leaves.0),
        readers_serve(v.raw(), o.spec_plans(), v.keys(), leaves.0),
        plans_counted(v.raw(), v.pe(), o.spec_plans()),
    ensures
        opened_ok::<B, K>(o, ctx_of(v, load, leaves), k),
{
    reveal(plans_opened);
    reveal(opened_ok);
    let c = ctx_of(v, load, leaves);
    assert(keys_opened(o.spec_plans(), c)) by {
        reveal(keys_opened);
        assert forall|p: int| 0 <= p < o.spec_plans().len() implies plan_takes(
            c.deployment,
            c.keys.parts,
            p as nat,
            (#[trigger] o.spec_plans()[p]).spec_plan_invocation_kind(),
        ) by {
            assert(plan_opened::<L, B, K>(o.spec_plans()[p], v, k, leaves.0, o.spec_hosts(), p));
            reveal(plan_opened);
        }
    }
    assert forall|p: int| 0 <= p < o.spec_plans().len() implies #[trigger] plan_ok::<B, K>(
        o.spec_plans()[p],
        c,
        k,
        o.spec_hosts(),
        p,
    ) by {
        assert(plan_opened::<L, B, K>(o.spec_plans()[p], v, k, leaves.0, o.spec_hosts(), p));
        reveal(plan_opened);
        reveal(plan_ok);
    }
}

/// **What a record of plan `p` is built from**: the checks of the plan data that the builder's
/// proof reads, and plan `p` as it was opened.
pub proof fn lemma_opened_plan<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < c.raw.plans@.len(),
    ensures
        c.raw.den() == c.deployment && readout_facts(c.raw) && copies_ok(c.raw),
        o.spec_plans().len() == c.raw.plans@.len() && plan_ok::<B, K>(
            o.spec_plans()[p],
            c,
            k,
            o.spec_hosts(),
            p,
        ),
{
    reveal(opened_ok);
}

/// **What the session keeps of the plans' keys** (`keys_opened`), clause by clause.
pub proof fn lemma_opened_keys<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        name_facts(c.raw, c.keys),
        windows_held(optimized_graph(c.deployment), c.leaves.0),
        edges_fit(c.deployment, c.keys.parts, c.leaves.0, c.load_plan),
        plans_serve(o.spec_plans(), c.keys, c.leaves.0),
        readers_serve(c.raw, o.spec_plans(), c.keys, c.leaves.0),
        kinds_opened(o.spec_plans(), c.raw, c.load_plan),
        o.spec_plans().len() == c.deployment.plans.len(),
        forall|p: int|
            0 <= p < o.spec_plans().len() ==> plan_takes(
                c.deployment,
                c.keys.parts,
                p as nat,
                (#[trigger] o.spec_plans()[p]).spec_plan_invocation_kind(),
            ),
{
    reveal(opened_ok);
    reveal(keys_opened);
    reveal(DeploymentData::den);
}

/// **A `usize` holds every `u64`, what a plan keeps in a request's buffer part is on devices, and
/// the load plan uses no buffer part.**
pub proof fn lemma_opened_buffer_parts<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        buffer_parts_opened(c.raw, c.load_plan),
{
    reveal(opened_ok);
}

/// **If copies use the copy stream, the deployment has one GPU, each event of every plan is one
/// launch, and every plan uses only its own pages** (`copy_stream_eligible`).
pub proof fn lemma_opened_copies<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k) && o.spec_uses_copy_stream(),
    ensures
        c.raw.den() == c.deployment && copy_stream_eligible(c.raw, o.spec_plans()),
{
    reveal(opened_ok);
}

/// **Each client leaf fits what it is given**, for the links and the shapes that `open_plans`
/// checked.
pub proof fn lemma_opened_leaves_fit<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        leaves_fit(c.deployment, c.leaves.0, c.leaves.1),
{
    reveal(opened_ok);
}

/// **The request's row fits the input leaf**: `lemma_opened_leaves_fit` at that leaf.
pub proof fn lemma_opened_row_fits<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        rows_fit_leaf(c.deployment, c.leaves.0, (c.leaves.1)(c.leaves.0.input_node)),
{
    lemma_opened_leaves_fit::<B, K>(o, c, k);
    lemma_rows_fit(c.deployment, c.leaves.0, c.leaves.1);
}

/// **What `host_units_unmixed` reads, from what the session keeps**: there is one list of host
/// units for each plan, every host of the deployment is listed, and the units of a plan on a host
/// are that plan's, on that host, and satisfy `host_units_ok`.
pub proof fn lemma_opened_hosts<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        o.spec_plans().len() == c.deployment.plans.len(),
        forall|h: DeviceId| #[trigger]
            is_host(c.deployment.devices, h) ==> exists|i: int|
                0 <= i < o.spec_hosts().len() && o.spec_hosts()[i] as nat == h.0,
        forall|p: int, i: int|
            #![trigger o.spec_plans()[p].spec_host_units()[i]]
            0 <= p < o.spec_plans().len() && 0 <= i < o.spec_hosts().len() ==> {
                &&& o.spec_plans()[p].spec_host_units().len() == o.spec_hosts().len()
                &&& o.spec_plans()[p].spec_host_units()[i].deployment() == c.deployment
                &&& o.spec_plans()[p].spec_host_units()[i].plan() == p as nat
                &&& o.spec_plans()[p].spec_host_units()[i].host() == DeviceId(
                    o.spec_hosts()[i] as nat,
                )
                &&& host_units_ok::<B, K>(o.spec_plans()[p].spec_host_units()[i], k)
            },
{
    reveal(opened_ok);
    reveal(hosts_are);
    reveal(DeploymentData::den);
    assert(c.deployment.plans.len() == c.raw.plans@.len());
    assert forall|h: DeviceId| #[trigger] is_host(c.deployment.devices, h) implies exists|i: int|
        0 <= i < o.spec_hosts().len() && o.spec_hosts()[i] as nat == h.0 by {
        assert(c.deployment.devices[h.0 as int] == c.raw.devices@[h.0 as int].den());
        assert(c.raw.devices@[h.0 as int].kind is Host);
    }
    assert forall|p: int, i: int|
        0 <= p < o.spec_plans().len() && 0 <= i < o.spec_hosts().len() implies {
        &&& o.spec_plans()[p].spec_host_units().len() == o.spec_hosts().len()
        &&& (#[trigger] o.spec_plans()[p].spec_host_units()[i]).deployment() == c.deployment
        &&& o.spec_plans()[p].spec_host_units()[i].plan() == p as nat
        &&& o.spec_plans()[p].spec_host_units()[i].host() == DeviceId(o.spec_hosts()[i] as nat)
        &&& host_units_ok::<B, K>(o.spec_plans()[p].spec_host_units()[i], k)
    } by {
        assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
        reveal(plan_ok);
    }
}

/// **The runner orders every plan that the session opened.** `xs` gives the reads of exit facts
/// with which each plan's events were listed. Every two ordered events of a plan that share a
/// device are one of the runner's three cases, and a declared predecessor that shares a device with
/// its event runs on a device that the event runs on. Each plan has at most one such read, alone on
/// its host.
pub proof fn lemma_opened_orders<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    xs: spec_fn(int) -> Seq<PlanRead>,
)
    requires
        opened_ok::<B, K>(o, c, k),
        forall|q: int|
            0 <= q < o.spec_plans().len() ==> #[trigger] xs(q)
                == o.spec_plans()[q].spec_plan_host_reads(),
    ensures
        forall|q: int| 0 <= q < c.raw.plans@.len() ==> #[trigger] meet_cases(c.raw, q, xs(q)),
        forall|q: int| 0 <= q < c.raw.plans@.len() ==> #[trigger] preds_share(c.raw, q),
        forall|q: int| 0 <= q < c.raw.plans@.len() ==> (#[trigger] xs(q)).len() <= 1,
        forall|q: int|
            0 <= q < c.raw.plans@.len() ==> #[trigger] reads_have_own_hosts(c.raw, q, xs(q)),
{
    reveal(opened_ok);
    assert forall|q: int| 0 <= q < c.raw.plans@.len() implies #[trigger] meet_cases(
        c.raw,
        q,
        xs(q),
    ) by {
        assert(plan_ok::<B, K>(o.spec_plans()[q], c, k, o.spec_hosts(), q));
        reveal(plan_ok);
        assert(xs(q) == o.spec_plans()[q].spec_plan_host_reads());
    }
    assert forall|q: int| 0 <= q < c.raw.plans@.len() implies #[trigger] preds_share(c.raw, q) by {
        assert(plan_ok::<B, K>(o.spec_plans()[q], c, k, o.spec_hosts(), q));
        reveal(plan_ok);
    }
    assert forall|q: int| 0 <= q < c.raw.plans@.len() implies #[trigger] reads_have_own_hosts(
        c.raw,
        q,
        xs(q),
    ) by {
        assert(plan_ok::<B, K>(o.spec_plans()[q], c, k, o.spec_hosts(), q));
        reveal(plan_ok);
        assert(xs(q) == o.spec_plans()[q].spec_plan_host_reads());
    }
    assert forall|q: int| 0 <= q < c.raw.plans@.len() implies (#[trigger] xs(q)).len() <= 1 by {
        assert(plan_ok::<B, K>(o.spec_plans()[q], c, k, o.spec_hosts(), q));
        reveal(plan_ok);
        assert(xs(q) == o.spec_plans()[q].spec_plan_host_reads());
    }
}

/// **What an opened plan hands to the host, it hands over whole**: at the kept place, if it has one
/// (`output_opened`), and by exit facts that state every output and every element of it
/// (`outputs_sized`).
pub proof fn lemma_opened_outputs<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        o.spec_plans().len() == c.deployment.plans.len(),
        forall|p: int|
            0 <= p < o.spec_plans().len() ==> output_opened(
                c.deployment,
                c.leaves.0,
                p as nat,
                (#[trigger] o.spec_plans()[p]).spec_output(),
            ),
        forall|p: int|
            0 <= p < o.spec_plans().len() ==> outputs_sized(
                c.deployment,
                c.leaves.0,
                p as nat,
                (#[trigger] o.spec_plans()[p]).spec_plan_invocation_kind(),
                o.spec_plans()[p].spec_table_places().picks,
                c.keys.parts.token_count_param,
            ),
{
    reveal(opened_ok);
    reveal(DeploymentData::den);
    assert forall|p: int| 0 <= p < o.spec_plans().len() implies output_opened(
        c.deployment,
        c.leaves.0,
        p as nat,
        (#[trigger] o.spec_plans()[p]).spec_output(),
    ) && outputs_sized(
        c.deployment,
        c.leaves.0,
        p as nat,
        o.spec_plans()[p].spec_plan_invocation_kind(),
        o.spec_plans()[p].spec_table_places().picks,
        c.keys.parts.token_count_param,
    ) by {
        assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
        reveal(plan_ok);
    }
}

/// **Words that no fact names are no output.** A plan whose host read takes only the bytes of a
/// block hands no output of the rule to the host. The place of an output (`OutputFact`,
/// `output_fact_ok`) is an exit fact that states a value, and such a plan has none. Code that takes
/// the bytes of a read as a request's token asks for that place first, so it gets none for these
/// bytes.
pub proof fn lemma_bytes_no_output<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
    x: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len() && 0 <= x < o.spec_plans()[p].spec_plan_host_reads().len(),
        o.spec_plans()[p].spec_plan_host_reads()[x].1 is Bytes,
    ensures
        proposes(c.raw, p),
        o.spec_plans()[p].spec_output() is None,
        forall|n: GraphNodeId, f: OutputFact|
            !#[trigger] output_fact_ok(c.deployment, p as nat, n, f),
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
    assert(o.spec_plans()[p].spec_plan_host_reads()[x]
        == o.spec_plans()[p].spec_plan_host_reads()[x]);
    lemma_proposes_no_value(c.raw, p);
    assert forall|n: GraphNodeId, f: OutputFact|
        !#[trigger] output_fact_ok(c.deployment, p as nat, n, f) by {
        reveal(output_fact_ok);
        if output_fact_ok(c.deployment, p as nat, n, f) {
            assert(c.raw.den().plans[p].exit[f.exit as int] is Stores);
        }
    }
}

/// **No host unit has an integer precondition**, in any plan that the session opened.
pub proof fn lemma_opened_host_free<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        forall|p: int| 0 <= p < c.raw.plans@.len() ==> #[trigger] host_units_free(c.raw, p),
{
    reveal(opened_ok);
    assert forall|p: int| 0 <= p < c.raw.plans@.len() implies #[trigger] host_units_free(
        c.raw,
        p,
    ) by {
        assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
        reveal(plan_ok);
    }
}

/// **A plan's readbacks, from what the session keeps.** The host reads at most once, and a copy's
/// record has no read. Any other plan has as many readbacks as reads, and each read waits on
/// exactly the readback that it is paired with (`reads_paired`, which `lemma_read_paired` opens for
/// one read).
pub proof fn lemma_kept_readbacks<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len(),
    ensures
        ({
            let po = o.spec_plans()[p];
            &&& po.spec_plan_host_reads().len() <= 1 && (po.spec_plan_invocation_kind() is Copies
                ==> po.spec_plan_host_reads().len() == 0)
            &&& !(po.spec_plan_invocation_kind() is Copies) ==> readback_count(
                po.spec_events().events@,
                po.spec_events().events@.len() as int,
            ) == po.spec_plan_host_reads().len()
            &&& reads_paired(c.raw, p, po.spec_plan_host_reads(), po.spec_events())
        }),
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
    reveal(readbacks_read_or_copied);
    reveal(readbacks_match_reads);
}

/// **The opened plans that copy are those that copy by the plan data alone** (`copies_plan`),
/// without the load plan.
pub proof fn lemma_copies_plan<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < c.raw.plans@.len(),
    ensures
        o.spec_plans()[p].spec_plan_invocation_kind() is Copies == (p != c.load_plan && copies_plan(
            c.raw,
            p,
        )),
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
    reveal(keys_opened);
    reveal(kinds_opened);
}

/// **The load plan does not offload or restore a page.**
pub proof fn lemma_load_copies_none<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        !copies_plan(c.raw, c.load_plan),
{
    reveal(opened_ok);
    reveal(keys_opened);
    reveal(kinds_opened);
}

/// **A plan that copies states no fact about a word and requires none**, so an upload of its record
/// has none to check.
pub proof fn lemma_copy_says_none<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
    at: (int, int),
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len() && o.spec_plans()[p].spec_plan_invocation_kind() is Copies,
        0 <= at.0 < c.raw.plans@[p].units@.len() && 0 <= at.1 < contract_at(
            c.raw,
            p,
            at.0,
        ).events@.len(),
    ensures
        contract_at(c.raw, p, at.0).events@[at.1].int_post@.len() == 0,
        contract_at(c.raw, p, at.0).events@[at.1].int_pre@.len() == 0,
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
    reveal(says_no_word);
}

/// **A record that computes a value leaves it in the unit that its buffer part parameter names**
/// (`unit_named`).
pub proof fn lemma_value_unit<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len()
            && o.spec_plans()[p].spec_plan_invocation_kind() is TakesValue,
    ensures
        o.spec_plans()[p].spec_params() matches Some(x) && unit_named(
            c.raw,
            p,
            x.names.buffer_part,
        ),
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
}

/// **What plan `p` makes**: values of the one kind that it was opened with if it is for values, and
/// otherwise none (`makes_alone`).
pub proof fn lemma_value_made<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len(),
    ensures
        makes_opened(
            c.raw,
            p,
            o.spec_plans()[p].spec_plan_invocation_kind(),
            o.spec_plans()[p].spec_computed_value_kind(),
        ),
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
}

/// **The old positions that a copy's plan names are those of an entry fact of the plan**
/// (`olds_named`).
pub proof fn lemma_copy_olds<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len() && o.spec_plans()[p].spec_plan_invocation_kind() is Copies,
    ensures
        olds_named(c.raw, p),
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
}

/// **A plan that copies has no host code**: none of its units has a launch on a host.
pub proof fn lemma_copy_off_hosts<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
    at: (int, int, int),
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len() && o.spec_plans()[p].spec_plan_invocation_kind() is Copies,
        0 <= at.0 < c.deployment.plans[p].units.len() && 0 <= at.1 < contract_of(
            c.deployment,
            p as nat,
            at.0,
        ).events.len(),
        0 <= at.2 < contract_of(c.deployment, p as nat, at.0).events[at.1].launches.len(),
    ensures
        !is_host(
            c.deployment.devices,
            contract_of(c.deployment, p as nat, at.0).events[at.1].launches[at.2].device,
        ),
{
    let x = contract_of(c.deployment, p as nat, at.0).events[at.1].launches[at.2].device;
    let (po, hosts) = (o.spec_plans()[p], o.spec_hosts());
    reveal(opened_ok);
    assert(plan_ok::<B, K>(po, c, k, hosts, p));
    if is_host(c.deployment.devices, x) {
        assert(c.deployment.devices[x.0 as int] == c.raw.devices@[x.0 as int].den() && x.0
            < c.raw.devices@.len()) by {
            reveal(DeploymentData::den);
        }
        assert(c.raw.devices@[x.0 as int].kind is Host);
        reveal(hosts_are);
        let i = choose|i: int| 0 <= i < hosts.len() && hosts[i] == x.0;
        reveal(plan_ok);
        let hu = po.spec_host_units()[i];
        assert(hu.host() == x && host_units_ok::<B, K>(hu, k));
        reveal(host_units_ok);
        let (d0, p0, h0) = (hu.deployment(), hu.plan(), hu.host());
        assert(d0 == c.deployment && p0 == p as nat && h0 == x);
        assert(on_device(d0, p0, at.0, h0)) by {
            reveal(on_device);
            assert(contract_of(d0, p0, at.0).events[at.1].launches[at.2].device == h0);
        }
        assert(on_host(d0, p0, at.0, h0));
        let w = choose|w: HostWork<K::Unit>| #[trigger] hu.has(at.0, w);
        reveal(readbacks_read_or_copied);
        reveal(readbacks_match_reads);
        reveal(hosts_idle);
        assert(!po.spec_host_units()[i].has(at.0, w));
    }
}

/// **If a plan has cells, some plan of the deployment reads pages.**
pub proof fn lemma_opened_cells<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len(),
        o.spec_plans()[p].spec_table_places().cells@.len() > 0,
    ensures
        pool_read(c.raw),
{
    reveal(opened_ok);
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, o.spec_hosts(), p));
    reveal(plan_ok);
}

/// **Every plan has the same kept buffers**: those of a kept value, and those that an integer entry
/// fact reads, such as a page table.
pub proof fn lemma_opened_kept<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        kept_stated(c.raw),
{
    reveal(opened_ok);
}

} // verus!

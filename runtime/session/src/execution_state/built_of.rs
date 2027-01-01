//! **What the clauses of a running session read of it, for a proof in another crate**
//! ([`ExecutionParts`]). `ExecutionState` has values only inside this crate, so an example of a
//! session names its parts here. No session's proof uses them, and no code can run with them.
//!
//! `ExecutionParts` has what `state_holds`, `run_holds` and `is_run` read of a session. Each clause
//! of `clauses.rs` has a closed name here, which is that clause at these parts. `lemma_parts_of`
//! says that the parts of a session hold exactly if the session does. It fails if a clause is added
//! there and not here, or reads another part. A lemma that gives a clause from its lines is here
//! only if an example calls it: that a value is a run (`lemma_is_run`), and how its records are
//! named (`records`).
//!
//! **What stays a parameter**: [`GhostPrivateState`], the readouts and the buffer parts, and what
//! startup worked out of every plan (`takes`). They are made of lists and maps of running code, and
//! no proof can build one from a sequence. So a proof takes one and states what it reads of it
//! (`GhostPrivateState::ghost_readouts`). That such a value exists is not shown.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "specifications and proofs: plain cargo strips them"
    )
)]
use super::*;
use super::clauses::*;
use super::passes::PassLeft;
use coral_runtime_table_checks::batch::Batch;
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::record_states::SpecUnitWords;
use coral_runtime_runner::runner::order::buffers::{Touches, SlotUses};
use coral_plan_ir::data::DeploymentData;
use coral_spec::model::value::RuleIx;
use coral_plan_verifier::verify::VerifiedDeployment;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::declared_of;
use coral_runtime_plugin::plugin::serving::seal::DeclaredContracts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::stages_apart;
use coral_spec::serving::request::ReqId;
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::{GraphNodeId, StepId};
use coral_spec::execution::run::Run;
use coral_spec::execution::run::written::SubmittedInvocation;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use coral_runtime_execution::session::control::OpList;
use coral_runtime_execution::session::opened::CheckedLoadPlan;
use coral_runtime_execution::session::startup::GhostStartupInputs;
use coral_runtime_execution::session::startup_kept::FixedAtStartup;
use coral_runtime_execution::session::path::take::PlanTakes;
use coral_runtime_execution::session::path::view::{PathTables, PathView};
#[cfg(verus_keep_ghost)]
use {
    coral_plan_dataflow::entry_kinds::entry_kinds_known,
    coral_plan_dataflow::{states_by_rows::states_named_by_rows, stores::StoreList},
    coral_plan_dataflow::kept_buffer_parts::buffer_parts_followed,
    coral_plan_dataflow::kept_whole::{lasting_fits, lasting_stated},
    coral_plan_ir::model::model_matches,
    coral_plan_ir::served_rewrite::operators_linked,
    coral_plan_dataflow::param_parts::parts_kept,
    coral_plan_dataflow::kept_cells_kind::kept_cells,
    coral_plan_dataflow::kept_cache_writes::cache_writes_at_slots,
    coral_plan_verifier::verify::name_facts,
    coral_runtime_plugin::plugin::step_rule::rule_checked,
    coral_runtime_execution::session::names::{
        counted,
        in_session::{kept_for, named_run},
        named_as, batched_requests_in_step_graph,
        step_across::kind_backs_named,
    },
    coral_runtime_execution::session::opened::{leaf_shapes, leaves_fit},
    coral_runtime_execution::session::opened_rule::no_last_picks,
    coral_plan_dataflow::kept_picks::picks_followed,
    coral_runtime_execution::session::startup_kept::devices_of,
    coral_runtime_execution::session::path::groups::table_kept,
    coral_runtime_execution::session::path::prepare::ready_for,
    coral_runtime_execution::session::producer::plans_accepted,
    coral_runtime_execution::session::serves::accepted,
};

pub mod blocks;
pub mod duties;
pub mod lines;
pub mod startup;
pub mod output_step;
pub mod reads;
pub mod records;
pub mod run;
pub mod kinds;
pub mod state_seen;
pub mod units_seen;
pub mod traced;
pub mod reads_back;
pub mod shown;
pub mod outbox_seen;
pub mod written;

pub use reads::GhostReadouts;

#[cfg(verus_keep_ghost)]
use super::preempt::{may_resume, runs_right, delivered_matches_outputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    preemption::kept_noted, later_right, stitched,
};

verus! {

/// What the clauses read of verified startup.
pub ghost struct StartupParts<R> {
    /// The accepted deployment.
    pub d: Deployment,
    /// Its plans, as they were read.
    pub raw: DeploymentData,
    /// Its policy and number formats.
    pub pe: SemanticsEnv,
    /// The load plan.
    pub plan: nat,
    /// The weights that verified startup read.
    pub weights: IMap<GraphNodeId, Tensor>,
    /// The step rule.
    pub rule: R,
    /// The shape of one input row.
    pub row_shape: Seq<nat>,
    /// The rule's row of the decode table.
    pub rule_index: RuleIx,
    /// Which contracts are declared, and the ports by which each places other rows. Both come from
    /// the library's own declarations of its kernels.
    pub declared: DeclaredContracts,
}

/// The parts whose types other crates cannot name: the readouts and the buffer parts.
pub ghost struct GhostPrivateState {
    /// Which output belongs to which record.
    pub(crate) reads: Readouts,
    /// Which buffer part each request has.
    pub(crate) request_buffers: RequestBuffers,
    /// Whose output each entry of the kept outputs holds.
    pub(crate) last_picks: LastPicks,
}

/// **What the clauses of a running session read of it.**
#[verifier::reject_recursive_types(W)]
pub ghost struct ExecutionParts<
    O: OpList,
    R: StepRule<O>,
    P: PageReusePolicy,
    B: Backend,
    K: HostKernel<B>,
    W,
> {
    /// The number that the session's names carry.
    pub session_num: u64,
    /// The path to the GPUs.
    pub path: PathView<B, K>,
    /// The path's block table as it was submitted, which the view leaves out. `None` once a call
    /// failed.
    pub table_state: PathTables,
    /// What startup worked out of every plan for its records. It holds lists of running code, so a
    /// proof takes one and states what it reads of it.
    pub takes: Seq<PlanTakes>,
    /// Whether the path writes each plan's blocks by what belongs to that plan.
    pub block_writers_match: bool,
    /// What verified startup fixed.
    pub startup: StartupParts<R>,
    /// The readouts and the buffer parts.
    pub own: GhostPrivateState,
    /// The engine.
    pub handle: EngineHandle<O, R>,
    /// The policy.
    pub policy: super::decides::Decides<P>,
    /// The clients' streams.
    pub delivery: Delivery<R::ReqState, W>,
    /// The session's end of the clients' queue.
    pub intake: SubmissionReceiver<W>,
    /// For each request, the outputs of its last delivery that it may go on from: the number of
    /// each, and its step.
    pub gave: Map<u64, Vec<(u64, usize)>>,
    /// Whether the session stopped.
    pub stopped: bool,
    /// For each request that is over and still waits for an output: how it ended.
    pub ends: Seq<(u64, End)>,
    /// What each submitted record is.
    pub kinds: Seq<SubmittedAs>,
    /// For each request that is served, the step that gives its first output, once a submitted
    /// record runs it.
    pub begun: Map<u64, usize>,
    /// The requests whose first output step ran.
    pub table: RequestMap,
    /// What the steps that ran took in.
    pub took: TookIn,
    /// The later runs of the requests that were preempted.
    pub later: coral_runtime_plugin::plugin::request_map::resumption::ResumedRuns,
    /// `preempt::runs_right`, `preempt::delivered_matches_outputs` and `kept_noted`.
    pub resumed_runs_right: bool,
    /// Whether these are the words that the stores of the library's own kinds gave for this record.
    pub own_gave: spec_fn(int, Seq<SpecUnitWords>) -> bool,
    /// Whether those stores have every record as it was noted (`clauses::own_right`,
    /// `clauses::own_stores_match_records`, `clauses::own_opened`). The stores are of the library's
    /// types, which cannot be named here.
    pub own_stores: bool,
    /// Whether the clauses about copies hold (`clauses`, number 13): each copying record is right,
    /// what was read of the copying plans matches these plans, and each place in the host's memory
    /// was filled as recorded. These too are of the session's own types.
    pub copies_right: bool,
    /// What the passes left for the host.
    pub passes: Seq<PassLeft>,
}

/// `clauses::records_right`.
pub closed spec fn records_held(w: Served) -> bool {
    records_right(w)
}

/// The steps whose outputs the GPU holds when record `q` starts (`names::in_session::kept_for`).
pub closed spec fn kept_of<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    q: int,
) -> Seq<StepId> {
    kept_for(h, q)
}

/// Record `q` is named as its batched requests are, these are chains of the run's step graph, and
/// its arguments count them, and it names the step before each of its batch tokens by that graph:
/// the four lines that `names_recorded` has of it.
pub closed spec fn record_right<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
) -> bool {
    &&& named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)) && batched_requests_in_step_graph(
        r.step_graph,
        h.steps.schema(),
        h.kinds[q],
    )
    &&& counted((named_run(h).param_names)(h.lists.2[q].plan), h.lists.2[q].args.ints, h.kinds[q])
    &&& kind_backs_named(h.kinds[q], h.lists.2[q], r.step_graph, h.steps.schema())
}

/// `startup_facts` of a startup that accepted `v`, has the rule `rule`, opened the weights to `o.0`
/// and the plans to `o.2`, and read `from`. `o.1` says whether it puts the copies on the copy
/// stream.
#[verifier::opaque]
pub closed spec fn startup_right<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    U,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    o: (CheckedLoadPlan, bool, Seq<coral_runtime_execution::session::opened_plans::PlanOpened<U>>),
    from: GhostStartupInputs<F>,
    ck: Checkpoint<F>,
) -> bool {
    &&& accepted::<L, R>(v, rule) && rule_checked::<L::Ops, R>(v.d(), v.pe(), rule)
    &&& verified(v.d(), v.pe()) && readout_facts(v.raw()) && name_facts(v.raw(), v.keys())
        && plans_accepted(v.raw(), v.pe())
    &&& parts_kept(v.raw()) && buffer_parts_followed(v.raw(), v.keys().parts)
        && cache_writes_at_slots(v.raw()) && kept_cells(v.raw()) && entry_kinds_known::<L::Stores>(
        v.raw(),
    ) && <L::Stores as StoreList>::all_kept(v.raw(), v.keys().parts)
    &&& R::links(rule.words()).feed is None ==> no_last_picks(v.raw())
    &&& coral_runtime_execution::session::startup::fed_token::fed_token_ok(
        v.pe().codecs,
        v.d(),
        R::links(rule.words()),
    )
    &&& R::links(rule.words()).across != R::links(rule.words()).input_edge
        ==> states_named_by_rows::<L::Kinds>(v.raw())
    &&& picks_followed(v.raw(), v.keys().parts)
    &&& lasting_stated(v.raw()) && lasting_fits(v.raw()) && model_matches(v.model(), v.raw())
    &&& operators_linked::<L::Ops>(v.raw(), v.pe().policy)
    &&& 1 <= rule.width() && (rule.width() > 1 ==> R::links(rule.words()).fed)
    &&& stages_apart(R::links(rule.words()))
    &&& ck.model == v.model() && ck.files == from.files && ck.pins == from.pins
    &&& o.0.checked::<F, L::Codecs>(v.model(), v.raw(), from.load_plan, ck.files, ck.pins)
    &&& leaves_fit(v.d(), R::links(rule.words()), leaf_shapes::<L::Ops, R>(rule, from.row_shape))
    &&& o.1 ==> coral_runtime_execution::session::opened_plans::kept_apart::one_place_each::<
        L::Kinds,
    >(v.raw())
        && coral_runtime_execution::session::opened_plans::states_named_by_record::states_named_by_record::<
        L::Kinds,
        U,
    >(v.raw(), o.2)
}

/// How many steps the records of `l` run.
pub closed spec fn steps_count(l: Seq<SubmittedInvocation>) -> nat {
    steps_ran(l)
}

/// The value of `steps_count`, one record at a time.
pub proof fn lemma_steps_count(l: Seq<SubmittedInvocation>)
    ensures
        l.len() == 0 ==> steps_count(l) == 0,
        l.len() > 0 ==> steps_count(l) == steps_count(l.drop_last()) + l.last().steps.len(),
{
}

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// The step rule's links.
    pub closed spec fn links(self) -> LinksV {
        R::links(self.startup.rule.words())
    }

    /// How many steps the submitted records run.
    pub closed spec fn ran(self) -> nat {
        steps_ran(self.path.lists.2)
    }

    // ------------------------------------------------------------ The clauses
    /// `clauses::engine_right`.
    pub closed spec fn engine_right(self) -> bool {
        engine_right(
            self.handle,
            self.policy,
            self.startup.rule,
            self.startup.row_shape,
            self.ran(),
        )
    }

    /// `clauses::watermark_right`.
    pub closed spec fn watermark_right(self) -> bool {
        watermark_right(self.handle, self.own.reads.collected(), self.stopped)
    }

    /// `clauses::caught_up`.
    pub closed spec fn caught_up(self) -> bool {
        caught_up(self.handle, self.ran(), self.path.next)
    }

    /// `clauses::stores_right`.
    pub closed spec fn stores_right(self) -> bool {
        stores_right(self.handle, self.path.stores, self.path.opened.0.spec_plans())
    }

    /// `clauses::queue_right`.
    pub closed spec fn queue_right(self) -> bool {
        queue_right(self.intake, self.delivery.emitter(), self.handle, self.startup.rule_index)
    }

    /// `clauses::places_right`.
    pub closed spec fn places_right(self) -> bool {
        places_right(self.delivery.emitter(), self.own.reads.waits(), self.stopped)
    }

    /// `clauses::values_right`.
    pub closed spec fn values_right(self) -> bool {
        values_right(self.handle.steps(), self.kinds, self.stopped)
    }

    /// `clauses::requests_admitted`.
    pub closed spec fn requests_admitted(self) -> bool {
        requests_admitted(self.delivery.emitter(), self.handle, self.later)
    }

    /// `clauses::gave_right`.
    pub closed spec fn gave_right(self) -> bool {
        gave_right(self.gave, self.own.reads, self.handle)
    }

    /// `clauses::begun_right`.
    pub closed spec fn begun_right(self) -> bool {
        begun_right(self.begun, self.table, self.delivery.emitter(), self.stopped)
    }

    /// `readouts_holds`.
    pub closed spec fn readouts_holds(self) -> bool {
        readouts_holds(self.own.reads)
    }

    /// `clauses::numbers_right`.
    pub closed spec fn numbers_right(self) -> bool {
        numbers_right(self.own.reads, self.path, self.stopped)
    }

    /// `clauses::owed_right`.
    pub closed spec fn owed_right(self) -> bool {
        owed_right(self.own.reads, self.kinds, self.path.lists.2, self.path.opened.0.spec_plans())
    }

    /// `clauses::ends_right`.
    pub closed spec fn ends_right(self) -> bool {
        ends_right(self.ends, self.delivery.emitter(), self.own.reads.waits())
    }

    /// `clauses::places_named`.
    pub closed spec fn places_named(self) -> bool {
        places_named(self.own.reads)
    }

    /// `clauses::notes_ran`.
    pub closed spec fn notes_ran(self) -> bool {
        notes_ran(self.own.reads, self.ran())
    }

    /// `clauses::request_buffers_right`.
    pub closed spec fn request_buffers_right(self) -> bool {
        request_buffers_right(self.own.request_buffers, self.kinds, self.handle.steps().requests())
    }

    /// `last_picks::kept_right`.
    pub closed spec fn kept_right(self) -> bool {
        kept_right(
            self.own.last_picks,
            self.kinds,
            self.path.lists.2,
            self.path.opened.0.spec_plans(),
        )
    }

    /// `clauses::feed_tables_checked`.
    pub closed spec fn feed_tables_checked(self) -> bool {
        feed_tables_checked(self.ghost_written_records(), self.handle.steps().schema())
    }

    /// `clauses::written_right`.
    pub closed spec fn written_right(self) -> bool {
        written_right(self.ghost_written_records())
    }

    /// `clauses::plans_right`.
    pub closed spec fn plans_right(self) -> bool {
        plans_right(self.path.opened.1.raw, self.path.opened.0.spec_plans())
    }

    /// Which part used which staging slot or outbox, from the path's lists (`clauses::touch_of`).
    pub closed spec fn staging_touches(self) -> Touches {
        touch_of(self.path.lists)
    }

    /// The last use of each staging slot and outbox (`clauses::uses_of`).
    pub closed spec fn last_staging_uses(self) -> SlotUses {
        uses_of(self.path.sides, touch_of(self.path.lists))
    }

    /// What the producer's premises read of the session (`ExecutionState::session`).
    pub closed spec fn producer_session_parts(self) -> SessionParts<'static, B, K> {
        let p = self.path;
        let o = self.startup;
        SessionParts {
            sides: p.sides,
            slots: p.free,
            host: p.host,
            lists: p.lists,
            kinds: self.kinds,
            steps: self.handle.steps(),
            links: self.links(),
            fixed_at_startup: FixedAtStartup {
                devices: devices_of(p.sides.devices()),
                plan: o.plan,
                weights: o.weights,
                sem: sem_of(o.pe),
            },
            loaded_weights: p.load,
            opened: p.opened,
            homes: p.homes,
            placed: p.placed,
            uses: (self.staging_touches(), self.last_staging_uses()),
            emitted: self.own.reads.emitted(),
        }
    }

    /// `emitted_right` of the readouts.
    pub closed spec fn emitted_right(self, w: Served) -> bool {
        emitted_right(self.producer_session_parts(), w, self.own.reads.collected())
    }

    /// `outputs_right`, of the readouts.
    pub closed spec fn outputs_right(self, w: Served) -> bool {
        outputs_right(
            self.own.reads,
            SeenOutputs {
                served: stitched(w, self.links(), self.later),
                links: self.links(),
                schema: self.handle.steps().schema(),
            },
        )
    }

    /// `clauses::delivery_right`.
    pub closed spec fn delivery_right(self, w: Served) -> bool {
        delivery_right(self.delivery, self.handle, stitched(w, self.links(), self.later))
            && later_right(w, self.links(), self.later)
    }

    /// `clauses::requests_right`.
    pub closed spec fn requests_right(self, w: Served) -> bool {
        requests_right(self.handle.steps(), w, self.startup.rule)
    }

    /// `clauses::names_right`.
    pub closed spec fn names_right(self, w: Served) -> bool {
        names_right(self.producer_session_parts(), w, self.path.lists.2.len())
    }

    /// `clauses::slots_right`.
    pub closed spec fn slots_right(self, w: Served) -> bool {
        slots_right(self.producer_session_parts(), w)
    }

    /// `clauses::sources_right`.
    pub closed spec fn sources_right(self, w: Served) -> bool {
        sources_right(self.producer_session_parts(), w)
    }

    /// `records_upload::past::tables_kept`.
    pub closed spec fn tables_kept(self, w: Served) -> bool {
        super::proved::records_upload::past::tables_kept(
            self.path,
            self.ghost_written_records(),
            w.d,
            w.r,
        )
    }

    // ------------------------------------------------------------ The whole
    /// `ExecutionState::state_holds` at these parts.
    pub closed spec fn state_holds(self) -> bool {
        let o = self.startup;
        let p = self.path;
        &&& path_state(p, o.d) && table_kept(self.table_state, p.sides.live(), p.tables)
            && tables_vouched(self.table_state, self.handle.issuer())
        &&& ready_for(p, self.takes) && self.block_writers_match
        &&& verified(o.d, o.pe) && o.raw.den() == o.d && readout_facts(o.raw) && copies_ok(o.raw)
        &&& leaf_ground(self.startup.d, self.links())
        &&& self.session_num == self.handle.name().number
        &&& self.readouts_holds() && self.numbers_right() && self.owed_right()
            && self.places_named() && self.notes_ran()
        &&& self.engine_right() && self.watermark_right() && (!self.stopped ==> self.caught_up())
        &&& self.queue_right() && self.stores_right() && self.places_right() && self.ends_right()
        &&& self.requests_admitted() && self.gave_right() && self.begun_right()
            && self.resumed_runs_right
        &&& self.written_right() && self.feed_tables_checked() && self.plans_right()
            && self.request_buffers_right() && self.kept_right() && self.own_stores
            && self.copies_right
        &&& passes_right(self.passes, p.lists.2, o.raw) && self.values_right()
            && pass_positions_by_passes(self.handle, self.kinds)
    }

    /// `ExecutionState::run_holds` at these parts.
    pub closed spec fn run_holds(self, w: Served) -> bool {
        &&& path_holds(self.path, w.d, w.r)
        &&& self.emitted_right(w) && self.outputs_right(w) && self.delivery_right(w)
            && self.requests_right(w) && learned_right(self.handle.steps(), w, self.links())
        &&& records_held(w) && self.names_right(w) && self.tables_kept(w) && self.slots_right(w)
            && self.sources_right(w)
    }

    /// `ExecutionState::is_run` at these parts.
    pub closed spec fn is_run(self, w: Served) -> bool {
        let o = self.startup;
        &&& is_run_of_path(self.path, w.d, w.r) && host_values_named(
            self.producer_session_parts(),
            w.r,
        )
        &&& w.d == o.d && w.sem == sem_of(o.pe) && w.m == self.table
        &&& w.r.step_graph == (StepGraph {
            steps: self.handle.steps().step_graph().steps.take(self.ran() as int),
            ..self.handle.steps().step_graph()
        })
        &&& w.r.ingress == self.took.values && w.r.engine_fed == self.took.fed
        &&& w.r.weights == o.weights && w.r.emitted == self.own.reads.emitted()
    }

    /// `ExecutionState::holds` at these parts: the state, a run that they can be, and the clauses
    /// of every such run.
    pub closed spec fn holds(self) -> bool {
        &&& self.state_holds()
        &&& exists|w: Served| #[trigger] self.is_run(w)
        &&& forall|w: Served| #[trigger] self.is_run(w) ==> self.run_holds(w)
    }

    /// What `holds` says, part by part.
    pub proof fn lemma_holds(self)
        ensures
            self.holds() == {
                &&& self.state_holds()
                &&& exists|w: Served| #[trigger] self.is_run(w)
                &&& forall|w: Served| #[trigger] self.is_run(w) ==> self.run_holds(w)
            },
    {
    }

    /// **`w` is a run of these parts**, from the lines of `ExecutionState::is_run`.
    pub proof fn lemma_is_run(self, w: Served)
        requires
            is_run_of_path(self.path, w.d, w.r),
            host_values_named(self.producer_session_parts(), w.r),
            w.d == self.startup.d && w.sem == sem_of(self.startup.pe) && w.m == self.table,
            w.r.step_graph.steps == self.handle.steps().step_graph().steps.take(
                steps_count(self.path.lists.2) as int,
            ) && w.r.step_graph.group == self.handle.steps().step_graph().group,
            w.r.ingress == self.took.values && w.r.engine_fed == self.took.fed,
            w.r.weights == self.startup.weights && w.r.emitted == self.own.ghost_readouts().emitted,
        ensures
            self.is_run(w),
    {
        self.own.lemma_reads();
    }
}

/// **The parts of a session.** Closed: another crate can name them and use what `lemma_parts_of`
/// says of them, but sees no field of the session.
pub closed spec fn parts_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> ExecutionParts<L::Ops, R, P, B, K, W> {
    let o = s.path.startup();
    ExecutionParts {
        session_num: s.session_num,
        path: s.path.view(),
        table_state: s.path.table(),
        takes: s.path.spec_host_requirements(),
        block_writers_match: s.path.block_sides_and_cache_valid(),
        startup: StartupParts {
            d: o.served().d(),
            raw: o.served().raw(),
            pe: o.served().pe(),
            plan: o.spec_opened_plans().spec_checked_checkpoint().plan(),
            weights: o.spec_opened_plans().spec_checked_checkpoint().weights(),
            rule: o.step_rule(),
            row_shape: o.opened_from().row_shape,
            rule_index: o.spec_rule_index(),
            declared: declared_of::<L>(o.served().raw()),
        },
        own: GhostPrivateState {
            reads: s.reads,
            request_buffers: s.request_buffers,
            last_picks: s.last_picks,
        },
        handle: s.handle,
        policy: s.policy,
        delivery: s.delivery,
        intake: s.intake,
        gave: s.gave@,
        stopped: s.fault is Some,
        ends: s.ends@,
        kinds: s.kinds@,
        begun: s.begun@,
        table: s.table@,
        took: s.took@,
        later: s.runs.later@,
        resumed_runs_right: runs_right(
            s.runs,
            s.handle.outputs().client_by_later_run(),
            may_resume(s.links()),
            s.delivery.emitter().submitted(),
            s.delivery.emitter().next_id(),
        ) && delivered_matches_outputs(
            s.later(),
            s.handle.steps().requests(),
            o.served().pe().codecs,
        ) && kept_noted(s.later(), s.delivery.history()),
        own_gave: |j: int, w: Seq<SpecUnitWords>| s.own.gave(j, w),
        own_stores: own_right(
            s.own,
            s.path.view().next as nat,
            s.reads.collected() as nat,
            s.fault is Some,
        ) && own_stores_match_records(
            s.own,
            s.kinds@,
            s.path.view().lists.2,
            telling(s.handle.steps()),
        ) && own_opened::<L::Kinds, K::Unit>(
            s.path.view().opened.1.raw,
            s.path.view().opened.1.keys.parts,
            s.own.drivers().units(),
            s.own.plans(),
            s.path.view().opened.0.spec_plans(),
        ) && own_followed(
            s.own,
            s.recurrent_states,
            s.handle.states_name(),
            s.handle.steps().step_graph().steps.len(),
        ),
        copies_right: copies_right(s.copied()) && s.copying_right() && host_places_filled(
            s.copied(),
            s.copying,
            s.policy.host_cache,
        ) && holds_now(s),
        passes: s.passes@,
    }
}

/// **At the parts of a session, the whole is the session's own**, clause by clause: its state,
/// which runs it can be, and what it keeps of each run.
proof fn lemma_parts_are<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served)
    ensures
        parts_of(s).state_holds() == s.state_holds(),
        parts_of(s).is_run(w) == s.is_run(w),
        parts_of(s).run_holds(w) == s.run_holds(w),
{
    let x = parts_of(s);
    s.path.lemma_inv_view();
    reveal(ExecutionState::state_holds);
    reveal(ExecutionState::is_run);
    reveal(ExecutionState::run_holds);
    assert(x.producer_session_parts() == s.session());
    assert(x.ghost_written_records() == s.written());
}

/// The parts have the session's own list of what its records are.
pub(in crate::execution_state) proof fn lemma_kinds_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    ensures
        parts_of(s).kinds == s.kinds@,
{
}

/// **The parts of a session hold exactly if the session does** (`ExecutionState::holds`, which
/// every call ensures). For a proof in another crate.
pub proof fn lemma_parts_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    ensures
        parts_of(s).holds() == s.holds(),
{
    let x = parts_of(s);
    assert forall|w: Served| #[trigger]
        x.is_run(w) == s.is_run(w) && x.run_holds(w) == s.run_holds(w) by {
        lemma_parts_are(s, w);
    }
    assert(x.state_holds() == s.state_holds()) by {
        lemma_parts_are(s, arbitrary());
    }
    if x.holds() {
        let w = choose|w: Served| #[trigger] x.is_run(w);
        assert(s.is_run(w));
        assert forall|w: Served| #[trigger] s.is_run(w) implies s.run_holds(w) by {
            assert(x.is_run(w));
        }
    }
    if s.holds() {
        let w = choose|w: Served| #[trigger] s.is_run(w);
        assert(x.is_run(w));
        assert forall|w: Served| #[trigger] x.is_run(w) implies x.run_holds(w) by {
            assert(s.is_run(w));
        }
    }
}

} // verus!

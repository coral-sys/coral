//! **The running session** ([`ExecutionState`]): the one owner of everything between the clients
//! and the GPUs, and what it keeps true.
//!
//! It is made of the path to the GPUs (`path`), the readouts (`readouts`), the engine's step table
//! with its policy, the clients' streams and their queue, and the buffer parts. Each part keeps its
//! own invariant. The clauses that tie two of them are in `clauses`, and [`calls`] has the contract
//! of every call.
//!
//! **Which run a clause speaks of.** The session keeps no run. It keeps what a run of it must have
//! (`is_run`): the path's logs, records and memory, the first steps of the lineage, the values that
//! its steps took in, and the outputs written down. A clause is stated of every such run, so it
//! never speaks of a value that only the world knows, and `is_run` needs no trust assumption.
//!
//! **Two kinds of records.** On a deployment with page cells every step runs in a batch record; one
//! request alone is a batch of one. Records of one request, which keep what they leave in a buffer
//! part, are for deployments without page cells.
//!
//! **What is not a field.** Verified startup is inside the path. The links, the deployment, the
//! weights and the meaning are read from it, and the number of steps that ran is read from the list
//! of records. The devices' own report of a failure is the path's.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "contracts and clauses: plain cargo strips what reads them"
    )
)]
use coral_runtime_execution::session::control::deliver::Delivery;
use coral_runtime_execution::session::control::intake::SubmissionReceiver;
use coral_runtime_execution::session::control::{
    EngineHandle, SessionFault, RequestBuffers, StepRule, PageReusePolicy,
};
use coral_runtime_execution::session::names::SubmittedAs;
use coral_runtime_execution::session::path::PathParts;
use coral_runtime_execution::session::readouts::Readouts;
use coral_runtime_execution::session::session_run::SessionParts;
use coral_runtime_execution::session::steps_took::TookIn;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::deliver::candidates::SeenOutputs,
    leaves_given::leaf_ground,
    startup_gives::sem_of,
    startup_kept::fixed_at_startup,
    path::calls::path_later,
    path::groups::{path_holds, is_run_of_path, path_state},
    readouts::emit::{emitted_right, outputs_right},
    readouts::readouts_holds,
    session_run::host_values_named,
    steps_took::steps_ran,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::reqs_later;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{readout_facts, verified};
use coral_spec::serving::links::LinksV;
use coral_runtime_table_checks::session_library::{DriverListOf, SessionLibrary};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::SpecUnitWords;
use coral_runtime_table_checks::store_driver::{StoresWithHistories, StoreDrivers};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::unit_restore::InvocationHeader;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::requests_kept;
use coral_spec::serving::request::{RequestMap, Served};
use coral_runtime_plugin::plugin::End;
use coral_spec::model::graph::{StepGraph, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use coral_collections::by_number::NumberMap;
use vstd::prelude::*;

mod at_open;
pub mod built_of;
pub mod by_invariant;
pub mod calls;
pub(crate) mod clauses;
mod clients;
pub mod copies;
mod restore_has_no_users;
pub(crate) mod restored_by_record;
mod copies_restored;
pub(crate) mod copies_filled;
pub(crate) mod copies_held;
pub(crate) mod states_above;
pub(crate) mod states_held;
pub(crate) mod copies_written;
pub(crate) mod offload_has_no_writers;
pub(crate) mod pages_named;
pub(crate) mod pages_seen;
pub mod decides;
mod deliver;
mod flights;
pub mod session_gate;
mod grown;
pub(crate) mod has_run;
pub use coral_runtime_execution::session::last_picks;
pub mod look;
mod looks;
pub mod marks;
pub mod names;
mod numbers;
mod observe;
mod open;
mod overlap;
mod own_state_restored;
mod own_stop;
pub mod checked_execution;
pub mod passes;
pub mod propose;
pub(crate) mod proved;
mod read_stores;
pub(crate) mod record_kinds;
pub mod released;
pub mod rooms;
pub mod rows_ahead;
mod runs;
pub mod serial;
pub mod several;
pub mod request_slots;
pub mod preempt;
mod slices;
pub(crate) mod steps;
mod submit;
mod value_words;
pub mod values;
pub mod theorem;
pub mod world;

#[cfg(verus_keep_ghost)]
use clauses::*;
#[cfg(verus_keep_ghost)]
use copies_filled::host_places_filled;
#[cfg(verus_keep_ghost)]
use copies_held::holds_now;
use copies_written::CopiesKept;
#[cfg(verus_keep_ghost)]
use copies_written::copies_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::restored_from_slot::restored_from_slot;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::BufferId;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::served_list::PlacedList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::AssertData;
use coral_runtime_execution::session::path::open::copies::CopyPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::copies::copies_over;
use last_picks::LastPicks;
#[cfg(verus_keep_ghost)]
use last_picks::kept_right;

#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{preemption::kept_noted, later_right};

verus! {

/// **A running session**, the single owner of each of its parts.
#[verifier::reject_recursive_types(W)]
pub struct ExecutionState<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> {
    /// The number that this session's names carry, and no other session's (`SessionNumber`). Each
    /// call compares it, so a name of another session is refused with that reason. No proof rests
    /// on the number being unique.
    session_num: u64,
    /// The devices, their memory, what was submitted, and the verified startup.
    path: PathParts<'a, L, R, F, B, K>,
    /// Which output belongs to which record.
    reads: Readouts,
    /// The steps and the requests, the slices, the outputs that requests may go on from, and the
    /// step rule.
    handle: EngineHandle<L::Ops, R>,
    /// The verified policy.
    policy: decides::Decides<P>,
    /// The clients' streams, and what was delivered.
    delivery: Delivery<R::ReqState, W>,
    /// The session's end of the clients' queue.
    intake: SubmissionReceiver<W>,
    /// Which buffer part of the devices' memory each request has.
    request_buffers: RequestBuffers,
    /// For each entry of the buffer in which the GPU keeps outputs for the next record: whose
    /// output it holds. Set after every submission whose plan writes the buffer, even one that
    /// failed.
    last_picks: LastPicks,
    /// The stores of the library's own kinds, and what every record did in them.
    own: StoresWithHistories<DriverListOf<L>>,
    /// What a record of each copying plan writes. Read once, when the session opened.
    copying: CopyPlans,
    /// Which recurrent states those stores last saw in the request slots' units. This is the
    /// session's half of that knowledge; the engine has the other.
    recurrent_states: coral_runtime_table_checks::request_cells::states_seen::StatesStoreHalf,
    /// For each request, the outputs of its last delivery that it may go on from: the number of
    /// each, and its step.
    gave: NumberMap<Vec<(u64, usize)>>,
    /// For each request that is served, the step that gives its first output, once a submitted
    /// record runs it.
    begun: NumberMap<usize>,
    /// For each request that was preempted, the later runs of its text, and which of them runs at
    /// the moment.
    runs: preempt::Runs,
    /// Why the session stopped, if it did. Set before any client's stream ends.
    fault: Option<SessionFault>,
    /// For each request that is over and still waits for an output: how it ended. A late delivery
    /// reads it.
    ends: Vec<(u64, End)>,
    /// The outputs that the last `observe` dropped because their requests were over, and in which
    /// it found no fault: each by its record and its place in the record. Rebuilt by every
    /// `observe` that returns `Ok`. The invariant says nothing of it.
    late: Vec<(u64, u64)>,
    /// What the passes brought back, from the last `observe` that took in a pass. Each entry is of
    /// a record whose plan only proposes (`passes_right`).
    passes: Vec<passes::PassLeft>,
    /// What each submitted record is, as its names say it. One entry for each record on the path's
    /// list.
    kinds: record_kinds::InvocationKinds,
    /// The requests whose first output step ran, each with its own steps. Set after every
    /// submission, even one that failed.
    table: Ghost<RequestMap>,
    /// What the steps that ran took in. Set after every submission, even one that failed.
    took: Ghost<TookIn>,
}

/// What the first `n` steps took in is the same in `b` as in `a`: a record adds the values of its
/// own steps and changes no other.
#[verifier::opaque]
pub(crate) open spec fn took_later(a: TookIn, b: TookIn, n: nat) -> bool {
    forall|id: ValueId|
        #![trigger a.values.contains_key(id)]
        #![trigger b.values.contains_key(id)]
        #![trigger a.fed.contains(id)]
        #![trigger b.fed.contains(id)]
        id.step.0 < n ==> {
            &&& a.values.contains_key(id) == b.values.contains_key(id)
            &&& a.values.contains_key(id) ==> a.values[id] == b.values[id]
            &&& a.fed.contains(id) == b.fed.contains(id)
        }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    // ------------------------------------------------------------ What it is made of, for the
    // proofs
    /// The step rule's links.
    pub(crate) closed spec fn links(&self) -> LinksV {
        R::links(self.path.startup().step_rule().words())
    }

    /// How many steps the submitted records run.
    pub(crate) closed spec fn ran(&self) -> nat {
        steps_ran(self.path.view().lists.2)
    }

    /// **What the producer's premises read of the session**, assembled from its fields.
    pub closed spec fn session(&self) -> SessionParts<'static, B, K> {
        let (p, startup) = (self.path.view(), self.path.startup());
        let touches = touch_of(p.lists);
        SessionParts {
            sides: p.sides,
            slots: p.free,
            host: p.host,
            lists: p.lists,
            kinds: self.kinds@,
            steps: self.handle.steps(),
            links: self.links(),
            fixed_at_startup: fixed_at_startup(
                startup.spec_opened_plans().spec_checked_checkpoint(),
                startup.served().pe(),
                p.sides.devices(),
            ),
            loaded_weights: p.load,
            opened: p.opened,
            homes: p.homes,
            placed: p.placed,
            uses: (touches, uses_of(p.sides, touches)),
            emitted: self.reads.emitted(),
        }
    }

    /// What the clause about the records' bytes reads.
    pub(crate) closed spec fn written(&self) -> Written<K::Unit> {
        let p = self.path.view();
        Written {
            raw: p.opened.1.raw,
            lists: p.lists,
            opened: p.opened.0.spec_plans(),
            kinds: self.kinds@,
            tables: p.tables,
            took: self.took@,
            next: p.next,
            taken: self.handle.taken(),
            step_graph: self.handle.steps().step_graph(),
            edge: self.links().input_edge,
            chain: chain_of(self.handle),
            gave: |j: int, w: Seq<SpecUnitWords>| self.own.gave(j, w),
            stopped: self.fault is Some,
        }
    }

    /// What the session read of the copying plans matches these plans, over the path's caches and
    /// stores.
    pub(crate) closed spec fn copying_right(&self) -> bool {
        let p = self.path.view();
        self.copying.over() == copies_over::<L>(
            p.opened.1.raw,
            p.opened.1.keys.parts,
            p.pools,
            p.stores,
        )
    }

    /// What the clause about the copying records reads.
    pub(crate) closed spec fn copied(&self) -> CopiesKept {
        let p = self.path.view();
        CopiesKept {
            raw: p.opened.1.raw,
            kinds: self.kinds@,
            records: p.lists.2,
            next: p.next as int,
            taken: self.handle.taken(),
            caches: copies_over::<L>(
                p.opened.1.raw,
                p.opened.1.keys.parts,
                p.pools,
                p.stores,
            ).caches,
            of: copies_over::<L>(
                p.opened.1.raw,
                p.opened.1.keys.parts,
                p.pools,
                p.stores,
            ).cache_tables,
            chain: chain_of(self.handle),
            histories: self.own.records(),
            words: self.own.words(),
            units: self.own.drivers().units(),
            store_about: |a: AssertData| L::Kinds::store_about(a),
            came: |
                a: InvocationHeader,
                g: int,
                rec: coral_runtime_session_tables::cells::InvocationCellAccess,
            |
                L::Kinds::came(
                    p.opened.1.raw,
                    p.opened.1.keys.parts,
                    a,
                    self.own.drivers().units(),
                    g,
                    rec,
                ),
            one_slot: |jk: (int, int), ae: (BufferId, BufferId), n: nat|
                restored_from_slot(p, jk, ae, n),
        }
    }

    /// **`w` is a run of this session**, as far as the session can say. What the world did (the
    /// trace, and what the kernels computed) is left open. `steps_written` and `host_values_named`
    /// say how a run is made from the records and that trace. They choose which run is meant, so
    /// nobody has to prove them of a session. No trust assumption stands here.
    ///
    /// A run may have more captured graphs than the devices made. That weakens nothing: what is
    /// said of every run is then said of more runs, not of fewer. The trace has only the devices'
    /// own graphs (`released`).
    #[verifier::opaque]
    pub closed spec fn is_run(&self, w: Served) -> bool {
        let startup = self.path.startup();
        let r = w.r;
        &&& is_run_of_path(self.path.view(), w.d, r) && host_values_named(self.session(), r)
        &&& w.d == startup.served().d() && w.sem == sem_of(startup.served().pe())
        &&& w.m == self.table@
        &&& w.r.step_graph == (StepGraph {
            steps: self.handle.steps().step_graph().steps.take(self.ran() as int),
            ..self.handle.steps().step_graph()
        })
        &&& w.r.ingress == self.took@.values && w.r.engine_fed == self.took@.fed
        &&& w.r.weights == startup.spec_opened_plans().spec_checked_checkpoint().weights()
        &&& w.r.emitted == self.reads.emitted()
    }

    // ------------------------------------------------------------ The invariant
    /// **What the session keeps without reference to a run**: it holds whatever the world does, and
    /// gives a run to speak of (`lemma_has_run`).
    #[verifier::opaque]
    pub(crate) closed spec fn state_holds(&self) -> bool {
        let (p, startup, emit) = (self.path.view(), self.path.startup(), self.delivery.emitter());
        let stopped = self.fault is Some;
        // 1. The path. Its own invariant is listed beside what the clauses read of it, because only
        // that invariant speaks of the path's runtime table, which the view leaves out.
        &&& path_state(p, startup.served().d()) && self.path.inv() && tables_vouched(
            self.path.table(),
            self.handle.issuer(),
        )
        // What verified startup established. The plan verifier's facts and those of the copies:
        // every host byte that a unit names lies in its buffer, each host buffer has one use, and
        // an upload reads the buffer that its launch names. A write to a host buffer is the same at
        // any memory (`host_writes_fixed`), so two runs agree on the slots. The rule's links fit
        // the deployment's graph.
        &&& verified(startup.served().d(), startup.served().pe()) && startup.served().raw().den()
            == startup.served().d()
        &&& readout_facts(startup.served().raw()) && copies_ok(startup.served().raw())
        &&& leaf_ground(
            startup.served().d(),
            self.links(),
        )
        // 2. The readouts, and that both count the same records.
        &&& readouts_holds(self.reads) && numbers_right(self.reads, p, stopped)
        &&& owed_right(self.reads, self.kinds@, p.lists.2, p.opened.0.spec_plans()) && places_named(
            self.reads,
        ) && notes_ran(
            self.reads,
            self.ran(),
        )
        // 3. The engine, and the clients' queue. The session's names carry the number that its
        // engine was opened with. So the engine refuses a token made from a name as another
        // session's exactly when the name is another session's.
        &&& self.session_num == self.handle.name().number
        &&& engine_right(
            self.handle,
            self.policy,
            startup.step_rule(),
            startup.opened_from().row_shape,
            self.ran(),
        )
        &&& watermark_right(self.handle, self.reads.collected(), stopped) && (!stopped
            ==> caught_up(self.handle, self.ran(), p.next))
        &&& queue_right(self.intake, emit, self.handle, startup.spec_rule_index())
        &&& stores_right(
            self.handle,
            p.stores,
            p.opened.0.spec_plans(),
        )
        // 4. The places in the clients' queues.
        &&& places_right(emit, self.reads.waits(), stopped) && ends_right(
            self.ends@,
            emit,
            self.reads.waits(),
        )
        // 5. The part of delivery that reads no run.
        &&& requests_admitted(emit, self.handle, self.later()) && gave_right(
            self.gave@,
            self.reads,
            self.handle,
        )
        &&& begun_right(self.begun@, self.table@, emit, stopped)
        &&& preempt::runs_right(
            self.runs,
            self.handle.outputs().client_by_later_run(),
            preempt::may_resume(self.links()),
            emit.submitted(),
            emit.next_id(),
        )
        &&& preempt::delivered_matches_outputs(
            self.later(),
            self.handle.steps().requests(),
            startup.served().pe().codecs,
        )
        // The deliveries that each was noted with are the beginning of what its client has had
        // since.
        &&& kept_noted(
            self.later(),
            self.delivery.history(),
        )
        // 7. What each record was given, and that a feed table names the outputs that the GPU held.
        &&& written_right(self.written()) && feed_tables_checked(
            self.written(),
            self.handle.steps().schema(),
        ) && plans_right(
            p.opened.1.raw,
            p.opened.0.spec_plans(),
        )
        // 8. The buffer parts.
        &&& request_buffers_right(
            self.request_buffers,
            self.kinds@,
            self.handle.steps().requests(),
        )
        // 11. The outputs that the GPU keeps.
        &&& kept_right(
            self.last_picks,
            self.kinds@,
            p.lists.2,
            p.opened.0.spec_plans(),
        )
        // 12. The stores of the library's own kinds.
        &&& own_right(self.own, p.next as nat, self.reads.collected() as nat, stopped)
            && own_stores_match_records(
            self.own,
            self.kinds@,
            p.lists.2,
            telling(self.handle.steps()),
        )
        &&& own_opened::<L::Kinds, K::Unit>(
            p.opened.1.raw,
            p.opened.1.keys.parts,
            self.own.drivers().units(),
            self.own.plans(),
            p.opened.0.spec_plans(),
        )
        &&& own_followed(
            self.own,
            self.recurrent_states,
            self.handle.states_name(),
            self.handle.steps().step_graph().steps.len(),
        )
        // 13. The records that copy: each thing that one copies is the request's.
        &&& copies_right(self.copied())
            && self.copying_right()
        // And what filled each place in the host's memory.
        &&& host_places_filled(
            self.copied(),
            self.copying,
            self.policy.host_cache,
        )
        // And the pages of each copy that was not collected are held for it: no step reads a page
        // that the copy brings, or writes a page that it takes out.
        &&& holds_now(*self)
        // 14. What `proposals` may give out.
        &&& passes_right(
            self.passes@,
            p.lists.2,
            startup.served().raw(),
        )
        // 15. The auxiliary inputs of requests.
        &&& values_right(
            self.handle.steps(),
            self.kinds@,
            stopped,
        )
        // 16. The pass positions that a network's passes made: each names its pass.
        &&& pass_positions_by_passes(self.handle, self.kinds@)
    }

    /// **Every clause that speaks of a run, of one run `w`.** Two runs of one session agree on
    /// each.
    #[verifier::opaque]
    pub(crate) closed spec fn run_holds(&self, w: Served) -> bool {
        let (p, s) = (self.path.view(), self.session());
        // 1. The path.
        &&& path_holds(
            p,
            w.d,
            w.r,
        )
        // 2. The outputs written down, owed and back.
        &&& emitted_right(
            s,
            w,
            self.reads.collected(),
        )
        // Of the stitched run, in which a client has one chain, whichever runs of its text gave its
        // tokens. That is `w` where no request was preempted.
        &&& outputs_right(
            self.reads,
            SeenOutputs {
                served: self.stitched(w),
                links: self.links(),
                schema: self.handle.steps().schema(),
            },
        )
        // 5. Delivery.
        &&& delivery_right(
            self.delivery,
            self.handle,
            self.stitched(w),
        )
        // And each later run took in the tokens that its client had been given.
        &&& later_right(
            w,
            self.links(),
            self.later(),
        )
        // 6. The requests, and what each step took in.
        &&& requests_right(
            self.handle.steps(),
            w,
            self.path.startup().step_rule(),
        )
        // What the steps learned of the tokens that they took on the device.
        &&& learned_right(
            self.handle.steps(),
            w,
            self.links(),
        )
        // 9. What the records say, and their names.
        &&& records_right(w) && names_right(
            s,
            w,
            p.lists.2.len(),
        )
        // And what the block tables were before each record of steps, even while it runs.
        &&& proved::records_upload::past::tables_kept(
            p,
            self.written(),
            w.d,
            w.r,
        )
        // 10. The host's memory: the slots, and what the host units read.
        &&& slots_right(s, w) && sources_right(s, w)
    }

    /// **The invariant**: what the session keeps of itself, a run that it can be, and every clause
    /// of every such run. Without the second part, an `is_run` that no run meets would make the
    /// third part empty, and no proof would notice.
    pub closed spec fn holds(&self) -> bool {
        &&& self.state_holds()
        &&& exists|w: Served| #[trigger] self.is_run(w)
        &&& forall|w: Served| #[trigger] self.is_run(w) ==> self.run_holds(w)
    }

    /// **What no call changes.** The path only grows, under one startup. The lineage keeps its
    /// name, every linked step and every registered request. The emitter is the same one and
    /// forgets no request. No request loses its place in the table. What the steps that ran took
    /// in, and the outputs written down, stay. A session that stopped stays stopped, for the same
    /// reason.
    pub closed spec fn grew(&self, old: &Self) -> bool {
        &&& self.session_num == old.session_num && self.path.startup() == old.path.startup()
        &&& path_later(old.path.view(), self.path.view())
        &&& self.handle.name() == old.handle.name() && self.handle.rule() == old.handle.rule()
        &&& self.handle.steps().schema() == old.handle.steps().schema()
        &&& old.handle.steps().step_graph().steps.is_prefix_of(
            self.handle.steps().step_graph().steps,
        )
        &&& reqs_later(old.handle.steps().requests(), self.handle.steps().requests())
        &&& self.delivery.emitter().extends(&old.delivery.emitter())
            && old.delivery.history().is_prefix_of(self.delivery.history())
        &&& requests_kept(old.table@, self.table@) && took_later(old.took@, self.took@, old.ran())
        &&& old.reads.emitted().is_prefix_of(self.reads.emitted()) && old.reads.collected()
            <= self.reads.collected()
        &&& self.intake.serves() == old.intake.serves() && self.intake.session()
            == old.intake.session() && self.intake.rule_index() == old.intake.rule_index()
        &&& self.intake.gate() == old.intake.gate()
        &&& old.kinds@.is_prefix_of(self.kinds@)
        &&& old.fault is Some ==> self.fault == old.fault
    }
}

} // verus!

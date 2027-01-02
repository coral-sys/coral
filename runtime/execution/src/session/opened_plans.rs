//! **What a session checks once, when it opens, and keeps for every record** (`OpenedPlans`), made
//! from a `VerifiedDeployment` before anything is loaded. Each check belongs to another module and
//! is called as it is there. This file adds the walk over the plans and hosts, one refusal type
//! that names the plan and the check (`OpenRefusal`), and the conjunction of what the checks ensure
//! (`plans_opened`).
//!
//! `plan_opened` says what is checked of one plan. Some checks concern the whole deployment: the
//! checkpoint and the load plan (`check_startup`), the sizes of the weights that an op reads
//! (`check_weight_limits`), the lengths of the client leaves (`check_leaf_lengths`), and the buffer
//! parts (`check_buffer_parts`). Whether the plans' copies to and from the host's memory use the
//! copy stream is decided here too (`OpenedPlans::uses_copy_stream`), but nothing is refused for
//! it.
//!
//! The field `OpenedPlans::host_rows` is a placeholder (`OpenPending`) for the opened devices' host
//! sides (`OpenedParts::hosts` of `coral_runtime_plugin::plugin::open`). It holds nothing, and no
//! statement here says anything about it.
//!
//! The homes and each plan's offsets are not here. They exist only once device memory is allocated,
//! and the name of an inbox changes with each record. They are a value of their own
//! (`session/homes`).
use super::control::record_works::{keep_launches, KeptLaunch};
use super::names::plan_takes::{open_kind, KindRefused};
use coral_runtime_table_checks::frame_names::kind::{
    names_batched_requests_x, runs_last_step, stepless, InvocationKind,
};
use super::names::pieces_read_by_tables::{check_pieces, PieceRefused};
use super::names::words::{check_words, WordsRefused};
use super::opened::weight_limits::check_weight_limits;
use super::opened::{check_leaf_lengths, check_startup, OpenFault, CheckedLoadPlan};
use coral_runtime_table_checks::staged_facts::record_writer::plain::{
    open_plain_writer, ProposingPlanWriter,
};
use coral_runtime_table_checks::staged_facts::record_writer::WriterFault;
use coral_runtime_runner::host_units::{open_host_units, HostRefusal, HostUnits, HostWork, PlanRead};
use coral_runtime_runner::runner::plan_events::{events_of, nothing_to_pair, EventsRefused, PlanEvents};
use coral_runtime_runner::runner::plan_meet::readbacks::{check_reads_paired, count_readbacks};
use coral_runtime_runner::runner::plan_meet::reads::check_reads_alone;
use coral_runtime_runner::runner::plan_meet::{check_meet_cases, check_preds_share, MeetRefused};
use super::homes::slots::check_staged;
use copy_stream_eligible::check_copy_stream_eligible;
use stays::CopyStreamRefusal;
use kept_apart::check_apart;
use states_named_by_record::check_states_all;
#[cfg(verus_keep_ghost)]
use states_named_by_record::{lemma_states_named_by_record_moved, states_named_by_record};
#[cfg(verus_keep_ghost)]
use kept_apart::one_place_each;
#[cfg(verus_keep_ghost)]
use copy_stream_eligible::{copy_stream_eligible, lemma_copy_stream_eligible_moved};
use host_free::check_host_free;
use left::places_and_left;
use one_plan::open_one;
use olds::check_olds;
#[cfg(verus_keep_ghost)]
use olds::olds_named;
#[cfg(verus_keep_ghost)]
use left::exits_claimed;
use outputs::{check_outputs, open_output};
#[cfg(verus_keep_ghost)]
use outputs::{output_opened, outputs_sized};
#[cfg(verus_keep_ghost)]
use host_free::host_units_free;
use pages::{check_page_facts, check_pages, reads_pool};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_served::names_no_number;
#[cfg(verus_keep_ghost)]
use pages::{cells_in_pool, pages_opened, pool_read};
use buffer_part::{check_buffer_parts, buffer_part_param_of};
use value_unit::{kind_made, unit_of};
#[cfg(verus_keep_ghost)]
use value_unit::{makes_opened, unit_opened};
#[cfg(verus_keep_ghost)]
use buffer_part::{
    lemma_buffer_part_unnamed, buffer_part_named, buffer_part_opened, buffer_parts_opened,
};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_table_checks::staged_facts::opened::{open_plan, OpenedPlan};
use coral_runtime_table_checks::served_list::{cells_of_stores, named_of};
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::record_open::PlanPlacesFault;
use coral_runtime_table_checks::staged_facts::record_open_backs::{check_backs, RefusedPreviousStep};
use coral_runtime_table_checks::staged_facts::record_open_stores::{open_stores, StoreOpenFault};
use coral_runtime_table_checks::staged_facts::record_states::{CellBuffers, StoreCopies, StoreTables};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::contract_at;
use coral_runtime_table_checks::staged_facts::record_params::{
    buffer_part_param, ParamFault, ParamNames, InvocationParams,
};
use coral_runtime_table_checks::staged_facts::record_uploads::{open_uploads, BlockUpload};
use coral_plan_ir::data::{DeploymentData, DeviceKindData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_graph_ir::ids::NodeIx;
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeviceData;
use coral_plan_dataflow::kept_picks::plan_keeps_outputs;
use coral_plan_verifier::output_fact::OutputFact;
use coral_plan_ir::plugin::library::FormatData;
use coral_plan_ir::plugin::links::Links;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_spec::execution::plan_verifier::Deployment;
use coral_plan_verifier::verify::VerifiedDeployment;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernelIn};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use wide_tokens::check_has_wide_token;
#[cfg(verus_keep_ghost)]
use wide_tokens::has_wide_token;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
#[cfg(verus_keep_ghost)]
use {
    super::control::record_works::launches_kept,
    super::names::plan_takes::{copies_plan, opened_kind, plan_takes},
    super::names::pieces_read_by_tables::pieces_read_by_tables,
    super::names::words::names_words,
    super::opened::weight_limits::weights_within,
    super::opened::{leaf_shapes, leaves_fit, LeafShapes},
    coral_runtime_table_checks::frame_names::kind::{by_request, only_steps, kind_stepless},
    coral_runtime_table_checks::served_list::PlacedList,
    coral_runtime_table_checks::staged_facts::record_open::places_opened,
    coral_runtime_table_checks::staged_facts::record_open_backs::{
        plan_back_ports_use_words, stores_at,
    },
    coral_plan_ir::bounds::input_bounds_ok,
    coral_runtime_table_checks::staged_facts::record_open_stores::stores_opened,
    coral_runtime_table_checks::staged_facts::record_states::no_store,
    coral_runtime_table_checks::staged_facts::record_uploads::uploads_opened,
    super::homes::slots::staged_alone,
    coral_runtime_runner::host_units::{
        bytes_proposed, host_units_match_policy, host_units_ok, lemma_moved_units, on_host,
    },
    coral_plan_dataflow::filled_first::{lemma_reads_filled, plan_reads_filled, reads_filled},
    coral_plan_devices::devices::lemma_plan_den,
    coral_runtime_runner::runner::plan_events::{
        copies_alone, events_match, one_fill_owner, pairs_ok,
    },
    coral_runtime_runner::runner::plan_meet::readbacks::{readback_count, reads_paired},
    coral_runtime_runner::runner::plan_meet::reads::reads_have_own_hosts,
    coral_runtime_runner::runner::plan_meet::{meet_cases, preds_share},
    coral_plan_dataflow::closed_block_reads::closed_blocks_stored,
    coral_plan_dataflow::kept_picks::keeps_outputs,
    coral_plan_dataflow::proposals::{proposals_apart, proposes},
    coral_plan_verifier::verify::{lemma_plan_rule_facts, readout_facts},
    coral_runtime_plugin::plugin::checkpoint::nats,
    coral_spec::execution::memory::DeviceId,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;

pub mod copy_stream_eligible;
pub mod stays;
pub mod host_free;
pub mod launches_bound;
pub mod plugin_table;
pub mod blocks;
pub mod kept_apart;
pub mod left;
pub mod olds;
mod one_plan;
pub mod outputs;
pub mod pages;
pub mod buffer_part;
pub mod states_named_by_record;
pub mod value_unit;
pub mod wide_tokens;

pub use refusal::OpenRefusal;

pub mod built_of;

mod refusal;

mod hosts;
mod given;
mod moved;
use hosts::{host_reads_of, host_rows, open_plan_hosts};
#[cfg(verus_keep_ghost)]
use hosts::reads_named;
use given::give_plan;
#[cfg(verus_keep_ghost)]
use given::lemma_units_more;
#[cfg(verus_keep_ghost)]
pub(super) use moved::lemma_plans_moved;
#[cfg(verus_keep_ghost)]
pub use hosts::hosts_idle;
#[cfg(verus_keep_ghost)]
pub use moved::{lemma_kept_apart, lemma_limits_opened, lemma_opened_pages_and_buffer_part};

verus! {

/// A placeholder for a result of verified startup that is not used here. It holds nothing, only
/// this file makes one, and no statement of this file says anything about it.
pub struct OpenPending {
    _not_filled: (),
}

/// The placeholder.
fn pending() -> (r: OpenPending) {
    OpenPending { _not_filled: () }
}

/// What one plan was opened to.
pub struct PlanOpened<U> {
    /// Its entry facts, classified (`open_plan`).
    entry_facts: OpenedPlan,
    /// Its host units on each host, in the order of `OpenedPlans::hosts` (`open_host_units`).
    host: Vec<HostUnits<U>>,
    /// Where the tables of a record's block are (`open_places`).
    places: InvocationPlaces,
    /// The uploads that copy a record's block to the GPUs, each with the source of each fact that
    /// it states (`open_uploads`). Empty for a plan whose records run no step and that does not
    /// propose.
    uploads: Vec<BlockUpload>,
    /// Its integer parameters, if its records run steps (`InvocationParams::open`).
    params: Option<InvocationParams>,
    /// Its units as events (`events_of`).
    events: PlanEvents,
    /// What each record's work list needs of its launches, by event (`keep_launches`).
    launches: Vec<Option<KeptLaunch>>,
    /// The host's reads, each with what it reads. `events_of` leaves these units out.
    reads: Vec<PlanRead>,
    /// The host of each of `reads`, as an index into `OpenedPlans::hosts`.
    read_rows: Vec<usize>,
    /// Whether its records are of one request each, its input or one step after it
    /// (`InvocationBatch::Last`), and not of tokens.
    one_request: bool,
    /// What its records do (`open_kind`).
    kind: InvocationKind,
    /// Where it hands the rule's output to the host (`open_output`).
    output: Option<OutputFact>,
    /// Whether its records write the outputs that the GPU keeps for the next record.
    keeps: bool,
    /// The kind of the values that its records compute (`kind_made`).
    computed_value_kind: Option<u64>,
    /// The writer of its blocks, for a plan that only proposes (`open_plain_writer`).
    plain: Option<ProposingPlanWriter>,
}

impl<U> PlanOpened<U> {
    /// Its entry facts, classified.
    pub closed spec fn spec_plan_entry_facts(&self) -> OpenedPlan {
        self.entry_facts
    }

    /// Its host units on each host.
    pub closed spec fn spec_host_units(&self) -> Seq<HostUnits<U>> {
        self.host@
    }

    /// Its units as events.
    pub closed spec fn spec_events(&self) -> PlanEvents {
        self.events
    }

    /// Its launches, in the form that every record's work list uses.
    pub closed spec fn spec_launches(&self) -> Seq<Option<KeptLaunch>> {
        self.launches@
    }

    /// The host's reads, each with what it reads.
    pub closed spec fn spec_plan_host_reads(&self) -> Seq<PlanRead> {
        self.reads@
    }

    /// The host of each read.
    pub closed spec fn spec_read_hosts(&self) -> Seq<usize> {
        self.read_rows@
    }

    /// Where the tables of a record's block are.
    pub closed spec fn spec_table_places(&self) -> InvocationPlaces {
        self.places
    }

    /// The uploads that copy a record's block to the GPUs.
    pub closed spec fn spec_uploads(&self) -> Seq<BlockUpload> {
        self.uploads@
    }

    /// Its integer parameters.
    pub closed spec fn spec_params(&self) -> Option<InvocationParams> {
        self.params
    }

    /// Where the tables of a record's block are.
    pub fn table_places(&self) -> (r: &InvocationPlaces)
        ensures
            *r == self.spec_table_places(),
    {
        &self.places
    }

    /// The uploads that copy a record's block to the GPUs, as the record check uses them
    /// (`BlockUploads`).
    pub fn uploads(&self) -> (r: &[BlockUpload])
        ensures
            r@ == self.spec_uploads(),
    {
        self.uploads.as_slice()
    }

    /// Its integer parameters. `None`: its records run no step (`kind_stepless`).
    pub fn params(&self) -> (r: Option<&InvocationParams>)
        ensures
            r matches Some(x) ==> self.spec_params() == Some(*x),
            r is None ==> self.spec_params() is None,
    {
        self.params.as_ref()
    }

    /// What its records do.
    pub closed spec fn spec_plan_invocation_kind(&self) -> InvocationKind {
        self.kind
    }

    /// What its records do.
    pub fn plan_invocation_kind(&self) -> (r: InvocationKind)
        ensures
            r == self.spec_plan_invocation_kind(),
    {
        self.kind
    }

    /// Where it hands the rule's output to the host.
    pub closed spec fn spec_output(&self) -> Option<OutputFact> {
        self.output
    }

    /// Where it hands the rule's output to the host. `None`: nowhere, so no batch token of its
    /// records may give an output.
    pub fn output(&self) -> (r: Option<OutputFact>)
        ensures
            r == self.spec_output(),
    {
        self.output
    }

    /// The kind of the values that its records compute, if they compute any.
    pub closed spec fn spec_computed_value_kind(&self) -> Option<u64> {
        self.computed_value_kind
    }

    /// The kind of the values that its records compute, if they compute any.
    pub fn computed_value_kind(&self) -> (r: Option<u64>)
        ensures
            r == self.spec_computed_value_kind(),
    {
        self.computed_value_kind
    }

    /// Whether its records write the outputs that the GPU keeps for the next record.
    pub closed spec fn spec_writes_kept_outputs(&self) -> bool {
        self.keeps
    }

    /// Whether its records write the outputs that the GPU keeps for the next record.
    pub fn keeps(&self) -> (r: bool)
        ensures
            r == self.spec_writes_kept_outputs(),
    {
        self.keeps
    }

    /// The writer of its blocks, for a plan that only proposes.
    pub closed spec fn spec_plain_writer(&self) -> Option<ProposingPlanWriter> {
        self.plain
    }

    /// The writer of its blocks, for a plan that only proposes.
    pub fn plain_writer(&self) -> (r: Option<&ProposingPlanWriter>)
        ensures
            r matches Some(w) ==> self.spec_plain_writer() == Some(*w),
            r is None ==> self.spec_plain_writer() is None,
    {
        self.plain.as_ref()
    }

    /// Whether its records are of one request each.
    pub closed spec fn spec_one_request(&self) -> bool {
        self.one_request
    }

    /// Whether its records are of one request each, so that their names are those of
    /// `InvocationBatch::Last` and not those of batch tokens.
    pub fn one_request(&self) -> (r: bool)
        ensures
            r == self.spec_one_request(),
    {
        self.one_request
    }

    /// Its units as events.
    pub fn events(&self) -> (r: &PlanEvents)
        ensures
            *r == self.spec_events(),
    {
        &self.events
    }

    /// Its launches, in the form that every record's work list uses (`InvocationParts::launches`).
    pub fn launches(&self) -> (r: &[Option<KeptLaunch>])
        ensures
            r@ == self.spec_launches(),
    {
        self.launches.as_slice()
    }

    /// The host's reads, each with what it reads.
    pub fn reads(&self) -> (r: &[PlanRead])
        ensures
            r@ == self.spec_plan_host_reads(),
    {
        self.reads.as_slice()
    }

    /// The host of each read, as an index into `OpenedPlans::hosts`.
    pub fn read_rows(&self) -> (r: &[usize])
        ensures
            r@ == self.spec_read_hosts(),
    {
        self.read_rows.as_slice()
    }

    /// Its entry facts, classified.
    pub fn plan_entry_facts(&self) -> (r: &OpenedPlan)
        ensures
            *r == self.spec_plan_entry_facts(),
    {
        &self.entry_facts
    }

    /// Its host units on host `i` of `OpenedPlans::hosts`.
    pub fn host_units_on(&self, i: usize) -> (r: &HostUnits<U>)
        requires
            i < self.spec_host_units().len(),
        ensures
            *r == self.spec_host_units()[i as int],
    {
        &self.host[i]
    }
}

/// **What a session checked once, when it opened**, and keeps for every record.
pub struct OpenedPlans<U> {
    /// The checkpoint against its pins and the load plan's entry facts (`check_startup`).
    checked_checkpoint: CheckedLoadPlan,
    /// The hosts of the deployment, in device order.
    hosts: Vec<u64>,
    /// Each plan, in plan order.
    plans: Vec<PlanOpened<U>>,
    /// `Ok`: the plans' copies to and from the host's memory use the copy stream
    /// (`copy_stream_eligible`). `Err`: why not.
    copy_stream: Result<(), CopyStreamRefusal>,
    /// A placeholder for the opened devices' host sides (`OpenedParts::hosts`).
    #[allow(dead_code, reason = "a named place for the opened devices' host sides, filled when the session takes them")]
    host_rows: OpenPending,
}

impl<U> OpenedPlans<U> {
    /// What was checked of the checkpoint and the load plan.
    pub closed spec fn spec_checked_checkpoint(&self) -> CheckedLoadPlan {
        self.checked_checkpoint
    }

    /// The hosts.
    pub closed spec fn spec_hosts(&self) -> Seq<u64> {
        self.hosts@
    }

    /// The plans.
    pub closed spec fn spec_plans(&self) -> Seq<PlanOpened<U>> {
        self.plans@
    }

    /// Whether the copies to and from the host's memory use the copy stream.
    pub closed spec fn spec_uses_copy_stream(&self) -> bool {
        self.copy_stream is Ok
    }

    /// Whether the copies to and from the host's memory use a queue of their own, the copy stream.
    pub fn uses_copy_stream(&self) -> (r: bool)
        ensures
            r == self.spec_uses_copy_stream(),
    {
        self.copy_stream.is_ok()
    }

    /// Why the copies stay on the steps' queue. `None`: they use the copy stream.
    #[allow(clippy::manual_ok_err, reason = "Verus reads the explicit match")]
    pub fn copy_stream_refusal(&self) -> (r: Option<CopyStreamRefusal>)
        ensures
            r is None == self.spec_uses_copy_stream(),
    {
        match self.copy_stream {
            Ok(()) => None,
            Err(why) => Some(why),
        }
    }

    /// What was checked of the checkpoint and the load plan.
    pub fn checked_checkpoint(&self) -> (r: &CheckedLoadPlan)
        ensures
            *r == self.spec_checked_checkpoint(),
    {
        &self.checked_checkpoint
    }

    /// The hosts, in device order.
    pub fn hosts(&self) -> (r: &[u64])
        ensures
            r@ == self.spec_hosts(),
    {
        self.hosts.as_slice()
    }

    /// How many plans there are.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self.spec_plans().len(),
    {
        self.plans.len()
    }

    /// Plan `p`, opened.
    pub fn plan(&self, p: usize) -> (r: &PlanOpened<U>)
        requires
            p < self.spec_plans().len(),
        ensures
            *r == self.spec_plans()[p as int],
    {
        &self.plans[p]
    }

    /// No plan's units were moved out yet. `give_units` requires it and does not restore it.
    #[verifier::opaque]
    pub open spec fn units_own(&self) -> bool {
        forall|p: int|
            0 <= p < self.spec_plans().len() ==> #[trigger] hosts_own(
                self.spec_plans()[p].spec_host_units(),
            )
    }

    /// **Moves the kernel's units of every plan to the end of `list`**, plan by plan and within a
    /// plan host by host (`HostUnits::give`), since a session's records name their units in one
    /// list. Nothing else of the plans changes.
    pub fn give_units(self, list: &mut Vec<U>) -> (r: Self)
        requires
            self.units_own(),
        ensures
            r.spec_checked_checkpoint() == self.spec_checked_checkpoint() && r.spec_hosts()
                == self.spec_hosts() && r.spec_uses_copy_stream() == self.spec_uses_copy_stream()
                && r.spec_plans().len() == self.spec_plans().len(),
            old(list)@.is_prefix_of(final(list)@),
            forall|p: int|
                0 <= p < self.spec_plans().len() ==> units_listed(
                    self.spec_plans()[p],
                    #[trigger] r.spec_plans()[p],
                    final(list)@,
                ),
    {
        let ghost (ps, l0) = (self.plans@, list@);
        assert forall|p: int| 0 <= p < ps.len() implies #[trigger] hosts_own(
            ps[p].spec_host_units(),
        ) by {
            reveal(OpenedPlans::units_own);
            assert(self.spec_plans()[p] == ps[p]);
        }
        let mut left = self.plans;
        let mut plans: Vec<PlanOpened<U>> = Vec::with_capacity(left.len());
        while !left.is_empty()
            invariant
                plans@.len() + left@.len() == ps.len() && left@ == ps.skip(plans@.len() as int),
                l0.is_prefix_of(list@),
                forall|p: int| 0 <= p < ps.len() ==> #[trigger] hosts_own(ps[p].spec_host_units()),
                forall|p: int|
                    0 <= p < plans@.len() ==> units_listed(ps[p], #[trigger] plans@[p], list@),
            decreases left@.len(),
        {
            let ghost (n, l1, done) = (plans@.len() as int, list@, plans@);
            let x = left.remove(0);
            assert(x == ps[n]);
            assert(hosts_own(ps[n].spec_host_units()));
            let y = give_plan(x, list);
            plans.push(y);
            assert forall|p: int| 0 <= p < plans@.len() implies units_listed(
                ps[p],
                #[trigger] plans@[p],
                list@,
            ) by {
                if p < n {
                    assert(plans@[p] == done[p]);
                    lemma_units_more(ps[p], plans@[p], l1, list@);
                }
            }
            assert(left@ =~= ps.skip(plans@.len() as int));
        }
        OpenedPlans {
            checked_checkpoint: self.checked_checkpoint,
            hosts: self.hosts,
            plans,
            copy_stream: self.copy_stream,
            host_rows: self.host_rows,
        }
    }
}

/// The units on these hosts were not moved yet.
#[verifier::opaque]
pub open spec fn hosts_own<U>(hs: Seq<HostUnits<U>>) -> bool {
    forall|i: int| 0 <= i < hs.len() ==> (#[trigger] hs[i]).unmoved()
}

/// `b` is `a` with the kernel's units of its hosts in `list`; everything else that it says is
/// unchanged.
#[verifier::opaque]
pub open spec fn units_listed<U>(a: PlanOpened<U>, b: PlanOpened<U>, list: Seq<U>) -> bool {
    &&& b.spec_plan_entry_facts() == a.spec_plan_entry_facts() && b.spec_table_places()
        == a.spec_table_places() && b.spec_uploads() == a.spec_uploads() && b.spec_params()
        == a.spec_params() && b.spec_events() == a.spec_events()
    &&& b.spec_launches() == a.spec_launches() && b.spec_plan_host_reads()
        == a.spec_plan_host_reads() && b.spec_read_hosts() == a.spec_read_hosts()
    &&& b.spec_one_request() == a.spec_one_request() && b.spec_plan_invocation_kind()
        == a.spec_plan_invocation_kind() && b.spec_output() == a.spec_output()
        && b.spec_writes_kept_outputs() == a.spec_writes_kept_outputs()
        && b.spec_computed_value_kind() == a.spec_computed_value_kind() && b.spec_plain_writer()
        == a.spec_plain_writer() && b.spec_host_units().len() == a.spec_host_units().len()
    &&& forall|i: int|
        0 <= i < a.spec_host_units().len() ==> (#[trigger] b.spec_host_units()[i]).same(
            &a.spec_host_units()[i],
        ) && b.spec_host_units()[i].listed_in(list)
}

/// The hosts of `d` are `hosts`: each is a device of kind `Host`, every such device is listed, and
/// they are in device order.
#[verifier::opaque]
pub open spec fn hosts_are(d: DeploymentData, hosts: Seq<u64>) -> bool {
    &&& forall|i: int|
        0 <= i < hosts.len() ==> (#[trigger] hosts[i]) < d.devices@.len()
            && d.devices@[hosts[i] as int].kind is Host
    &&& forall|h: int|
        0 <= h < d.devices@.len() && (#[trigger] d.devices@[h]).kind is Host ==> exists|i: int|
            0 <= i < hosts.len() && hosts[i] == h
    &&& forall|i: int, j: int| 0 <= i < j < hosts.len() ==> hosts[i] < hosts[j]
}

/// The parameters `x` of plan `p` agree with the parts `n` of the keys and the places `t`: with the
/// counts in the keys, and with the parameters by which the plan's facts bound the batched requests
/// and the outputs. `None`: no record of the plan runs a step.
#[verifier::opaque]
pub open spec fn params_opened(
    p: PlanData,
    n: KeyParts,
    t: InvocationPlaces,
    kind: InvocationKind,
    x: Option<InvocationParams>,
) -> bool {
    match x {
        Some(x) => {
            &&& x.kind == kind && x.base@.len() == p.frame.params@.len()
            &&& x.names.counts_keys(n) && x.names.per_gpu_counts == n.per_gpu_counts && x.names.each
                == coral_plan_units::key_ranges::most_shard_tokens_in(
                p.frame.params@,
                n.per_gpu_counts,
            )
            &&& t.requests_param matches Some(r) ==> x.names.batched_requests == r
            &&& t.picks_param matches Some(r) ==> x.names.picks
                == r
            // A record of tokens has no buffer part of its own; each of its requests has one.
            &&& kind is Tokens ==> x.names.buffer_part == u64::MAX
        },
        None => kind_stepless(kind),
    }
}

/// **Plan `p` was opened to `po`** over deployment `v`, host kernel `k` and the rule's links `l`.
///
/// Host work: the entry facts are classified against the graph and the codecs. On each host the
/// host units are what `open_host_units` gives, and none has an integer precondition
/// (`host_units_free`).
///
/// Events: the units as events are what `events_of` gives, with the launches kept for the work
/// lists (`launches_kept`), without the listed reads. Each read is a unit of a host that reads that
/// exit fact, and there is at most one, alone on its host. The runner orders every two ordered
/// events that share a device, and every declared predecessor that shares one with its event. The
/// plan has as many readbacks as reads unless it copies (`readbacks_read_or_copied`), and each read
/// waits on the one readback that copies its bytes (`reads_paired`).
///
/// Records: they are of one request exactly if the keys say so, and then every key is one that such
/// a record names. The keys need only steps that this kind of record names (`plan_takes`). The
/// parameters agree with the keys and the places (`params_opened`), and the buffer part or the unit
/// of a value is set at the parameter by which the facts name it (`buffer_part_opened`,
/// `unit_opened`).
///
/// Tables: the places are what `open_places` gives, the uploads what `open_uploads` gives if the
/// records run steps, and the names read their words there unless the plan copies (`names_words`).
/// What the pages require holds (`pages_opened`).
///
/// Outputs: if the plan hands outputs of the rule to the host, it does so at the kept fact
/// (`output_opened`) and whole (`outputs_sized`). Every buffer that its events put in a staging
/// slot or an outbox is alone in its allocation, starts at its first tile and is stated by no entry
/// fact (`staged_alone`), so the slot can stand for the buffer's home.
///
/// What the kernels of its units take from outside is filled (`plan_reads_filled`).
#[verifier::opaque]
pub open spec fn plan_opened<'a, L: SessionLibrary, B: Backend, K: HostKernel<B>>(
    po: PlanOpened<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    l: LinksV,
    hosts: Seq<u64>,
    p: int,
) -> bool {
    &&& po.spec_plan_entry_facts().wf()
    &&& po.spec_plan_entry_facts().facts() == v.raw().plans@[p].entry@
    &&& po.spec_plan_entry_facts().graph() == v.raw().reference_graph.den()
    &&& po.spec_plan_entry_facts().cx() == v.pe().codecs
    &&& po.spec_host_units().len() == hosts.len()
    &&& forall|i: int|
        #![trigger po.spec_host_units()[i]]
        0 <= i < hosts.len() ==> {
            let hu = po.spec_host_units()[i];
            &&& hu.deployment() == v.d()
            &&& hu.plan() == p as nat
            &&& hu.host() == DeviceId(hosts[i] as nat)
            &&& host_units_ok::<B, K>(hu, k)
            &&& host_units_match_policy::<B, K>(hu, k, v.pe().policy, v.pe().codecs)
        }
    &&& events_match(v.raw(), p, po.spec_plan_host_reads(), po.spec_events().events@)
    &&& launches_kept(v.raw(), p, po.spec_events().events@, po.spec_launches())
    &&& pairs_ok(po.spec_events().events@)
    &&& one_fill_owner(po.spec_events().events@)
    &&& po.spec_plan_host_reads().len() <= 1
    &&& reads_have_own_hosts(v.raw(), p, po.spec_plan_host_reads())
    &&& meet_cases(v.raw(), p, po.spec_plan_host_reads())
    &&& preds_share(v.raw(), p)
    &&& readbacks_read_or_copied(po)
    &&& reads_paired(v.raw(), p, po.spec_plan_host_reads(), po.spec_events())
    &&& po.spec_read_hosts().len() == po.spec_plan_host_reads().len()
    &&& forall|x: int|
        0 <= x < po.spec_read_hosts().len() ==> #[trigger] po.spec_read_hosts()[x] < hosts.len()
    &&& forall|x: int|
        #![trigger po.spec_plan_host_reads()[x]]
        0 <= x < po.spec_plan_host_reads().len()
            ==> po.spec_host_units()[po.spec_read_hosts()[x] as int].has(
            po.spec_plan_host_reads()[x].0 as int,
            HostWork::Read(po.spec_plan_host_reads()[x].1),
        ) && (po.spec_plan_host_reads()[x].1 is Bytes ==> proposes(v.raw(), p))
    &&& po.spec_one_request() == by_request(v.raw().plans@[p])
    &&& po.spec_one_request() ==> only_steps(v.raw().plans@[p])
    &&& po.spec_table_places().gives == !(po.spec_plan_invocation_kind() is TakesValue) && (
    po.spec_plan_invocation_kind() is TakesValue ==> !po.spec_writes_kept_outputs())
    &&& places_opened(v.raw(), p, po.spec_table_places()) && exits_claimed::<L::Stores>(v.raw(), p)
    &&& tables_opened::<L::Kinds, K::Unit>(v.raw(), v.keys().parts, po, p) && backs_opened(
        v.raw(),
        l,
        po,
        p,
    )
    &&& po.spec_params() is Some ==> uploads_opened(
        v.raw(),
        p,
        po.spec_table_places(),
        po.spec_uploads(),
    )
    &&& po.spec_plan_invocation_kind() is Proposes ==> plain_opened(v.raw(), po, p)
    &&& po.spec_plan_invocation_kind() is Copies ==> says_no_word(v.raw(), p) && olds_named(
        v.raw(),
        p,
    )
    &&& po.spec_plan_invocation_kind() is Copies || names_words(v.raw(), p, po.spec_table_places())
    &&& params_opened(
        v.raw().plans@[p],
        v.keys().parts,
        po.spec_table_places(),
        po.spec_plan_invocation_kind(),
        po.spec_params(),
    )
    &&& host_units_free(v.raw(), p) && po.spec_writes_kept_outputs() == keeps_outputs(v.raw(), p)
    &&& pages_opened(v.raw(), p, po.spec_params()) && cells_in_pool(v.raw(), po.spec_table_places())
    &&& po.spec_plan_invocation_kind() is Copies || names_no_number(v.raw(), p)
    &&& buffer_part_opened(v.raw(), po.spec_params()) && unit_opened(
        v.raw(),
        p,
        po.spec_plan_invocation_kind(),
        po.spec_params(),
    ) && makes_opened(v.raw(), p, po.spec_plan_invocation_kind(), po.spec_computed_value_kind())
    &&& plan_takes(v.d(), v.keys().parts, p as nat, po.spec_plan_invocation_kind())
    &&& output_opened(v.d(), l, p as nat, po.spec_output())
    &&& outputs_sized(
        v.d(),
        l,
        p as nat,
        po.spec_plan_invocation_kind(),
        po.spec_table_places().picks,
        v.keys().parts.token_count_param,
    )
    &&& staged_alone(v.raw().plans@[p], po.spec_events().events@)
    &&& plan_reads_filled(v.raw(), p)
}

/// A record of the opened plan may have `n` readbacks: as many as the host reads in the same
/// record. The readbacks of a copy are for a later record, so there the host reads none and `n` is
/// not limited.
#[verifier::opaque]
pub open spec fn readback_count_matches_plan<U>(po: PlanOpened<U>, n: nat) -> bool {
    if po.spec_plan_invocation_kind() is Copies {
        po.spec_plan_host_reads().len() == 0
    } else {
        n == po.spec_plan_host_reads().len()
    }
}

/// **The host reads what a record of the opened plan copies to it in the same record, unless the
/// plan copies** (`readback_count_matches_plan`). A plan that copies has no host code: only the
/// driver runs it, so its record has no block. Every event of it is a copy between a GPU and a
/// host, so its record can stay on the queue for copies.
#[verifier::opaque]
pub open spec fn readbacks_read_or_copied<U>(po: PlanOpened<U>) -> bool {
    readbacks_match_reads(
        po.spec_plan_invocation_kind() is Copies,
        po.spec_plan_host_reads(),
        po.spec_events(),
        po.spec_host_units(),
    )
}

/// The same, for the parts of a plan before they are put together.
#[verifier::opaque]
pub open spec fn readbacks_match_reads<U>(
    copies: bool,
    reads: Seq<PlanRead>,
    events: PlanEvents,
    hs: Seq<HostUnits<U>>,
) -> bool {
    if copies {
        reads.len() == 0 && hosts_idle(hs) && copies_alone(events.events@)
    } else {
        readback_count(events.events@, events.events@.len() as int) == reads.len()
    }
}

/// **No event of plan `p` states a fact about a word that it leaves, or requires one before it
/// runs**: it stores only values or bytes. So an upload of its record has no fact to check, and its
/// copies write the same from any memory.
#[verifier::opaque]
pub open spec fn says_no_word(d: DeploymentData, p: int) -> bool {
    forall|u: int, j: int|
        0 <= u < d.plans@[p].units@.len() && 0 <= j < contract_at(d, p, u).events@.len() ==> (
        #[trigger] contract_at(d, p, u).events@[j]).int_post@.len() == 0 && contract_at(
            d,
            p,
            u,
        ).events@[j].int_pre@.len() == 0
}

/// **Plan `p` only proposes, and was opened with the writer of its blocks**: its uploads are all of
/// its copies from the host that state a fact. So a record of it can be built from plain words and
/// checked by the plan's own facts. The facts that the block does not decide must be about a cache
/// write through the engine's own block table. The path checks that, since it knows the tables
/// (`path::each_table::pass_tabled`).
#[verifier::opaque]
pub open spec fn plain_opened<U>(d: DeploymentData, po: PlanOpened<U>, p: int) -> bool {
    po.spec_plain_writer() matches Some(w) && w.writes_for(
        d,
        p,
        po.spec_table_places(),
        po.spec_uploads(),
    )
}

/// **Plan `p` was opened with the tables of the library's own stores**, which are where its copies
/// put them. A plan that is not for tokens has none.
#[verifier::opaque]
pub open spec fn tables_opened<S: PlacedList, U>(
    d: DeploymentData,
    n: KeyParts,
    po: PlanOpened<U>,
    p: int,
) -> bool {
    &&& po.spec_table_places().recurrent_states@ == S::tables(d, n, p)
        && po.spec_table_places().copies@ == S::copies(d, n, p) && stores_opened(
        d,
        p,
        po.spec_table_places(),
    )
    &&& po.spec_plan_invocation_kind() is Tokens || no_store(
        po.spec_table_places().recurrent_states@,
    )
}

/// **In a plan for tokens, a port that reads the step before each batch token, or before a
/// request's piece, uses the words of a store that the plan has** (`plan_back_ports_use_words`,
/// `pieces_read_by_tables`). A plan for a single step of one request names that step without a
/// word.
// verus-lint: allow(no-new-open-spec): one implication, which the names proof takes as stated
pub open spec fn backs_opened<U>(d: DeploymentData, l: LinksV, po: PlanOpened<U>, p: int) -> bool {
    po.spec_plan_invocation_kind() is Tokens ==> {
        let s = stores_at(po.spec_table_places().recurrent_states@, po.spec_table_places().copies);
        plan_back_ports_use_words(d, p, s) && pieces_read_by_tables(d, p, l, s)
    }
}

/// Refuses a plan that is not for tokens but has a table of a store, and a plan for tokens in which
/// a port that reads the step before a batch token, or before a piece, does not use a store's
/// words.
fn check_kind_stores(
    d: &DeploymentData,
    p: usize,
    l: &Links,
    kind: InvocationKind,
    tables: &[Option<StoreTables>],
    copies: &StoreCopies,
) -> (r: Result<(), OpenRefusal>)
    requires
        copies@.len() == tables@.len(),
        input_bounds_ok(*d),
        p < d.plans@.len(),
    ensures
        r is Ok ==> (kind is Tokens || no_store(tables@)) && (kind is Tokens
            ==> plan_back_ports_use_words(*d, p as int, stores_at(tables@, *copies))
            && pieces_read_by_tables(*d, p as int, l@, stores_at(tables@, *copies))),
{
    if let InvocationKind::Tokens = kind {
        if let Err(why) = check_backs(d, p, tables, copies) {
            return Err(OpenRefusal::Backs { plan: p, why });
        }
        return match check_pieces(d, p, l, tables, copies) {
            Ok(()) => Ok(()),
            Err(why) => Err(OpenRefusal::Pieces { plan: p, why }),
        };
    }
    match check_no_store(kind, tables) {
        Ok(()) => Ok(()),
        Err(store) => Err(OpenRefusal::StoreOfNoBatch { plan: p, store }),
    }
}

/// Checks that a plan that is not for tokens has no table of a store. `Err`: the first store that
/// has one.
fn check_no_store(kind: InvocationKind, tables: &[Option<StoreTables>]) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> kind is Tokens || no_store(tables@),
{
    if let InvocationKind::Tokens = kind {
        return Ok(());
    }
    let mut g: usize = 0;
    while g < tables.len()
        invariant
            g <= tables@.len(),
            forall|i: int| 0 <= i < g ==> (#[trigger] tables@[i]) is None,
        decreases tables@.len() - g,
    {
        if tables[g].is_some() {
            return Err(g);
        }
        g += 1;
    }
    proof {
        reveal(no_store);
    }
    Ok(())
}

/// Each plan's kind is the one that its facts, its keys and its place in the deployment give
/// (`opened_kind`). `load` is the load plan, and it does not offload or restore a page.
#[verifier::opaque]
pub open spec fn kinds_opened<U>(plans: Seq<PlanOpened<U>>, d: DeploymentData, load: int) -> bool {
    &&& forall|p: int|
        0 <= p < plans.len() ==> (#[trigger] plans[p]).spec_plan_invocation_kind() == opened_kind(
            d,
            p,
            p == load,
            plans[p].spec_one_request(),
        )
    &&& !copies_plan(d, load)
}

/// **Everything that verified startup checked**: the checkpoint and the load plan
/// (`CheckedLoadPlan::checked`), the weights against the ops that read them (`weights_within`),
/// each client leaf against what it is given (`leaves_fit`), the hosts, each plan (`plan_opened`)
/// and its kind, the buffer parts, and, if copies use the copy stream, what that requires.
#[verifier::opaque]
pub open spec fn plans_opened<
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
) -> bool {
    &&& o.spec_checked_checkpoint().checked::<F, L::Codecs>(v.model(), v.raw(), load, ck.0, ck.1)
    &&& weights_within::<L::Ops>(v.raw(), o.spec_checked_checkpoint().weights())
    &&& leaves_fit(v.d(), leaves.0, leaves.1)
    &&& hosts_are(v.raw(), o.spec_hosts())
    &&& o.spec_plans().len() == v.raw().plans@.len()
    &&& forall|p: int|
        0 <= p < o.spec_plans().len() ==> #[trigger] plan_opened::<L, B, K>(
            o.spec_plans()[p],
            v,
            k,
            leaves.0,
            o.spec_hosts(),
            p,
        )
    &&& kinds_opened(o.spec_plans(), v.raw(), load)
    &&& buffer_parts_opened(v.raw(), load)
    &&& o.spec_uses_copy_stream() ==> copy_stream_eligible(v.raw(), o.spec_plans())
        && one_place_each::<L::Kinds>(v.raw()) && states_named_by_record::<L::Kinds, K::Unit>(
        v.raw(),
        o.spec_plans(),
    )
}

/// The parameters of plan `p`'s records of kind `kind`, whose keys count with `n` and whose places
/// are `t`. `buffer_part` is the parameter by which the facts of all plans name a request's buffer
/// part (`buffer_part_param_of`). If no fact names one, it is the plan's one parameter that is not
/// a count.
pub fn open_params(
    p: &PlanData,
    n: &KeyParts,
    t: &InvocationPlaces,
    kind: InvocationKind,
    buffer_part: Option<u64>,
) -> (r: Result<Option<InvocationParams>, ParamFault>)
    ensures
        r matches Ok(x) ==> params_opened(*p, *n, *t, kind, x),
        r matches Ok(Some(x)) ==> x.kind == kind && ((kind is TakesInput || kind is RunsStep
            || kind is TakesValue) && buffer_part is Some ==> Some(x.names.buffer_part)
            == buffer_part),
{
    proof {
        reveal(params_opened);
    }
    if stepless(kind) {
        return Ok(None);
    }
    if let Some(c) = t.picks_param {
        if c != n.picks {
            return Err(ParamFault::Count(c));
        }
    }
    let ranges = p.frame.params.as_slice();
    let prev = t.feed.as_ref().map(|f| f.prev);
    let mut names = ParamNames::new(n, t.requests_param, None, prev);
    if !matches!(kind, InvocationKind::Tokens) {
        let named = buffer_part;
        let buffer_part = match named {
            Some(s) => Some(s),
            None => buffer_part_param(ranges, &names),
        };
        names = ParamNames::new(n, t.requests_param, buffer_part, prev);
    }
    match InvocationParams::open(ranges, names.in_plan(ranges), kind) {
        Ok(x) => Ok(Some(x)),
        Err(e) => Err(e),
    }
}

/// **How the block of a record of plan `p` reaches the GPUs**: its uploads, if its records run
/// steps (`kind.1`) or only propose. A plan that only proposes also gets the writer of the block,
/// with the tables in which it looks up its tokens. `tokens` holds the leaf by which the decode
/// rule gives a step its token, and whether the rule has a token whose ID needs more than 16 bits.
fn open_plan_block(
    d: &DeploymentData,
    p: usize,
    places: &InvocationPlaces,
    kind: (InvocationKind, bool),
    tokens: (NodeIx, bool),
    cs: &mut CopyChains,
    looked: &mut u64,
) -> (r: Result<(Vec<BlockUpload>, Option<ProposingPlanWriter>), OpenRefusal>)
    requires
        input_bounds_ok(*d),
        old(cs).of(*d, p as int),
        p < d.plans@.len(),
    ensures
        final(cs).of(*d, p as int),
        r matches Ok(x) ==> (kind.1 ==> uploads_opened(*d, p as int, *places, x.0@)) && (
        kind.0 is Proposes ==> (x.1 matches Some(w) && w.writes_for(*d, p as int, *places, x.0@)))
            && (x.1 matches Some(w) ==> w.tokens_exceed_16_bits == tokens.1),
{
    let proposing = matches!(kind.0, InvocationKind::Proposes);
    if !kind.1 && !proposing {
        return Ok((Vec::new(), None));
    }
    let uploads = match open_uploads(d, p, places, cs, looked) {
        Ok(us) => us,
        Err(why) => return Err(OpenRefusal::Uploads { plan: p, why }),
    };
    if !proposing {
        return Ok((uploads, None));
    }
    let plain = match open_plain_writer(
        d,
        p,
        places,
        uploads.as_slice(),
        tokens.0,
        tokens.1,
        looked,
    ) {
        Ok(w) => Some(w),
        Err(why) => return Err(OpenRefusal::Plain { plan: p, why }),
    };
    Ok((uploads, plain))
}

/// Checks that the runner orders plan `p`: every two ordered events that share a device
/// (`check_meet_cases`, with the same `reads` of exit facts as `events_of`), and every declared
/// predecessor that shares one with its event (`check_preds_share`). At most one unit reads exit
/// facts, alone on its host (`check_reads_alone`), since the host reads a record's outputs once,
/// after the record.
pub fn check_orders(d: &DeploymentData, p: usize, reads: &[PlanRead]) -> (r: Result<
    (),
    OpenRefusal,
>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> meet_cases(*d, p as int, reads@) && preds_share(*d, p as int) && reads@.len()
            <= 1 && reads_have_own_hosts(*d, p as int, reads@),
{
    if reads.len() > 1 {
        return Err(OpenRefusal::Reads { plan: p, unit: reads[1].0 });
    }
    if let Err((read, other)) = check_reads_alone(d, p, reads) {
        return Err(OpenRefusal::ReadRow { plan: p, read, other });
    }
    if let Err(why) = check_meet_cases(d, p, reads) {
        return Err(OpenRefusal::Meet { plan: p, why });
    }
    if let Err(why) = check_preds_share(d, p) {
        return Err(OpenRefusal::Meet { plan: p, why });
    }
    Ok(())
}

/// Checks that plan `p`, whose events are `events`, reads back exactly what the host reads: it has
/// as many readbacks as `reads` (`count_readbacks`), and each read waits on the one that copies its
/// bytes (`check_reads_paired`). If `copies` is set, the plan's readbacks are for a later record,
/// and it must have no read.
pub fn check_readbacks(
    d: &DeploymentData,
    p: usize,
    reads: &[PlanRead],
    events: &PlanEvents,
    copies: bool,
) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> (if copies {
            reads@.len() == 0
        } else {
            readback_count(events.events@, events.events@.len() as int) == reads@.len()
        }) && reads_paired(*d, p as int, reads@, *events),
{
    let have = count_readbacks(events.events.as_slice());
    if (if copies {
        0
    } else {
        have
    }) != reads.len() {
        return Err(OpenRefusal::Readbacks { plan: p, have });
    }
    match check_reads_paired(d, p, reads, events) {
        Ok(()) => Ok(()),
        Err((read, unit)) => Err(OpenRefusal::ReadWait { plan: p, read, unit }),
    }
}

/// Checks `says_no_word` for a plan that copies, and refuses it by the unit that states or requires
/// such a fact.
fn check_no_word_said(d: &DeploymentData, p: usize, copies: bool) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok && copies ==> says_no_word(*d, p as int),
{
    if !copies {
        return Ok(());
    }
    let units = &d.plans[p].units;
    let mut u: usize = 0;
    while u < units.len()
        invariant
            u <= units@.len() && units@ == d.plans@[p as int].units@ && p < d.plans@.len(),
            forall|x: int, j: int|
                0 <= x < u && 0 <= j < contract_at(*d, p as int, x).events@.len() ==> (
                #[trigger] contract_at(*d, p as int, x).events@[j]).int_post@.len() == 0
                    && contract_at(*d, p as int, x).events@[j].int_pre@.len() == 0,
        decreases units@.len() - u,
    {
        let k = units[u].contract.0 as usize;
        if k as u64 != units[u].contract.0 || k >= d.contracts.len() {
            return Err(OpenRefusal::CopySaysWord { plan: p, unit: u });
        }
        let c = &d.contracts[k];
        assert(*c == contract_at(*d, p as int, u as int));
        let mut j: usize = 0;
        while j < c.events.len()
            invariant
                j <= c.events@.len(),
                forall|x: int|
                    0 <= x < j ==> (#[trigger] c.events@[x]).int_post@.len() == 0
                        && c.events@[x].int_pre@.len() == 0,
            decreases c.events@.len() - j,
        {
            if !c.events[j].int_post.is_empty() || !c.events[j].int_pre.is_empty() {
                return Err(OpenRefusal::CopySaysWord { plan: p, unit: u });
            }
            j += 1;
        }
        u += 1;
    }
    proof {
        reveal(says_no_word);
    }
    Ok(())
}

/// Checks that no unit of plan `p`, which has `n` units, runs on a host of `host`. It is called for
/// a plan that copies.
fn check_no_host_unit<B: Backend, K: HostKernel<B>>(
    host: &[HostUnits<K::Unit>],
    k: Ghost<K>,
    d: Ghost<Deployment>,
    p: usize,
    n: usize,
) -> (r: Result<(), OpenRefusal>)
    requires
        p < d@.plans.len() && n == d@.plans[p as int].units.len(),
        forall|i: int|
            #![trigger host@[i]]
            0 <= i < host@.len() ==> host_units_ok::<B, K>(host@[i], k@) && host@[i].deployment()
                == d@ && host@[i].plan() == p as nat,
    ensures
        r is Ok ==> hosts_idle(host@),
{
    let mut i: usize = 0;
    while i < host.len()
        invariant
            i <= host@.len(),
            forall|j: int, u: int, w: HostWork<K::Unit>|
                0 <= j < i && 0 <= u < n ==> !(#[trigger] host@[j].has(u, w)),
        decreases host@.len() - i,
    {
        let mut u: usize = 0;
        while u < n
            invariant
                i < host@.len() && u <= n,
                forall|j: int, v: int, w: HostWork<K::Unit>|
                    0 <= j < i && 0 <= v < n ==> !(#[trigger] host@[j].has(v, w)),
                forall|v: int, w: HostWork<K::Unit>|
                    0 <= v < u ==> !(#[trigger] host@[i as int].has(v, w)),
            decreases n - u,
        {
            if host[i].work(u).is_some() {
                return Err(OpenRefusal::CopyRunsHost { plan: p, unit: u });
            }
            u += 1;
        }
        i += 1;
    }
    proof {
        reveal(hosts_idle);
        assert forall|j: int, u: int, w: HostWork<K::Unit>| 0 <= j < host@.len() implies !(
        #[trigger] host@[j].has(u, w)) by {
            if host@[j].has(u, w) {
                assert(host_units_ok::<B, K>(host@[j], k@));
                reveal(host_units_ok);
                reveal(on_host);
                assert(on_host(d@, p as nat, u, host@[j].host()));
            }
        }
    }
    Ok(())
}

/// Checks that the host reads what plan `p` copies to it or, if `copies` is set, that the plan runs
/// nothing on a host and launches only copies (`check_readbacks`, `check_no_host_unit`,
/// `nothing_to_pair`). `host` holds its host units on every host, and the host kernel that opened
/// them.
fn check_readback_rules<B: Backend, K: HostKernel<B>>(
    d: &DeploymentData,
    p: usize,
    reads: &[PlanRead],
    events: &PlanEvents,
    host: (&[HostUnits<K::Unit>], Ghost<K>),
    copies: bool,
) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len(),
        forall|i: int|
            #![trigger host.0@[i]]
            0 <= i < host.0@.len() ==> host_units_ok::<B, K>(host.0@[i], host.1@)
                && host.0@[i].deployment() == d.den() && host.0@[i].plan() == p as nat,
    ensures
        r is Ok ==> readbacks_match_reads(copies, reads@, *events, host.0@) && reads_paired(
            *d,
            p as int,
            reads@,
            *events,
        ),
{
    check_readbacks(d, p, reads, events, copies)?;
    if copies {
        proof {
            reveal(DeploymentData::den);
            lemma_plan_den(d.plans@[p as int]);
        }
        check_no_host_unit::<B, K>(host.0, host.1, Ghost(d.den()), p, d.plans[p].units.len())?;
        if !nothing_to_pair(events.events.as_slice()) {
            return Err(OpenRefusal::CopyLaunches { plan: p });
        }
    }
    proof {
        reveal(readbacks_match_reads);
    }
    Ok(())
}

/// **The integer parameters of plan `p`'s records** (`open_params`), including the one by which a
/// record names the buffer part `buffer_part` of its request, or the unit in which it leaves a
/// value.
fn open_numbers(
    d: &DeploymentData,
    n: &KeyParts,
    p: usize,
    places: &InvocationPlaces,
    kind: InvocationKind,
    buffer_part: Option<u64>,
) -> (r: Result<Option<InvocationParams>, OpenRefusal>)
    requires
        p < d.plans@.len() && buffer_part_named(*d, buffer_part),
    ensures
        r matches Ok(x) ==> params_opened(d.plans@[p as int], *n, *places, kind, x)
            && buffer_part_opened(*d, x) && unit_opened(*d, p as int, kind, x),
{
    // A record that computes a value names the unit by the parameter that its plan's own facts use,
    // whatever the value is.
    let number = if matches!(kind, InvocationKind::TakesValue) {
        match unit_of(d, p) {
            Ok(u) => Some(u),
            Err(fact) => return Err(OpenRefusal::UnitOfValue { plan: p, fact }),
        }
    } else {
        buffer_part
    };
    let params = match open_params(&d.plans[p], n, places, kind, number) {
        Ok(x) => x,
        Err(why) => return Err(OpenRefusal::Params { plan: p, why }),
    };
    proof {
        if buffer_part is None && params is Some {
            lemma_buffer_part_unnamed(*d, params->0.names.buffer_part);
        }
        reveal(params_opened);
    }
    Ok(params)
}

/// The kind of the values that plan `p` makes (`kind_made`). A plan that is for values must not
/// keep outputs for the next record (`keeps`), since it gives none.
fn open_makes(d: &DeploymentData, p: usize, kind: InvocationKind, keeps: bool) -> (r: Result<
    Option<u64>,
    OpenRefusal,
>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Ok(m) ==> makes_opened(*d, p as int, kind, m) && (kind is TakesValue ==> !keeps),
{
    if keeps && matches!(kind, InvocationKind::TakesValue) {
        return Err(OpenRefusal::ValuePlanKeepsOutputs { plan: p });
    }
    match kind_made(d, p, kind) {
        Ok(k) => Ok(k),
        Err(fact) => Err(OpenRefusal::ValueMade { plan: p, fact }),
    }
}

/// Checks that the names of plan `p`'s units read the words of the block, whose tables are at
/// `places` (`check_words`), unless the plan copies (`copies`). Only this function reads the facts
/// that `sealed_facts` gives for the whole deployment.
fn check_names<'a, L: SessionLibrary>(
    v: &VerifiedDeployment<'a, L>,
    p: usize,
    places: &InvocationPlaces,
    copies: bool,
    cs: &mut CopyChains,
) -> (r: Result<(), OpenRefusal>)
    requires
        old(cs).of(v.raw(), p as int),
        p < v.raw().plans@.len() && v.raw().den() == v.d() && readout_facts(v.raw())
            && closed_blocks_stored(v.raw()) && reads_filled(v.raw()),
    ensures
        final(cs).of(v.raw(), p as int),
        r is Ok ==> copies || names_words(v.raw(), p as int, *places),
{
    if copies {
        return Ok(());
    }
    v.sealed_facts();
    match check_words(v.data(), p, places, cs) {
        Ok(()) => Ok(()),
        Err(why) => Err(OpenRefusal::Words { plan: p, why }),
    }
}

/// **Plan `p`'s units as events**, with what each record's work list needs of their launches, and
/// the check that the runner orders them (`check_orders`). `reads`: the host's reads.
fn open_events(d: &DeploymentData, p: usize, reads: &[PlanRead]) -> (r: Result<
    (PlanEvents, Vec<Option<KeptLaunch>>),
    OpenRefusal,
>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Ok(x) ==> {
            &&& events_match(*d, p as int, reads@, x.0.events@) && pairs_ok(x.0.events@)
                && one_fill_owner(x.0.events@) && launches_kept(*d, p as int, x.0.events@, x.1@)
            &&& meet_cases(*d, p as int, reads@) && preds_share(*d, p as int) && reads@.len() <= 1
                && reads_have_own_hosts(*d, p as int, reads@)
        },
{
    let events = match events_of(d, p, reads) {
        Ok(e) => e,
        Err(why) => return Err(OpenRefusal::Events { plan: p, why }),
    };
    let launches = match keep_launches(d, p, &events) {
        Ok(l) => l,
        Err(event) => return Err(OpenRefusal::Launch { plan: p, event }),
    };
    check_orders(d, p, reads)?;
    Ok((events, launches))
}

/// **Where the tables of plan `p`'s records are**, in a block and on the GPUs: its places, with
/// outputs only if a record of kind `kind` gives some, the tables of the library's own stores, and
/// the check that its names read their words there. `cells`: the buffers of the library's own
/// stores. `cs`: what the plan's copies say.
fn open_tables<'a, L: SessionLibrary>(
    v: &VerifiedDeployment<'a, L>,
    p: usize,
    kind: InvocationKind,
    cells: &CellBuffers,
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (r: Result<InvocationPlaces, OpenRefusal>)
    requires
        old(cs).of(v.raw(), p as int),
        p < v.raw().plans@.len() && v.raw().den() == v.d() && readout_facts(v.raw())
            && closed_blocks_stored(v.raw()) && reads_filled(v.raw()),
        cells@ == <L::Kinds as PlacedList>::cells(v.raw(), v.keys().parts),
    ensures
        final(cs).of(v.raw(), p as int),
        r matches Ok(t) ==> {
            &&& places_opened(v.raw(), p as int, t) && exits_claimed::<L::Stores>(v.raw(), p as int)
                && t.gives == !(kind is TakesValue)
            &&& t.recurrent_states@ == <L::Kinds as PlacedList>::tables(
                v.raw(),
                v.keys().parts,
                p as int,
            ) && t.copies@ == <L::Kinds as PlacedList>::copies(v.raw(), v.keys().parts, p as int)
            &&& stores_opened(v.raw(), p as int, t) && t.copies@.len() == t.recurrent_states@.len()
            &&& kind is Copies || names_words(v.raw(), p as int, t)
        },
{
    let d = v.data();
    // A record that computes values gives no output.
    let gives = !matches!(kind, InvocationKind::TakesValue);
    let places = places_and_left::<L::Stores>(d, p, gives, cs, steps)?;
    let places = match open_stores(
        d,
        p,
        places,
        named_of::<L::Kinds>(d, &v.key_forms().parts, p, cells),
        v.key_forms().parts.token_count_param,
        cs,
        steps,
    ) {
        Ok(t) => t,
        Err((store, why)) => return Err(OpenRefusal::Store { plan: p, store, why }),
    };
    check_names(v, p, &places, matches!(kind, InvocationKind::Copies), cs)?;
    assert(places.copies@.len() == places.recurrent_states@.len()) by {
        reveal(stores_opened);
    }
    Ok(places)
}

/// **Checks what the pages require of plan `p`**: with the parameters `params`, its records read
/// pages if some plan does (`pool`) and they run steps of requests; it has cells only if some plan
/// reads pages; and none of its facts names a unit by number unless it copies. `n`: the names of
/// the parts of a key.
fn open_pages(
    d: &DeploymentData,
    Ghost(n): Ghost<KeyParts>,
    p: usize,
    places: &InvocationPlaces,
    kind: InvocationKind,
    pool: bool,
    params: &Option<InvocationParams>,
) -> (r: Result<(), OpenRefusal>)
    requires
        p < d.plans@.len() && places_opened(*d, p as int, *places) && places.gives == !(
        kind is TakesValue),
        pool == pool_read(*d) && proposals_apart(*d) && (kind is Proposes ==> proposes(
            *d,
            p as int,
        )),
        params_opened(d.plans@[p as int], n, *places, kind, *params),
    ensures
        r is Ok ==> pages_opened(*d, p as int, *params) && cells_in_pool(*d, *places) && (
        kind is Copies || names_no_number(*d, p as int)),
{
    if !check_pages(d, p, pool, params.is_some() && places.gives) {
        return Err(OpenRefusal::NoPages { plan: p });
    }
    check_page_facts(d, p, places, kind, pool)?;
    proof {
        reveal(params_opened);
    }
    Ok(())
}

/// `open_one`, asked of each plan, with all that it reads: what the start holds too is shared with
/// it, so a thread may ask.
struct PlansToOpen<'a, L: SessionLibrary, B: Backend, I, K: HostKernel<B>> {
    v: Arc<VerifiedDeployment<'a, L>>,
    k: Arc<K>,
    links: Arc<Links>,
    /// The load plan.
    load: usize,
    /// The parameter by which the facts of all plans name a request's buffer part.
    buffer_part: Option<u64>,
    /// Whether some plan reads pages.
    pool: bool,
    /// Whether the rule has a token whose number needs more than 16 bits.
    wide: bool,
    /// The codecs' formats.
    formats: Vec<FormatData>,
    /// The hosts.
    hosts: Vec<u64>,
    /// The buffers of the library's own stores.
    cells: CellBuffers,
    /// The backend, and the place of the kernel's operators in the library's list: types alone.
    #[allow(dead_code, reason = "ghost: it names two types")]
    of: Ghost<Option<(B, I)>>,
}

impl<
    'a,
    L: SessionLibrary,
    B: Backend,
    I,
    K: HostKernelIn<B, L::Ops, L::Codecs, I>,
> PerPartCheck for PlansToOpen<'a, L, B, I, K> {
    type Output = PlanOpened<K::Unit>;

    type Error = OpenRefusal;

    closed spec fn askable(&self) -> bool {
        let (v, d) = (*self.v, self.v.raw());
        &&& d.den() == v.d() && v.pe() == L::env(d) && readout_facts(d) && proposals_apart(d)
            && closed_blocks_stored(d) && reads_filled(d)
        &&& coral_plan_ir::plugin::library::formats_ok(L::env(d).codecs, self.formats@)
        &&& self.cells@ == <L::Kinds as PlacedList>::cells(d, v.keys().parts)
        &&& self.pool == pool_read(d) && buffer_part_named(d, self.buffer_part)
    }

    closed spec fn parts(&self) -> int {
        self.v.raw().plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: PlanOpened<K::Unit>) -> bool {
        &&& plan_opened::<L, B, K>(yes, *self.v, *self.k, self.links@, self.hosts@, p)
        &&& yes.spec_plan_invocation_kind() == opened_kind(
            self.v.raw(),
            p,
            p == self.load,
            yes.spec_one_request(),
        )
        &&& hosts_own(yes.spec_host_units()) && (yes.spec_plain_writer() matches Some(w)
            ==> w.tokens_exceed_16_bits == self.wide)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<PlanOpened<K::Unit>, OpenRefusal>) {
        let with = (self.load, &*self.links, self.buffer_part, self.pool, self.wide);
        open_one::<L, B, I, K>(
            &self.v,
            &self.k,
            p,
            with,
            (self.formats.as_slice(), self.hosts.as_slice(), &self.cells),
            steps,
        )
    }
}

/// What every plan's yes says, plan by plan.
proof fn lemma_all_opened<
    'a,
    L: SessionLibrary,
    B: Backend,
    I,
    K: HostKernelIn<B, L::Ops, L::Codecs, I>,
>(all: PlansToOpen<'a, L, B, I, K>, plans: Seq<PlanOpened<K::Unit>>)
    requires
        all_answered(all, plans),
        !copies_plan(all.v.raw(), all.load as int),
    ensures
        plans.len() == all.v.raw().plans@.len(),
        forall|p: int|
            0 <= p < plans.len() ==> #[trigger] plan_opened::<L, B, K>(
                plans[p],
                *all.v,
                *all.k,
                all.links@,
                all.hosts@,
                p,
            ),
        kinds_opened(plans, all.v.raw(), all.load as int),
        forall|p: int| 0 <= p < plans.len() ==> #[trigger] hosts_own(plans[p].spec_host_units()),
        forall|p: int|
            0 <= p < plans.len() ==> ((#[trigger] plans[p]).spec_plain_writer() matches Some(w)
                ==> w.tokens_exceed_16_bits == all.wide),
{
    reveal(all_answered);
    assert forall|p: int| 0 <= p < plans.len() implies #[trigger] plan_opened::<L, B, K>(
        plans[p],
        *all.v,
        *all.k,
        all.links@,
        all.hosts@,
        p,
    ) by {
        assert(all.answered(p, plans[p]));
    }
    assert forall|p: int| 0 <= p < plans.len() implies #[trigger] hosts_own(
        plans[p].spec_host_units(),
    ) by {
        assert(all.answered(p, plans[p]));
    }
    assert forall|p: int| 0 <= p < plans.len() implies ((
    #[trigger] plans[p]).spec_plain_writer() matches Some(w) ==> w.tokens_exceed_16_bits
        == all.wide) by {
        assert(all.answered(p, plans[p]));
    }
    reveal(kinds_opened);
    assert forall|p: int| 0 <= p < plans.len() implies (
    #[trigger] plans[p]).spec_plan_invocation_kind() == opened_kind(
        all.v.raw(),
        p,
        p == all.load,
        plans[p].spec_one_request(),
    ) by {
        assert(all.answered(p, plans[p]));
    }
}

/// **Opens the session's plans.** It checks the checkpoint files against their pins and the load
/// plan `load` (`check_startup`), the weights that an op limits (`check_weight_limits`), and the
/// client leaves of the rule `rule.0`, whose links are `rule.1`, against rows of the form `rule.2`
/// and the rule's own values (`check_leaf_lengths`; the session's invariant says that the rule is
/// the one it serves). Then it opens each plan (`open_one`), with host kernel `k` for its host
/// units; `hands` ask that of the plans. `Err` names the check and the plan.
pub fn open_plans<
    'a,
    F: CheckpointFormat,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend + 'a,
    I: 'a,
    K: HostKernelIn<B, L::Ops, L::Codecs, I>,
    H: CheckExecutor<'a>,
>(
    v: &Arc<VerifiedDeployment<'a, L>>,
    k: &Arc<K>,
    load: usize,
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
    rule: (&R, &Arc<Links>, &[u64]),
    hands: &H,
) -> (r: Result<OpenedPlans<K::Unit>, OpenRefusal>)
    requires
        rule.1@ == R::links(rule.0.words()),
    ensures
        r matches Ok(o) ==> plans_opened::<F, L, B, K>(
            o,
            **v,
            **k,
            load as int,
            (files@, pins@),
            (rule.1@, leaf_shapes::<L::Ops, R>(*rule.0, nats(rule.2@))),
        ) && o.units_own() && forall|q: int|
            0 <= q < o.spec_plans().len() ==> ((
            #[trigger] o.spec_plans()[q]).spec_plain_writer() matches Some(w) ==> (
            w.tokens_exceed_16_bits ==> has_wide_token::<L::Ops, R>(*rule.0))),
{
    let d = v.data();
    let m = v.model_data();
    v.rule_facts();
    proof {
        lemma_plan_rule_facts::<L>(v.raw(), v.keys());
    }
    let startup = match check_startup::<F, L::Codecs, H>(m, d, load, files, pins, hands) {
        Ok(o) => o,
        Err(e) => return Err(OpenRefusal::CheckpointLoad(e)),
    };
    v.sealed_facts();
    if let Err(e) = check_weight_limits::<F, L::Ops, L::Codecs>(
        m,
        d,
        files,
        &startup,
        Ghost((load as int, pins@)),
    ) {
        return Err(OpenRefusal::CheckpointLoad(OpenFault::Limit(e)));
    }
    if let Err(e) = check_leaf_lengths::<L::Ops, R>(d, rule.0, rule.1, rule.2) {
        return Err(OpenRefusal::ClientLeaf(e));
    }
    let fs = match L::formats(d) {
        Some(fs) => fs,
        None => return Err(OpenRefusal::Formats),
    };
    let hosts = host_rows(d);
    let pool = reads_pool(d);
    let buffer_part = match buffer_part_param_of(d) {
        Ok(s) => s,
        Err((plan, fact)) => return Err(OpenRefusal::BufferPart { plan, fact }),
    };
    proof {
        reveal(CheckedLoadPlan::checked);
    }
    check_buffer_parts(d, load, buffer_part)?;
    // What the load uploads and what a copy of a page writes are apart (`homes::copied`), so one
    // plan cannot do both.
    if names_batched_requests_x(&d.plans[load]) {
        return Err(OpenRefusal::LoadCopies);
    }
    assert(!copies_plan(*d, load as int));
    let wide = check_has_wide_token::<L::Ops, R>(rule.0);
    let cells = cells_of_stores::<L::Kinds>(d, &v.key_forms().parts);
    let question = PlansToOpen::<'a, L, B, I, K> {
        v: Arc::clone(v),
        k: Arc::clone(k),
        links: Arc::clone(rule.1),
        load,
        buffer_part,
        pool,
        wide,
        formats: fs,
        hosts: slice_to_vec(hosts.as_slice()),
        cells,
        of: Ghost(None),
    };
    let ghost asked = question;
    let plans = hands.every(question, d.plans.len(), &mut 0)?;
    proof {
        lemma_all_opened(asked, plans@);
        // What the plans were asked by is what the caller gave: named here, as the lemma has them
        // under its quantifiers alone.
        assert(asked.links@ == rule.1@ && asked.hosts@ == hosts@);
        assert(*asked.v == **v && *asked.k == **k);
    }
    let mut kinds: Vec<InvocationKind> = Vec::new();
    let mut answers = false;
    let mut p: usize = 0;
    while p < plans.len()
        decreases plans@.len() - p,
    {
        answers = answers || plans[p].output.is_some();
        kinds.push(plans[p].plan_invocation_kind());
        p += 1;
    }
    if !answers {
        return Err(OpenRefusal::NoOutput);
    }
    let mut copy_stream = check_copy_stream_eligible(d, plans.as_slice(), kinds.as_slice());
    if copy_stream.is_ok() && !check_apart::<L::Kinds>(d, &mut 0) {
        copy_stream = Err(CopyStreamRefusal::Places);
    }
    if copy_stream.is_ok() && !check_states_all::<L::Kinds, K::Unit>(d, plans.as_slice(), &mut 0) {
        copy_stream = Err(CopyStreamRefusal::States);
    }
    let o = OpenedPlans {
        checked_checkpoint: startup,
        hosts,
        plans,
        copy_stream,
        host_rows: pending(),
    };
    proof {
        reveal(plans_opened);
        reveal(OpenedPlans::units_own);
    }
    Ok(o)
}

} // verus!

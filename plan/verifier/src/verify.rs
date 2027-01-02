//! The verified plan verifier checks execution plans proposed by an untrusted planner.
//! `verify_plan` runs the static checks. `verify_deployment` also checks kernel contract origins.
//! Both return the first refusal. Only these entry points construct their respective certificates,
//! and a `VerifiedPlan` alone cannot be promoted to a `VerifiedDeployment`.
use coral_plan_devices::aligned::check_aligned;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::aligned::frames_aligned;
use coral_plan_ir::bounds::check_input_bounds;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_devices::capture::check_capture;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::capture::captured_ok;
use coral_plan_devices::copy::check_copies;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
use coral_graph_verifier::certificate::check_admissible;
use crate::conflicts_ordered::check_conflicts;
use crate::joints_ordered::check_joints_ordered;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{buffer_writers_ordered, joints_ordered};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_devices::comms_whole::check_comms_whole;
use coral_plan_devices::devices::check_devices;
use coral_plan_devices::joints_plain::check_joints_plain;
use coral_plan_devices::host_reads::check_host_reads;
use coral_plan_devices::host_static::check_host_static;
use coral_plan_devices::host_static::uses::check_host_uses;
use coral_plan_devices::host_static::uses::one_writer::check_host_one_writer;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::uses::one_writer::{host_buffer_one_writer, host_buffers_apart};
use coral_plan_devices::host_static::writes_fixed::check_host_writes_fixed;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::writes_fixed::host_writes_fixed;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::host_facts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{host_buffers_have_one_use, inboxes_off_drivers};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_reads_ok;
use coral_plan_analysis::event_tiles::{list_events, EventTiles};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_plan_dataflow::filled_first::check_reads_filled;
pub use coral_plan_dataflow::filled_first::{not_waited, nothing_filled};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::filled_first::reads_filled;
use coral_plan_analysis::hb::check_order_rule;
use coral_plan_devices::host_one::check_host_launch_once;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_units_launch_once;
use crate::formats::check_formats;
use coral_plan_dataflow::reach_int::check_reaching_int;
use coral_plan_analysis::reach_sound::check_reaching_src;
use coral_plan_devices::host_static::meet::check_host_copies_meet;
use coral_plan_dataflow::values::check_values;
use crate::int_carry::check_entries_carried;
use coral_plan_analysis::int_params::check_entry_params_fixed;
use coral_plan_dataflow::entry_kinds::check_entry_kinds;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::entry_kinds::entry_kinds_known;
use coral_plan_dataflow::closed_block_reads::check_closed_blocks;
use coral_plan_dataflow::copied_facts::check_copied_lists;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::copied_facts::copied_lists_kept;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::closed_block_reads::closed_blocks_stored;
use coral_plan_dataflow::kept_cells_check::check_kept_cells;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_kind::kept_cells;
use coral_plan_dataflow::kept_named::check_kept_named;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::kept_placed;
use coral_plan_dataflow::kept_stated::check_kept_stated;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::kept_stated;
use coral_plan_dataflow::kept_picks::check_kept_picks;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::picks_followed;
use coral_plan_dataflow::kept_buffer_parts::check_kept_buffer_parts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_buffer_parts::buffer_parts_followed;
use coral_plan_dataflow::kept_whole::check_kept_whole;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_whole::{lasting_fits, lasting_stated};
use coral_plan_dataflow::param_parts::check_param_parts;
use coral_plan_dataflow::proposals::{check_proposals, proposing_x};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::{proposals_apart, proposing};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::param_parts::parts_kept;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_facts_at_exits, entry_params_fixed};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::own_name::lemma_links_ready;
use coral_plan_units::static_bindings::check_static_bindings;
use crate::more_asked::AskedOfUnits;
use coral_plan_units::value_cells::check_value_cells;
#[cfg(verus_keep_ghost)]
use coral_plan_units::value_cells::value_cells_apart;
#[cfg(verus_keep_ghost)]
use coral_plan_units::static_bindings::{lemma_unit_form, units_alone_ok};
use crate::accesses_in_frame::*;
use coral_plan_analysis::contract_check::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{PlanIx, UnitIx};
#[cfg(verus_keep_ghost)]
use coral_plan_units::bind_graph::graph_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::unit_keys_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_plans::{key_forms_ok, lemma_unit_keys};
use coral_plan_units::key_plans::{check_key_forms, KeyForms};
use coral_plan_devices::launch_args::*;
use coral_graph_verifier::lens::{check_exact_lens, check_pad_slices};
#[cfg(verus_keep_ghost)]
use crate::join::{lemma_laws_match, lemma_plans_have_contracts, lemma_units_wf};
#[cfg(verus_keep_ghost)]
use coral_graph_verifier::lens::{lemma_exact_lens_ok, lemma_pad_slices_ok};
use coral_plan_ir::model::*;
use crate::only_upload::check_staged_tables;
#[cfg(verus_keep_ghost)]
use crate::only_upload::tables_steady;
use coral_plan_dataflow::kept_cache_writes::check_cache_writes;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::cache_writes_at_slots;
use coral_plan_devices::outputs::check_outputs;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::outputs::outputs_in_writes;
use coral_plan_devices::post_launch::check_posts;
pub use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_devices::declared::DeclarationCheck;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::declared::all_declared;
use coral_plan_units::model_match::check_model;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::library::FormatData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::{decode_ok, env_of, formats_ok, ops_ok};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_verifier::lens::exact_lens_data;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_dataflow::stores::StoreList;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::stores::kept_in_every_library;
use coral_plan_ir::each_part::{CheckExecutor, Sequential};
use coral_plan_ir::refusal::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{exact_lens_ok, pad_slices_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepGraph;
use core::marker::PhantomData;
use std::sync::Arc;
use vstd::prelude::*;

verus! {

/// What every verified result holds of its deployment and policy environment: the startup data
/// check, the libraries' soundness, and the length facts.
// verus-lint: allow(no-new-open-spec): the facts a verified result carries, which callers read as stated
pub open spec fn verified(d: Deployment, pe: SemanticsEnv) -> bool {
    &&& seal_data(d, pe)
    &&& policy_env_ok(pe)
    &&& shape_ok(d, pe)
}

/// The length facts the serving theorems need, `lens_ok`, and that the graph pads nothing (rule
/// PadSlices).
// verus-lint: allow(no-new-open-spec): part of what a verified result carries, which callers read as stated
pub open spec fn shape_ok(d: Deployment, pe: SemanticsEnv) -> bool {
    &&& lens_ok(d, pe)
    &&& d.reference_graph.padding.pad is None
}

/// The two startup premises of the existence lemma, `exact_lens_ok` and `pad_slices_ok`, for every
/// step graph a run builds (rules ExactLens and PadSlices). Opaque: a caller reveals it where it
/// needs the two foralls.
// verus-lint: allow(no-new-open-spec): part of what a verified result carries, which callers read as stated
#[verifier::opaque]
pub open spec fn lens_ok(d: Deployment, pe: SemanticsEnv) -> bool {
    &&& forall|step_graph: StepGraph| #[trigger]
        exact_lens_ok(pe.policy, d.reference_graph, step_graph)
    &&& forall|step_graph: StepGraph| #[trigger]
        pad_slices_ok(pe.policy, d.reference_graph, d.cert, step_graph)
}

/// What the library check and the plan checks prove of the data beside `verified`, as facts a
/// caller keeps: every decode row's links and words (`decode_ok`, with `output_kept`), that every
/// op spec names a linked op of the graph's kind (`ops_ok`), distinct op ids, the policy
/// environment from the linked lists, copies, and capture.
// verus-lint: allow(no-new-open-spec): part of what a verified result carries, which callers read as stated
pub open spec fn library_facts<L: ServedLibrary>(d: DeploymentData) -> bool {
    &&& decode_ok::<L::Ops, L::Decodes>(d) && ops_ok::<L::Ops>(d) && ids_distinct::<L::Ops>()
        && L::env(d) == env_of::<L::Ops, L::Codecs>(d)
    &&& copies_ok(d)
    &&& captured_ok(d)
}

/// What the plan checks prove of the data that reading a step's output needs: the index bounds,
/// every write inside the buffer its view names (`contracts_safe`), the host reads
/// (`host_reads_ok`), the static facts about host memory that the ownership proof reads
/// (`host_facts`), and the one use of each host buffer, which the engine's order of host waits
/// reads (`host_buffers_have_one_use`, `inboxes_off_drivers`), the one writer of each host byte in
/// a plan (`host_buffer_one_writer`) with no byte in two host buffers of a plan
/// (`host_buffers_apart`), the same write bytes at every memory for every writer of a host buffer
/// (`host_writes_fixed`), every device buffer at a multiple of 256 in its allocation
/// (`frames_aligned`), and one launch in every event that states an integer fact at its end
/// (`exit_facts_single_launch`) and in every event of a unit with work on a host
/// (`host_units_launch_once`). And the cells of every value lie apart (`value_cells_apart`): no
/// contract asks one byte to be of a code and of a scale.
// verus-lint: allow(no-new-open-spec): part of what a verified result carries, which callers read as stated
pub open spec fn readout_facts(d: DeploymentData) -> bool {
    &&& input_bounds_ok(d)
    &&& contracts_safe(d.den()) && frames_aligned(d.den()) && exit_facts_single_launch(d.den())
        && host_units_launch_once(d.den()) && host_writes_fixed(d.den()) && value_cells_apart(d)
    &&& host_reads_ok(d, proposing(d)) && host_facts(d.den()) && host_buffers_have_one_use(d.den())
        && inboxes_off_drivers(d.den()) && host_buffer_one_writer(d.den()) && host_buffers_apart(
        d.den(),
    )
}

/// **What the plan checks prove of the data beside `verified`**, with `keys` the forms of the
/// plans' keys. `lemma_plan_rule_facts` opens it. Every decode row's place fits the graph, its
/// words fit the deployment and its output node is kept (`decode_ok`); no two ops share an id;
/// every peer launch is a copy; a captured plan's launches read only its fixed parameters; the
/// index bounds; every write inside the buffer its view names; the host reads (`library_facts`,
/// `readout_facts`); every integer entry fact of every plan is an exit fact of every plan
/// (`entry_facts_at_exits`), and every parameter such a fact names is one value alike in every plan
/// (`entry_params_fixed`); every plan has the buffers of every value that some plan's entry says is
/// kept, and states it in the same cells or leaves them alone (`kept_stated`); and a value that a
/// page table finds is found and named by request and position, and every plan that reads such
/// values states it (`kept_placed`). A kept value in the part of a buffer that a parameter names is
/// written in that part only (`parts_kept`), and passed on by every plan, whole and under the names
/// a later record reads it by (`buffer_parts_followed`). An output kept in place, which the next
/// record's steps read on the device, is left there by every plan that computes it
/// (`picks_followed`). A value of the load step that says the same in every record is stated whole
/// by every plan that states it, box, guards and name (`lasting_stated`), and lies inside its
/// buffers (`lasting_fits`). For the other values the session owes how each fact names the step.
/// Every stored entry fact is a request's word of the record's own steps, a value of the load step,
/// or one that a kind of the library's list keeps between records, and of no two kinds of the list
/// (`entry_kinds_known`). Whether a session has a source for each of these kinds is verified
/// startup's question. Each kind of the list has what it asks of the plans (`StoreList::all_kept`).
/// Every event of every plan stores into a kept cache only at the rows its own slots name
/// (`cache_writes_at_slots`). And every plan keeps each paged value that an entry fact reads cell
/// by cell: it leaves whole cells, says which, and the values of one buffer lie apart
/// (`kept_cells`). Of a read that takes one kept row for each closed block, the older rows are
/// those of an entry fact, and an earlier unit, which the plan names, stores the ones that the
/// record closes, with no other write between (`closed_blocks_stored`). Two events of a plan that
/// share a buffer one of them stores into have an order in the plan (`buffer_writers_ordered`).
/// Each output of every contract that a plan uses lies in what the contract's events may write
/// (`outputs_in_writes`). Two events that launch more than once each and share a device have an
/// order in the plan (`joints_ordered`). A plan whose calls only propose stores into no allocation
/// that holds what a plan finds at its start (`proposals_apart`). And every list of whole numbers
/// that a call over several devices copies keeps the range that its maker left
/// (`copied_lists_kept`). Each launch of every unit that is no work of the host's own finds
/// something only in buffers that it, a launch before it or the plan's entry filled
/// (`reads_filled`).
pub closed spec fn plan_rule_facts<L: ServedLibrary>(d: DeploymentData, keys: KeyForms) -> bool {
    &&& library_facts::<L>(d)
    &&& readout_facts(d)
    &&& entry_facts_at_exits(d.den())
    &&& entry_params_fixed(d.den())
    &&& kept_stated(d)
    &&& entry_kinds_known::<L::Stores>(d)
    &&& <L::Stores as StoreList>::all_kept(d, keys.parts)
    &&& kept_placed(d)
    &&& parts_kept(d)
    &&& buffer_writers_ordered(d.den())
    &&& joints_ordered(d.den())
    &&& outputs_in_writes(d.den())
    &&& buffer_parts_followed(d, keys.parts)
    &&& picks_followed(d, keys.parts)
    &&& lasting_stated(d) && lasting_fits(d)
    &&& proposals_apart(d)
    &&& cache_writes_at_slots(d) && kept_cells(d) && closed_blocks_stored(d)
    &&& copied_lists_kept(L::env(d).codecs, d)
    &&& reads_filled(d)
}

/// What `plan_rule_facts` says, fact by fact: for a proof about an accepted deployment, after
/// `VerifiedDeployment::rule_facts`.
pub proof fn lemma_plan_rule_facts<L: ServedLibrary>(d: DeploymentData, keys: KeyForms)
    requires
        plan_rule_facts::<L>(d, keys),
    ensures
        library_facts::<L>(d),
        readout_facts(d),
        entry_facts_at_exits(d.den()),
        entry_params_fixed(d.den()),
        kept_stated(d),
        entry_kinds_known::<L::Stores>(d),
        <L::Stores as StoreList>::all_kept(d, keys.parts),
        kept_placed(d),
        parts_kept(d),
        buffer_writers_ordered(d.den()),
        joints_ordered(d.den()),
        outputs_in_writes(d.den()),
        buffer_parts_followed(d, keys.parts),
        picks_followed(d, keys.parts),
        lasting_stated(d) && lasting_fits(d),
        proposals_apart(d),
        cache_writes_at_slots(d) && kept_cells(d) && closed_blocks_stored(d),
        copied_lists_kept(L::env(d).codecs, d),
        reads_filled(d),
{
}

/// What the plan checks prove of the data that naming a record's values needs: every key of every
/// unit is of a known form, with the parameters and edges in `keys` (`key_forms_ok`), every table
/// that a name reads is written by one event only, or by none (`tables_steady`; a count of closed
/// blocks is no such table, since the unit's own facts fix it), and every unit has its contract's
/// form, follows the graph's edges and counts its members (`units_alone_ok`). `lemma_unit_checked`
/// opens it for one unit.
// verus-lint: allow(no-new-open-spec): part of what a verified result carries, which callers read as stated
pub open spec fn name_facts(d: DeploymentData, keys: KeyForms) -> bool {
    key_forms_ok(d.den(), keys) && tables_steady(d) && units_alone_ok(d.den())
}

/// **What the plan verifier found of one unit alone**: its binding's form, its operands against the
/// graph, and its keys.
pub proof fn lemma_unit_checked(d: DeploymentData, keys: KeyForms, q: nat, u: int)
    requires
        name_facts(d, keys),
        q < d.den().plans.len(),
        0 <= u < d.den().plans[q as int].units.len(),
    ensures
        coral_plan_units::bindings::shape_ok(
            contract_of(d.den(), q, u),
            plan_unit(d.den(), q, u).binding,
        ),
        graph_ok(
            optimized_graph(d.den()).nodes,
            optimized_graph(d.den()).kinds,
            contract_of(d.den(), q, u),
            plan_unit(d.den(), q, u).binding,
        ),
        unit_keys_ok(
            optimized_graph(d.den()).nodes,
            keys.parts,
            contract_of(d.den(), q, u),
            plan_unit(d.den(), q, u).binding,
        ),
{
    lemma_unit_form(d.den(), q, u);
    lemma_unit_keys(d.den(), keys, q, u);
}

/// Plan data that passed every static check. It borrows the data for `'a`.
///
/// Code outside this crate cannot put other data under a check that passed. The first of these two
/// compiles, the second does not:
///
/// ```
/// use coral_plan_ir::data::DeploymentData;
/// use coral_plan_dataflow::served_library::ServedLibrary;
/// use coral_plan_verifier::verify::VerifiedPlan;
/// fn swap<'a, L: ServedLibrary>(v: VerifiedPlan<'a, L>, d: &'a DeploymentData) -> VerifiedPlan<'a, L> {
///     let _ = d;
///     v
/// }
/// ```
///
/// ```compile_fail,E0616
/// use coral_plan_ir::data::DeploymentData;
/// use coral_plan_dataflow::served_library::ServedLibrary;
/// use coral_plan_verifier::verify::VerifiedPlan;
/// fn swap<'a, L: ServedLibrary>(mut v: VerifiedPlan<'a, L>, d: &'a DeploymentData) -> VerifiedPlan<'a, L> {
///     v.data = d;
///     v
/// }
/// ```
pub struct VerifiedPlan<'a, L: ServedLibrary> {
    d: Ghost<Deployment>,
    pe: Ghost<SemanticsEnv>,
    data: &'a DeploymentData,
    model: &'a ModelData,
    keys: KeyForms,
    events: Arc<Vec<EventTiles>>,
    lib: PhantomData<L>,
}

impl<'a, L: ServedLibrary> VerifiedPlan<'a, L> {
    /// Nothing builds one that does not hold (an exec holder reads it with `use_type_invariant`).
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& verified(self.d@, self.pe@)
        &&& self.d@ == self.data.den()
        &&& model_matches(*self.model, *self.data)
        &&& self.pe@ == L::env(*self.data)
        &&& plan_rule_facts::<L>(*self.data, self.keys)
        &&& name_facts(*self.data, self.keys)
        &&& plans_listed(*self.data, self.events@)
    }

    /// The plan data that was checked: what an engine reads to run the plan.
    pub fn data(&self) -> (r: &'a DeploymentData)
        ensures
            *r == self.raw(),
            r.den() == self.d(),
    {
        proof {
            use_type_invariant(self);
        }
        self.data
    }

    /// The checked data itself, every field included (`den` leaves some out; see
    /// `DeploymentData::den`).
    pub closed spec fn raw(&self) -> DeploymentData {
        *self.data
    }

    /// The model it was checked against: the reference graph and the weight sources the loader
    /// reads.
    pub fn model_data(&self) -> (r: &'a ModelData)
        ensures
            *r == self.model(),
            model_matches(self.model(), self.raw()),
    {
        proof {
            use_type_invariant(self);
        }
        self.model
    }

    /// The model it was checked against.
    pub closed spec fn model(&self) -> ModelData {
        *self.model
    }

    /// The forms of the plans' keys: the count parameters and edges, and which uses of a key each
    /// stage serves. An engine compares them with its own rule's before it opens.
    pub fn key_forms(&self) -> (r: &KeyForms)
        ensures
            *r == self.keys(),
            name_facts(self.raw(), self.keys()),
    {
        proof {
            use_type_invariant(self);
        }
        &self.keys
    }

    /// The forms of the plans' keys.
    pub closed spec fn keys(&self) -> KeyForms {
        self.keys
    }

    /// The memory tiles that each event of each plan touches, as the checks listed them. An engine
    /// that asks who writes a buffer reads them here.
    pub fn events(&self) -> (r: &[EventTiles])
        ensures
            plans_listed(self.raw(), r@),
    {
        proof {
            use_type_invariant(self);
        }
        self.events.as_slice()
    }

    /// The deployment the checked data denotes.
    pub closed spec fn d(&self) -> Deployment {
        self.d@
    }

    /// The policy environment it was checked against.
    pub closed spec fn pe(&self) -> SemanticsEnv {
        self.pe@
    }

    /// Brings what every sealed result satisfies into the caller's proof (no runtime effect): the
    /// accessors are closed and the invariant private, so this is how an engine's proofs read the
    /// seal and the length facts.
    pub fn sealed_facts(&self)
        ensures
            verified(self.d(), self.pe()),
    {
        proof {
            use_type_invariant(self);
        }
    }

    /// Brings what the checks proved about the checked data into the caller's proof (no runtime
    /// effect): `plan_rule_facts`, which `lemma_plan_rule_facts` opens, and that the policy
    /// environment is the library's.
    pub fn rule_facts(&self)
        ensures
            plan_rule_facts::<L>(self.raw(), self.keys()),
            self.pe() == L::env(self.raw()),
    {
        proof {
            use_type_invariant(self);
        }
    }
}

/// A deployment the plan verifier accepted: a plan that passed every static check, of which each
/// unit runs copies and work of a host alone, or an instance of a declared kernel (`all_declared`).
/// The only value an engine may serve from. Only `verify_deployment` makes one.
///
/// Code outside this crate cannot put another plan under a list check that passed, not even a
/// checked one. The first of these two compiles, the second does not:
///
/// ```
/// use coral_plan_dataflow::served_library::ServedLibrary;
/// use coral_plan_verifier::verify::{VerifiedDeployment, VerifiedPlan};
/// fn swap<'a, L: ServedLibrary>(v: VerifiedDeployment<'a, L>, p: VerifiedPlan<'a, L>) -> VerifiedDeployment<'a, L> {
///     let _ = p;
///     v
/// }
/// ```
///
/// ```compile_fail,E0616
/// use coral_plan_dataflow::served_library::ServedLibrary;
/// use coral_plan_verifier::verify::{VerifiedDeployment, VerifiedPlan};
/// fn swap<'a, L: ServedLibrary>(mut v: VerifiedDeployment<'a, L>, p: VerifiedPlan<'a, L>) -> VerifiedDeployment<'a, L> {
///     v.plan = p;
///     v
/// }
/// ```
///
/// Nor can it offer a session a plan that was held against no list: a session opens on a
/// `VerifiedDeployment` by value, as `open` does here. The first of these two compiles, the second
/// does not:
///
/// ```
/// use coral_plan_dataflow::served_library::ServedLibrary;
/// use coral_plan_verifier::verify::VerifiedDeployment;
/// fn open<'a, L: ServedLibrary>(_: VerifiedDeployment<'a, L>) {}
/// fn offer<'a, L: ServedLibrary>(v: VerifiedDeployment<'a, L>) {
///     open(v)
/// }
/// ```
///
/// ```compile_fail,E0308
/// use coral_plan_dataflow::served_library::ServedLibrary;
/// use coral_plan_verifier::verify::{VerifiedDeployment, VerifiedPlan};
/// fn open<'a, L: ServedLibrary>(_: VerifiedDeployment<'a, L>) {}
/// fn offer<'a, L: ServedLibrary>(v: VerifiedPlan<'a, L>) {
///     open(v)
/// }
/// ```
pub struct VerifiedDeployment<'a, L: ServedLibrary> {
    plan: VerifiedPlan<'a, L>,
}

impl<'a, L: ServedLibrary> VerifiedDeployment<'a, L> {
    /// What it adds to the plan it holds, whose own invariant says the rest.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        all_declared::<L>(self.plan.raw())
    }

    /// Brings into the caller's proof (no runtime effect) that every unit is host-built work, a
    /// checked copy, or an instance of a declaration of the library's own kernels
    /// (`declared::all_declared`).
    pub fn declared_facts(&self)
        ensures
            all_declared::<L>(self.raw()),
    {
        proof {
            use_type_invariant(self);
        }
    }

    /// The memory tiles that each event of each plan touches ([`VerifiedPlan::events`]).
    pub fn events(&self) -> (r: &[EventTiles])
        ensures
            plans_listed(self.raw(), r@),
    {
        self.plan.events()
    }

    /// The plan data that was checked: what an engine reads to run the plan.
    pub fn data(&self) -> (r: &'a DeploymentData)
        ensures
            *r == self.raw(),
            r.den() == self.d(),
    {
        self.plan.data()
    }

    /// The checked data itself, every field included (`den` leaves some out; see
    /// `DeploymentData::den`).
    pub closed spec fn raw(&self) -> DeploymentData {
        self.plan.raw()
    }

    /// The model it was checked against: the reference graph and the weight sources the loader
    /// reads.
    pub fn model_data(&self) -> (r: &'a ModelData)
        ensures
            *r == self.model(),
            model_matches(self.model(), self.raw()),
    {
        self.plan.model_data()
    }

    /// The model it was checked against.
    pub closed spec fn model(&self) -> ModelData {
        self.plan.model()
    }

    /// The forms of the plans' keys: the count parameters and edges, and which uses of a key each
    /// stage serves. An engine compares them with its own rule's before it opens.
    pub fn key_forms(&self) -> (r: &KeyForms)
        ensures
            *r == self.keys(),
            name_facts(self.raw(), self.keys()),
    {
        self.plan.key_forms()
    }

    /// The forms of the plans' keys.
    pub closed spec fn keys(&self) -> KeyForms {
        self.plan.keys()
    }

    /// The deployment.
    pub closed spec fn d(&self) -> Deployment {
        self.plan.d()
    }

    /// Its policy environment.
    pub closed spec fn pe(&self) -> SemanticsEnv {
        self.plan.pe()
    }

    /// Brings what every sealed result satisfies into the caller's proof (no runtime effect): the
    /// accessors are closed and the invariant private, so this is how an engine's proofs read the
    /// seal and the length facts.
    pub fn sealed_facts(&self)
        ensures
            verified(self.d(), self.pe()),
    {
        self.plan.sealed_facts()
    }

    /// Brings what the checks proved about the checked data into the caller's proof (no runtime
    /// effect): `plan_rule_facts`, which `lemma_plan_rule_facts` opens, and that the policy
    /// environment is the library's.
    pub fn rule_facts(&self)
        ensures
            plan_rule_facts::<L>(self.raw(), self.keys()),
            self.pe() == L::env(self.raw()),
    {
        self.plan.rule_facts()
    }
}

/// One contract of a plan checked alone: well formed, words defined, and under its `int_pre` every
/// access stays inside the unit's own buffers. It says nothing about order, conflicts or values,
/// and no function turns it into a `VerifiedPlan` or a `VerifiedDeployment`: a tool that asks one
/// contract by itself gates on it. The contract facts join its type invariant with the check. It
/// borrows the plan data for `'a`.
///
/// Code outside this crate cannot put other data under a check that passed. The first of these two
/// compiles, the second does not:
///
/// ```
/// use coral_plan_ir::data::DeploymentData;
/// use coral_plan_verifier::verify::VerifiedContract;
/// fn swap<'a>(v: VerifiedContract<'a>, d: &'a DeploymentData) -> VerifiedContract<'a> {
///     let _ = d;
///     v
/// }
/// ```
///
/// ```compile_fail,E0616
/// use coral_plan_ir::data::DeploymentData;
/// use coral_plan_verifier::verify::VerifiedContract;
/// fn swap<'a>(mut v: VerifiedContract<'a>, d: &'a DeploymentData) -> VerifiedContract<'a> {
///     v.data = d;
///     v
/// }
/// ```
pub struct VerifiedContract<'a> {
    d: Ghost<Deployment>,
    plan: Ghost<nat>,
    unit: Ghost<nat>,
    data: &'a DeploymentData,
}

impl<'a> VerifiedContract<'a> {
    /// The checked data is the data the result names, and its contract passed the check.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& self.d@ == self.data.den()
        &&& contract_checked(*self.data, self.plan@, self.unit@)
    }

    /// The plan data that was checked, for a tool that launches it.
    ///
    /// The check assumes each event's integer facts (`EventData::int_pre`). Whoever launches the
    /// kernel must first evaluate them on the real tables and find every one true; the check does
    /// not notice a fact that no memory satisfies.
    pub fn data(&self) -> (r: &'a DeploymentData)
        ensures
            *r == self.raw(),
            r.den() == self.d(),
            contract_checked(self.raw(), self.plan(), self.unit()),
    {
        proof {
            use_type_invariant(self);
        }
        self.data
    }

    /// The checked data itself, every field included.
    pub closed spec fn raw(&self) -> DeploymentData {
        *self.data
    }

    /// The deployment the checked data denotes.
    pub closed spec fn d(&self) -> Deployment {
        self.d@
    }

    /// The plan of the checked unit.
    pub closed spec fn plan(&self) -> nat {
        self.plan@
    }

    /// The checked unit.
    pub closed spec fn unit(&self) -> nat {
        self.unit@
    }
}

/// What a passing `verify_contract` says of unit `unit` of plan `plan`: its views are defined and
/// every access stays inside the buffer it names, under the contract's integer facts; and its
/// launch arguments and the buffers it touches match both ways. `lemma_contract_checked` opens it.
pub closed spec fn contract_checked(d: DeploymentData, plan: nat, unit: nat) -> bool {
    contract_safe(d.den(), plan, unit) && unit_args_ok(d, plan, unit)
}

/// A checked contract is safe (`contract_check::contract_safe`), and its launch arguments are
/// accounted for (`launch_args::unit_args_ok`).
pub proof fn lemma_contract_checked(d: DeploymentData, plan: nat, unit: nat)
    requires
        contract_checked(d, plan, unit),
    ensures
        contract_safe(d.den(), plan, unit),
        unit_args_ok(d, plan, unit),
{
}

/// **One contract of a plan, checked alone.**
pub fn verify_contract<'a>(d: &'a DeploymentData, plan: PlanIx, unit: UnitIx) -> (r: Result<
    VerifiedContract<'a>,
    Refusal,
>)
    ensures
        r matches Ok(c) ==> c.raw() == *d && c.d() == d.den() && c.plan() == plan.0 && c.unit()
            == unit.0 && contract_checked(*d, plan.0 as nat, unit.0 as nat),
{
    let mut steps: u64 = 0;
    check_contract(d, plan, unit, &mut steps)?;
    check_unit_args(d, plan, unit, &mut steps)?;
    Ok(
        VerifiedContract {
            d: Ghost(d.den()),
            plan: Ghost(plan.0 as nat),
            unit: Ghost(unit.0 as nat),
            data: d,
        },
    )
}

/// Checks the execution plan in `d`, including the rewrite certificate for its optimized graph.
/// The reference model graph comes from the target's `ModelSpec` through `model`, independently of
/// the untrusted planner. Runs every static check in a fixed order and returns the first refusal.
/// Success proves `verified(d, pe)` from the checks' postconditions. The library check establishes
/// `decode_ok` through `links_ok` and `matches_at`, tying decode rows and their tokens to the graph
/// and deployment. `ids_distinct` makes each operator ID identify a unique entry.
///
/// It does not look at whose kernels the units run: an engine asks [`verify_deployment`]. The
/// result borrows `model` and `d`. The plans are asked one behind the other: [`verify_plan_by`]
/// takes who asks.
pub fn verify_plan<'a, L: ServedLibrary>(model: &'a ModelData, d: &'a DeploymentData) -> (r: Result<
    VerifiedPlan<'a, L>,
    Refusal,
>)
    ensures
        r matches Ok(p) ==> plan_accepted(*model, *d, p),
{
    verify_plan_by::<L, Sequential>(model, d, &Sequential)
}

/// What a passed [`verify_plan`] says of its data.
// verus-lint: allow(no-new-open-spec): the ensures of two functions that say the same, which every caller reads
pub open spec fn plan_accepted<L: ServedLibrary>(
    model: ModelData,
    d: DeploymentData,
    p: VerifiedPlan<'_, L>,
) -> bool {
    p.raw() == d && p.d() == d.den() && p.model() == model && model_matches(model, p.raw())
        && p.pe() == L::env(d) && verified(p.d(), p.pe()) && plan_rule_facts::<L>(d, p.keys())
        && name_facts(d, p.keys())
}

/// [`verify_plan`], where `hands` ask the long questions of the plans: one plan behind the other,
/// or side by side on threads. The checks stay one behind the other, and of each the refusal of the
/// first plan is taken, so the answer does not depend on `hands`.
pub fn verify_plan_by<'a, L: ServedLibrary, H: CheckExecutor<'a>>(
    model: &'a ModelData,
    d: &'a DeploymentData,
    hands: &H,
) -> (r: Result<VerifiedPlan<'a, L>, Refusal>)
    ensures
        r matches Ok(p) ==> plan_accepted(*model, *d, p),
{
    let mut steps: u64 = 0;
    // Rule::Model.
    check_model(model, d, &mut steps)?;
    // Rule::InputBounds: every later check may read the indices it bounds.
    check_input_bounds(d, &mut steps)?;
    // Rule::Admissible: the graph, then the certificate over it.
    if let Err(e) = check_admissible(&d.reference_graph, d.cert.as_slice(), &mut steps) {
        return Err(Refusal::of_graph(e));
    }
    // Rule::LawsMatch, and the policy environment's soundness: the library check over the policy
    // tables.

    L::check(d)?;
    // The codec formats, for the check of the views' cells. After `check`, a root's list fails only
    // when it links more formats than a machine word counts.
    let formats = match L::formats(d) {
        Some(fs) => fs,
        None => {
            return Err(Refusal::Library(LibraryRefusal::TooManyPlugins(SpecKind::Codec)));
        },
    };
    // Rule::Order.
    check_order_rule(d, &mut steps)?;
    // Rule::Devices.
    check_devices(d, &mut steps)?;
    // Rule::Devices, the host reads: every exit fact on host memory lies in a block that one unit
    // reads whole, after the copy that wrote it and every other unit that may write there. A plan
    // whose calls only propose has no such fact: its reads are held to the same rules for the block
    // alone.
    let mute = proposing_x(d, &mut steps);
    check_host_reads(d, mute.as_slice(), &mut steps)?;
    // Rule::Devices, the facts about host memory that need no order between units, and closed entry
    // facts.
    check_host_static(d, &mut steps)?;
    // Rule::Devices: every writer of a host buffer writes the same bytes at every memory.
    check_host_writes_fixed(d, &mut steps)?;
    // Rule::Devices, two copies on two devices share no host allocation one of them writes: with
    // it, a sync edge orders only events that meet, and the conflict and reaching checks below may
    // skip the rest.
    check_host_copies_meet(d, &mut steps)?;
    // Rule::Devices, the use of each host buffer: a staging slot, an outbox or an inbox.
    check_host_uses(d, &mut steps)?;
    // Rule::Devices: two events of a plan that write one host byte are one event.
    check_host_one_writer(d, &mut steps)?;
    // Rule::Capture.
    check_capture(d, &mut steps)?;
    // Rule::Contract, for copies: every contract with a peer launch is a copy, and states a fact
    // only as an upload.
    check_copies(d, &mut steps)?;
    // Rule::Contract, the cells of values: no byte is of two cells of a value, or of cells of two
    // outputs.
    check_value_cells(d, &mut steps)?;
    // Rule::Contract, integer facts at an event's end: only an event of one launch states one.
    check_posts(d, &mut steps)?;
    // Rule::Contract, collectives: no memory decides where a call that starts on several devices
    // loads and stores.
    check_joints_plain(d, &mut steps)?;
    // Rule::Contract, collectives: each makes one call on each device of its communicator.
    check_comms_whole(d, &mut steps)?;
    // Rule::Contract, units with work on a host: every event has one launch.
    check_host_launch_once(d, &mut steps)?;
    // Rules BodiesNotLeaves and Bindings, over the optimized graph's rows.
    let (ns, t) = match derive_expansions(&d.reference_graph, &d.cert, &mut steps) {
        Ok(rows) => rows,
        Err(e) => return Err(Refusal::of_graph(e)),
    };
    let more = Arc::new(AskedOfUnits::of_deployment(d, hands, &mut steps)?);
    let ghost (rows, lens) = (ns, t);
    let (ns, t) = (Arc::new(ns), Arc::new(t));
    check_static_bindings(d, (&ns, &t), Arc::clone(&more), hands, &mut steps)?;
    // Rule::Conflicts: every view is defined and inside its buffers; then no two unordered accesses
    // conflict.
    check_accesses_in_frame(d, &mut steps)?;
    // What each event touches, for every check behind that asks: each event is listed once.
    let lists = list_events(d, hands, &mut steps)?;
    check_conflicts(d, &lists, hands, &mut steps)?;
    // Rule::Contract, collectives: any two events of several launches that share a device are in
    // the plan's order.
    check_joints_ordered(d, &mut steps)?;
    // Rule::ReachingDefs: sources (needs the order), integers (needs the sources and the conflict
    // check), values (needs the integers and the static bindings).
    check_reaching_src(d, &lists, hands, &mut steps)?;
    check_reaching_int(d, &mut steps)?;
    proof {
        lemma_links_ready(*d, rows, lens);
    }
    check_values(d, &ns, hands, &mut steps)?;
    // Rule::ReachingDefs, across plans: every integer entry fact is an exit fact of every plan.
    check_entries_carried(d, &mut steps)?;
    // Rule::ReachingDefs, across records: every parameter an integer entry fact names is one value
    // in every plan.
    check_entry_params_fixed(d, &mut steps)?;
    // Rule::Bindings, the formats: every contract's views have the cells their codecs decode.
    check_formats(d, &formats, &mut steps)?;
    // Rule::ReachingDefs, whole numbers that a call over several devices copies: each list keeps
    // the range that its maker left.
    check_copied_lists(d, formats.as_slice(), Ghost(L::env(*d).codecs), &mut steps)?;
    // Rule::Contract, outputs: each lies in what the contract's events may write; a copy's by its
    // form. After the integers: a contract with a start fact that nothing gives is refused there,
    // by the fact.
    check_outputs(d, &mut steps)?;
    // Rule::ReachingDefs, scratch: no launch finds anything in a buffer that nothing filled.
    check_reads_filled(d, &mut steps)?;
    // Rules ExactLens and PadSlices.
    if let Err(e) = check_exact_lens::<L::Ops>(
        &d.reference_graph,
        d.policy.ops.as_slice(),
        &mut steps,
    ) {
        return Err(Refusal::of_graph(e));
    }
    if let Err(e) = check_pad_slices(&d.reference_graph) {
        return Err(Refusal::of_graph(e));
    }
    // Rule::Devices, alignment: every device buffer starts at a multiple of 256 inside its
    // allocation.

    check_aligned(d, &mut steps)?;
    // Rule::ReachingDefs, the tables that names read: each is written by one event of its plan
    // only, or by none.
    check_staged_tables(d, &lists, hands, &mut steps)?;
    // Rule::KeyForms: every key names a step an engine can name.
    let keys = check_key_forms(d, &ns, &t, &mut steps)?;
    // Rule::ReachingDefs, across plans: a plan whose calls only propose writes nothing where a plan
    // finds a value or an index word. Before the check below, which refuses some of the same plans,
    // so that the refusal says what the plan is.
    check_proposals(d, &mut steps)?;
    // Rule::ReachingDefs, across plans: every plan states, or leaves alone, every value that some
    // plan's entry says is stored.
    check_kept_stated(d, hands, &mut steps)?;
    // Rule::ReachingDefs, the same values in a page pool: each fact finds its rows by request and
    // page and names them so.
    check_kept_named(d, hands, &mut steps)?;
    // And a kept value that lies in the part of a buffer which a parameter names is written in that
    // part only, by every plan.
    check_param_parts(d, &mut steps)?;
    // And a value that lasts from the load on is stated whole, box, guards and name, by every plan
    // that states it.
    check_kept_whole(d, hands, &mut steps)?;
    // Rule::ReachingDefs, across plans: every event of every plan stores into a kept cache only at
    // the rows its slots name.
    check_cache_writes(d, &lists, hands, &mut steps)?;
    // And every plan keeps the values in those caches cell by cell: it says which cells a record
    // leaves, whole, and two values of one buffer lie apart.
    check_kept_cells(d, hands, &mut steps)?;
    // And of a read that takes one kept row for each closed block, every row is stored: the older
    // ones by an entry fact, those that the record closes by the unit that the plan names.
    check_closed_blocks(d, more.copies.as_slice(), &mut steps)?;
    // Rule::ReachingDefs, across plans, what a request keeps in its own part of a buffer: every
    // plan passes it on, whole and under the names that a later record of the request reads it by.
    check_kept_buffer_parts(d, &keys.parts, &mut steps)?;
    // The same across plans of an output kept in place, which the next record's steps read on the
    // device: every plan that computes it leaves it where they read it.
    check_kept_picks(d, &keys.parts, &mut steps)?;
    // Rule::ReachingDefs, across plans: what each kind of state that the library lists asks of the
    // plans. The checks above are asked of every library, for the session's proof cannot take their
    // facts from a list that it does not know. The kinds are told those facts, so that Coral's own
    // ask only the rest.
    proof {
        reveal(kept_in_every_library);
    }
    <L::Stores as StoreList>::check_all(d, &keys.parts, &mut steps)?;
    // And what no check above judges: a stored value of no kind that the library keeps.
    check_entry_kinds::<L::Stores>(d, &mut steps)?;
    proof {
        lemma_verified::<L>(*d);
    }
    Ok(
        VerifiedPlan {
            d: Ghost(d.den()),
            pe: Ghost(L::env(*d)),
            data: d,
            model,
            keys,
            events: lists,
            lib: PhantomData,
        },
    )
}

/// The join: each conjunct of `verified(d.den(), L::env(d))` from the ensures of the check that
/// gives it.
proof fn lemma_verified<L: ServedLibrary>(d: DeploymentData)
    requires
        input_bounds_ok(d),
        admissible_data(d.reference_graph.den(), cert_den(d.cert@)),
        L::env(d) == env_of::<L::Ops, L::Codecs>(d),
        policy_env_ok(L::env(d)),
        plans_forward(d.den()) && plans_closed(d.den()),
        events_touch_own_devices(d.den()) && devices_ok(d.den()),
        bodies_not_leaves(d.den()) && bindings_static_ok(d.den()),
        int_facts_sourced(d.den()) && reaching_defs_int_ok(d.den()) && reaching_values_ok(d.den()),
        events_within_buffers(d.den()) && unordered_spare_index_words(d.den())
            && unordered_writes_disjoint(d.den()),
        joints_plain(d.den()),
        collectives_call_every_device(d.den()),
        exact_lens_data(L::env(d).policy, d.reference_graph),
        d.reference_graph.padding.pad is None,
    ensures
        verified(d.den(), L::env(d)),
{
    let pe = L::env(d);
    lemma_laws_match::<L>(d);
    lemma_plans_have_contracts(d);
    lemma_units_wf(d);
    reveal(lens_ok);
    assert forall|step_graph: StepGraph| #[trigger]
        exact_lens_ok(pe.policy, d.den().reference_graph, step_graph) by {
        lemma_exact_lens_ok(pe.policy, d.reference_graph, step_graph);
    }
    assert forall|step_graph: StepGraph| #[trigger]
        pad_slices_ok(pe.policy, d.den().reference_graph, d.den().cert, step_graph) by {
        lemma_pad_slices_ok(pe.policy, d.reference_graph, d.den().cert, step_graph);
    }
    assert(d.den().reference_graph.padding.pad is None) by {
        reveal(GraphData::den);
    }
    assert(reaching_defs_ok(d.den()));
    assert(plan_accesses_safe(d.den())) by {
        reveal(plan_accesses_safe);
    }
    assert(seal_data(d.den(), pe));
}

/// Runs `verify_plan`, then checks that each execution plan unit instantiates a kernel contract
/// declared by the served library, with exceptions for host-built work and checked copies.
/// `origins` proposes each contract's declaration and buffer locations. The verifier refuses an
/// invalid proposal. No other function creates a first `VerifiedDeployment`.
///
/// That a kernel does what its declaration says is trusted. The result borrows `model` and `d`, not
/// `origins`. The plans are asked one behind the other: [`verify_deployment_by`] takes who asks.
pub fn verify_deployment<'a, L: ServedLibrary>(
    model: &'a ModelData,
    d: &'a DeploymentData,
    origins: &[Option<OriginData>],
) -> (r: Result<VerifiedDeployment<'a, L>, Refusal>)
    ensures
        r matches Ok(v) ==> deployment_accepted(*model, *d, v),
{
    with_declared(verify_plan::<L>(model, d)?, (model, d), origins, &Sequential)
}

/// What a passed [`verify_deployment`] says of its data.
// verus-lint: allow(no-new-open-spec): the ensures of two functions that say the same, which every caller reads
pub open spec fn deployment_accepted<L: ServedLibrary>(
    model: ModelData,
    d: DeploymentData,
    v: VerifiedDeployment<'_, L>,
) -> bool {
    v.raw() == d && v.d() == d.den() && v.model() == model && model_matches(model, v.raw())
        && v.pe() == L::env(d) && verified(v.d(), v.pe()) && plan_rule_facts::<L>(d, v.keys())
        && name_facts(d, v.keys()) && all_declared::<L>(d)
}

/// [`verify_deployment`], where `hands` ask the long questions of the plans ([`verify_plan_by`]).
pub fn verify_deployment_by<'a, L: ServedLibrary, H: CheckExecutor<'a>>(
    model: &'a ModelData,
    d: &'a DeploymentData,
    origins: &'a [Option<OriginData>],
    hands: &H,
) -> (r: Result<VerifiedDeployment<'a, L>, Refusal>)
    ensures
        r matches Ok(v) ==> deployment_accepted(*model, *d, v),
{
    with_declared(verify_plan_by::<L, H>(model, d, hands)?, (model, d), origins, hands)
}

/// The accepted plans `plan` of `of`, once each of their units is held against what the library
/// declares.
fn with_declared<'a: 'o, 'o, L: ServedLibrary, H: CheckExecutor<'o>>(
    plan: VerifiedPlan<'a, L>,
    of: (&'a ModelData, &'a DeploymentData),
    origins: &'o [Option<OriginData>],
    hands: &H,
) -> (r: Result<VerifiedDeployment<'a, L>, Refusal>)
    requires
        plan_accepted(*of.0, *of.1, plan),
    ensures
        r matches Ok(v) ==> deployment_accepted(*of.0, *of.1, v),
{
    let mut steps: u64 = 0;
    DeclarationCheck::<L>::of(of.1, origins).deployment_verdict(hands, &mut steps)?;
    Ok(VerifiedDeployment { plan })
}

} // verus!

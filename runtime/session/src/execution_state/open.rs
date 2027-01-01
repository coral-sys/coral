//! **Opens a session** ([`ExecutionState::open`]): the engine over the deployment's graph and
//! stores, the path over its devices, and the load record, which is waited for. Nothing is asked of
//! a device before every check of the deployment has passed. `steps::open::lemma_open_holds` shows
//! that the first state is right, from what each part gave (`steps::open::opened`).
#![allow(
    clippy::result_large_err,
    reason = "a refused open comes once, as the server starts, and its caller prints it whole"
)]
use super::decides::Decides;
use super::at_open::{fewest_rows, largest_record, count_buffer_parts, step_schema};
use super::calls::*;
use super::rooms::rooms_fit;
#[cfg(verus_keep_ghost)]
use super::rooms::{one_fits, row_fits};
use super::several::{check_several, MultiGpuLimits};
#[cfg(verus_keep_ghost)]
use super::several::as_allowed;
use coral_runtime_execution::session::path::open::copies::CopyPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::copies::copies_over;
use coral_runtime_execution::session::path::open::{PathSizes, ReadyPath};
#[cfg(verus_keep_ghost)]
use super::steps::open::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::answer::terms_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::intake::serves;
use coral_runtime_execution::session::control::intake::{pair, SubmissionSender};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::units_fit;
use coral_runtime_execution::session::control::rows::ChainStore;
use coral_runtime_execution::session::control::{SessionNumber, StepSchema, StoreShape};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::StoreId;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::reads_from_request_start;
use coral_runtime_execution::session::homes::opened::AllocationSourceBytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::load_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_ground;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened::{images_apart, leaf_shapes, load_ints::load_ints_ok};
use coral_runtime_execution::session::opened::CheckedLoadPlan;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::{
    lemma_opened_pages_and_buffer_part, plan_opened, plans_opened, tables_opened,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::served_list::units_per_request_by_store;
use coral_runtime_table_checks::served_list::{opened_stores, PlacedList};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::opened::EntryKind;
use coral_runtime_table_checks::staged_facts::record_check::StoreCells;
use coral_plan_ir::data::AssertData;
use coral_graph_ir::ids::NodeIx;
use coral_runtime_execution::session::opened_rule::{check_filler, FillerRefusal};
use coral_runtime_execution::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::opened::LeafShapes,
    coral_plan_verifier::verify::VerifiedDeployment,
};
use coral_runtime_execution::session::opened_plans::PlanOpened;
use coral_runtime_execution::session::startup::VerifiedStartup;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{load_asks, load_gives, open_gives};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_later_parts, lemma_loaded_tables};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::opened::{
    lemma_files_asked, lemma_load_finished, lemma_load_rests, lemma_opened_idle,
};
use coral_runtime_execution::session::path::calls::InvocationSteps;
use coral_runtime_execution::session::path::each_table::find_pass_table;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::pass_table_index;
use vstd::resource::Loc;
use coral_runtime_execution::session::path::view::{PathTables, PathView};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{
    given::{lemma_later_devices, lemma_load_later},
    waited::lemma_waited,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::{
    closed_or_fault, lemma_closes_same, lemma_devices_same, lemma_devices_trans, lemma_rest_closes,
    same_devices,
};
use coral_runtime_execution::session::path::PathFault;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::table_next;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{lemma_leaf_ground, took_next};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::{AdmissionRecord, EmitterLimits};
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, schema_links, load_step, record_below, ReqLine,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::{lemma_tables_new, pools_on_tables};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
use coral_runtime_session_tables::aux_inputs::AuxiliaryInputLedger;
use super::values::check_values;
use coral_plan_ir::plugin::links::Links;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_plan_rule_facts, readout_facts, verified};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::loader::entry::weight_buffer_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, StoredWeight};
use coral_runtime_plugin::plugin::backend::FaultAt;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::kept_leaves::take_leaf;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::kept_leaves::leaves_asked;
use coral_runtime_plugin::plugin::open::OpenedDevices;
use coral_spec::model::value::TensorCodec;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput, ReqSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg_attr(not(verus_keep_ghost), allow(unused_imports, reason = "a ghost type"))]
use coral_spec::execution::plan_verifier::Deployment;

use coral_runtime_table_checks::request_cells::states_seen::StatesStoreHalf;
use coral_runtime_table_checks::store_driver::RequestStores;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::skipped;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::states_seen::{no_state_in, units_of, units_since};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{
    states::{state_cells, states_below},
    states_stamped::{lemma_stamped_silent, recorded_words_stamped},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{no_steps_added, StoreCell};

mod first;
mod own_units;
mod windows;
#[cfg(verus_keep_ghost)]
use own_units::{no_pass_beside_rounds, storage_right};
use own_units::{
    assign_units_to_request_slots, check_no_pass, check_own_units, check_prompts, plans_that_run,
    StateStorage,
};
mod leaves;
#[cfg(verus_keep_ghost)]
use first::{lemma_engine_inv, lemma_engine_noted, lemma_first_holds, lemma_open_right};
#[cfg(verus_keep_ghost)]
use windows::{
    lemma_all_kept, lemma_retention_window_valid, lemma_windows_all, lemma_windows_last,
    lemma_windows_whole,
};
use leaves::{check_fillers, leaves_kept};

verus! {

/// Why no session was opened, and how the devices closed (`SessionCreation`).
type OpenFailure = (SessionRefused, Result<Closed, FaultAt>);

/// What a session is made of before a device is asked for anything.
struct EngineOpenInputs {
    links: Links,
    /// The same links, for the clients' end of the queue, which judges the auxiliary inputs of a
    /// request by them.
    for_clients: Links,
    schema: StepSchema,
    buffer_parts: u32,
    plan_count: usize,
}

/// **A refusal before a path takes the devices**, which are of deployment `d`. The devices are
/// closed, and the answer says how that went.
fn close_refused_devices<B: Backend>(
    devices: OpenedDevices<B>,
    d: Ghost<Deployment>,
    why: SessionRefused,
) -> (r: OpenFailure)
    requires
        devices.d() == d@,
    ensures
        r.0 == why && closed_or_fault(devices.handles(), r.1),
{
    let ghost devs = devices.handles();
    let ended = devices.into_parts().close(d);
    proof {
        if ended is Ok {
            lemma_rest_closes(devs, ended->Ok_0);
        }
    }
    (why, ended)
}

/// The checks of a startup that read no device: the links of its rule once more, for the delivery,
/// and the step schema, whose input tokens are integers of kind `kind`. `stores`: how many there
/// are, and the store of each kept cache. A refusal says why no engine can keep the step schema.
fn check_engine_inputs<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    o: &VerifiedStartup<'a, L, R, F, B, K>,
    stores: (usize, &[usize]),
    kind: coral_spec::model::value::WordKindData,
    values: usize,
) -> (r: Result<EngineOpenInputs, StepSchemaRefused>)
    ensures
        r matches Ok(x) ==> {
            &&& x.plan_count == o.spec_opened_plans().spec_plans().len()
            &&& x.links@ == R::links(o.step_rule().words()) && x.for_clients@ == x.links@
            &&& schema_links(x.schema) == step_graph_links(x.links@)
            &&& x.schema.input_form.codec == TensorCodec::Int(kind) && nats(
                x.schema.input_form.shape@,
            ) == o.opened_from().row_shape
        },
{
    o.facts();
    let d = o.deployment().data();
    proof {
        assert(o.spec_opened_plans().spec_plans().len() == d.plans@.len()) by {
            reveal(plans_opened);
        }
    }
    let at = o.row().0;
    if at >= d.policy.decode.len() as u64 {
        return Err(StepSchemaRefused::NoDecode { at });
    }
    let words = d.policy.decode[at as usize].attributes.as_slice();
    let links = R::links_exec(words);
    let schema = step_schema(d, &links, stores, kind, o.row_shape(), values)?;
    Ok(
        EngineOpenInputs {
            links,
            for_clients: R::links_exec(words),
            schema,
            buffer_parts: count_buffer_parts(o),
            plan_count: d.plans.len(),
        },
    )
}

/// **With more than one GPU, verified startup allows no more submissions in flight than `may` says,
/// and lets no step take its token on the GPU unless `may` allows it** (`check_several`).
fn check_gpus<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'a, L, R, F, B, K>, depth: usize, links: &Links, may: MultiGpuLimits) -> (r:
    Result<(), SessionRefused>)
    ensures
        r is Ok ==> as_allowed(o.served().raw().devices@, depth as nat, links@, may),
        r matches Err(e) ==> !(e is StepInputForm),
{
    o.facts();
    check_several(o.deployment().data().devices.as_slice(), depth, links, may)
}

/// Store `of`, which a cache takes its pages from, names a table, and the chain store at that
/// table's index is the same store.
// verus-lint: allow(no-new-open-spec): two lookups and two equations
spec fn cache_at(s: Seq<ChainStore>, shapes: Seq<StoreShape>, of: usize) -> bool {
    of < shapes.len() && shapes[of as int].table is Some && chain_at(
        s,
        shapes[of as int].table->0 as int,
        of as int,
    )
}

/// **The stores `s` that the steps read across steps are those of the caches, in the order of the
/// block tables.** Each cache takes its pages from the chain store at the index of the table that
/// its store names, by the list `of` and the stores' `shapes`. Each plan of `plans` that has cells
/// has them for every one of `s`, with as many cells in a page; a plan that only proposes has them
/// for each of its passes, over the store that has the passes' positions (`plan_cells_match_kind`).
#[verifier::opaque]
spec fn caches_right<U>(
    s: Seq<ChainStore>,
    shapes: Seq<StoreShape>,
    of: Seq<usize>,
    plans: Seq<PlanOpened<U>>,
) -> bool {
    &&& forall|c: int| 0 <= c < of.len() ==> cache_at(s, shapes, #[trigger] of[c])
    &&& forall|q: int|
        0 <= q < plans.len() ==> plan_cells_match_kind(s, shapes, #[trigger] plans[q])
}

/// How a plan's cells do not fit the engine's stores (`plan_cells_match_stores`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PlanCellsRefusal {
    /// The number of stores that they are for, or of cells in a page.
    Cells,
    /// The old pages of this store leave and the plan's block has no word that says so, or a pass
    /// that only proposes has such a word.
    Window(usize),
    /// A request may have more tokens than the plan speaks of in this store, whose old pages leave.
    /// The number is what the plan speaks of.
    Rows(usize, u32),
}

/// Decides `plan_cells_match_stores` and `plan_covers_request_length`. `places`: the most tokens of
/// a request.
fn check_plan_cells(s: &[ChainStore], cells: &[StoreCells], places: u64) -> (r: Result<
    (),
    PlanCellsRefusal,
>)
    ensures
        r is Ok ==> plan_cells_match_stores(s@, cells@) && plan_covers_request_length(
            cells@,
            places,
        ),
{
    proof {
        reveal(plan_cells_match_stores);
        reveal(plan_covers_request_length);
    }
    if cells.is_empty() {
        return Ok(());
    }
    if cells.len() != s.len() {
        return Err(PlanCellsRefusal::Cells);
    }
    let mut e: usize = 0;
    while e < cells.len()
        invariant
            e <= cells@.len() == s@.len(),
            forall|x: int|
                0 <= x < e ==> (#[trigger] cells@[x]).at.cells == s@[x].size && (
                s@[x].window is Some ==> cells@[x].at.window is Some),
            forall|x: int|
                0 <= x < e ==> ((#[trigger] cells@[x]).at.window matches Some(w) ==> places
                    <= w.most),
        decreases cells@.len() - e,
    {
        let fits = cells[e].at.cells == s[e].size;
        if !fits {
            return Err(PlanCellsRefusal::Cells);
        }
        if s[e].window.is_some() && cells[e].at.window.is_none() {
            return Err(PlanCellsRefusal::Window(e));
        }
        if let Some(w) = &cells[e].at.window {
            if places > w.most as u64 {
                return Err(PlanCellsRefusal::Rows(e, w.most));
            }
        }
        e += 1;
    }
    Ok(())
}

/// **The index of the store whose pages a plan that only proposes takes**: that of the one that has
/// the passes' positions, wherever the model's plans name it.
pub(super) fn pass_store(s: &[ChainStore]) -> (t: usize)
    ensures
        t == pass_place(s@) && (t < s@.len() || t == 0),
{
    let mut t: usize = 0;
    while t < s.len()
        invariant
            t <= s@.len() && first_pass_store(s@, 0) == first_pass_store(s@, t as int),
        decreases s@.len() - t,
    {
        if s[t].pass_rows {
            return t;
        }
        t += 1;
    }
    0
}

/// The number of that store, as the pools count the stores (`pass_store_number`).
pub(super) fn pass_number(s: &[ChainStore]) -> (n: usize)
    ensures
        n == pass_store_number(s@),
{
    let t = pass_store(s);
    if t < s.len() {
        s[t].store.0 as usize
    } else {
        0
    }
}

/// Decides `pass_cells_match_store` and `plan_covers_request_length` for a plan that only proposes.
/// A refusal gives the pass where it would give the store.
fn pass_cells_fit(s: &[ChainStore], shapes: &[StoreShape], cells: &[StoreCells]) -> (r: Result<
    (),
    PlanCellsRefusal,
>)
    ensures
        r is Ok ==> pass_cells_match_store(s@, shapes@, cells@) && forall|places: u64| #[trigger]
            plan_covers_request_length(cells@, places),
{
    proof {
        reveal(pass_cells_match_store);
        reveal(plan_covers_request_length);
    }
    let first = pass_store(s);
    if first != find_pass_table(shapes) {
        return Err(PlanCellsRefusal::Cells);
    }
    let mut e: usize = 0;
    while e < cells.len()
        invariant
            e <= cells@.len() && first == pass_place(s@) && first == pass_table_index(shapes@) && (
            first < s@.len() || first == 0),
            forall|x: int|
                0 <= x < e ==> first < s@.len() && s@[first as int].pass_rows && (
                #[trigger] cells@[x]).at.cells == s@[first as int].size
                    && cells@[x].at.window is None,
        decreases cells@.len() - e,
    {
        if s.is_empty() || !s[first].pass_rows || cells[e].at.cells != s[first].size {
            return Err(PlanCellsRefusal::Cells);
        }
        if cells[e].at.window.is_some() {
            return Err(PlanCellsRefusal::Window(e));
        }
        e += 1;
    }
    Ok(())
}

/// **The engine's steps and the plans' caches speak of the same stores** (`caches_right`). `on`:
/// the stores, and the store of each cache; `plans`: the plans and their number. Refused: a cache
/// takes its pages from a store that names no table, or another chain store is at that table's
/// index.
fn check_cache_stores<O: OpList, R: StepRule<O>, U>(
    h: &EngineHandle<O, R>,
    on: (&[StoreShape], &[usize]),
    plans: (&OpenedPlans<U>, usize),
    places: u64,
) -> (r: Result<(), SessionRefused>)
    requires
        h.inv() && plans.1 == plans.0.spec_plans().len(),
    ensures
        r matches Err(e) ==> e is Schema || e is Window || e is RequestExceedsPlanRange,
        r is Ok ==> caches_right(h.chain_stores(), on.0@, on.1@, plans.0.spec_plans()),
        r is Ok ==> forall|q: int|
            0 <= q < plans.0.spec_plans().len() ==> plan_covers_request_length(
                (#[trigger] plans.0.spec_plans()[q]).spec_table_places().cells@,
                places,
            ),
{
    let s = h.chain_stores_ref();
    let (shapes, of) = on;
    let mut c: usize = 0;
    while c < of.len()
        invariant
            s@ == h.chain_stores() && c <= of@.len(),
            forall|x: int| 0 <= x < c ==> cache_at(s@, shapes@, #[trigger] of@[x]),
        decreases of@.len() - c,
    {
        let x = of[c];
        if x >= shapes.len() {
            return Err(SessionRefused::Schema(StepSchemaRefused::Cache { cache: c, store: x }));
        }
        let fits = match shapes[x].table {
            Some(t) => t < s.len() && s[t].store.0 as usize == x,
            None => false,
        };
        if !fits {
            return Err(SessionRefused::Schema(StepSchemaRefused::Cache { cache: c, store: x }));
        }
        c += 1;
    }
    let mut q: usize = 0;
    while q < plans.1
        invariant
            s@ == h.chain_stores() && q <= plans.1 == plans.0.spec_plans().len(),
            forall|x: int|
                0 <= x < q ==> plan_cells_match_kind(
                    s@,
                    shapes@,
                    #[trigger] plans.0.spec_plans()[x],
                ),
            forall|x: int|
                0 <= x < q ==> plan_covers_request_length(
                    (#[trigger] plans.0.spec_plans()[x]).spec_table_places().cells@,
                    places,
                ),
        decreases plans.1 - q,
    {
        let cells = plans.0.plan(q).table_places().cells.as_slice();
        let fit = if matches!(plans.0.plan(q).plan_invocation_kind(), InvocationKind::Proposes) {
            pass_cells_fit(s, shapes, cells)
        } else {
            check_plan_cells(s, cells, places)
        };
        match fit {
            Ok(()) => {},
            Err(PlanCellsRefusal::Cells) => return Err(
                SessionRefused::Schema(
                    StepSchemaRefused::Cells { plan: q, cells: cells.len(), stores: s.len() },
                ),
            ),
            Err(PlanCellsRefusal::Window(store)) => return Err(
                SessionRefused::Window { plan: q, store },
            ),
            Err(PlanCellsRefusal::Rows(store, most)) => return Err(
                SessionRefused::RequestExceedsPlanRange {
                    plan: q,
                    store,
                    max_request_tokens: places,
                    most: most as u64,
                },
            ),
        }
        q += 1;
    }
    proof {
        reveal(caches_right);
    }
    Ok(())
}

/// Checks a store that was said to keep every page of a request: none of its pages may leave.
/// `Err`: how far back the graph reads the store, if that is not the first step.
fn check_store_keeps_all<O: OpList, R: StepRule<O>>(h: &EngineHandle<O, R>, store: usize) -> (r:
    Result<(), u32>)
    requires
        h.inv(),
    ensures
        r is Ok && reads_store(h.steps().schema(), store as int) ==> reads_from_request_start(
            h.steps().schema(),
            StoreId(store as u32),
        ),
{
    let s = h.chain_stores_ref();
    let mut k: usize = 0;
    while k < s.len()
        invariant
            s@ == h.chain_stores() && k <= s@.len(),
            forall|x: int|
                0 <= x < k && (#[trigger] s@[x]).store.0 == store ==> s@[x].window is None,
        decreases s@.len() - k,
    {
        if s[k].store.0 as usize == store {
            if let Some(w) = s[k].window {
                return Err(w);
            }
        }
        k += 1;
    }
    proof {
        lemma_all_kept(*h, store);
    }
    Ok(())
}

/// Of the first `t` stores `of.0`: each that was said to keep its last steps alone (`of.1`) keeps
/// enough for the plans `of.2` and has the room for `wide` steps more, all such stores are said
/// alike, `first` is the first of them, and a store that was said to keep all does.
#[verifier::opaque]
spec fn windows_seen<U>(
    g: StepSchema,
    of: (Seq<StoreShape>, Seq<Option<u32>>, Seq<PlanOpened<U>>),
    wide: u32,
    first: Option<usize>,
    t: int,
) -> bool {
    let (shapes, backs, plans) = of;
    &&& forall|x: int|
        0 <= x < t ==> (#[trigger] declared_retention(backs, x) matches Some(back)
            ==> retention_window_valid(g, shapes, x, back, plans) && row_fits(
            shapes[x],
            back as int,
            wide as int,
        ))
    &&& first is None ==> forall|x: int|
        0 <= x < t ==> #[trigger] declared_retention(backs, x) is None
    &&& first matches Some(f) ==> f < t && declared_retention(backs, f as int) is Some && forall|
        x: int,
    |
        0 <= x < t && (#[trigger] declared_retention(backs, x)) is Some ==> declared_retention(
            backs,
            x,
        ) == declared_retention(backs, f as int) && shapes[x].cells == shapes[f as int].cells
    &&& forall|x: int|
        0 <= x < t && (#[trigger] backs[x]) is None && reads_store(g, x)
            ==> reads_from_request_start(g, StoreId(x as u32))
}

/// **Decides `retention_windows_valid`.** A store that was said to keep only the last steps of a
/// request keeps enough of them. Every row of its table also has room for the `wide` steps that a
/// record adds; this the session does not promise. A store that was said to keep all steps does.
/// `plans`: those that `check_cache_stores` passed.
fn check_retention_windows<O: OpList, R: StepRule<O>, U>(
    h: &EngineHandle<O, R>,
    shapes: &[StoreShape],
    backs: &[Option<u32>],
    wide: u32,
    Ghost(plans): Ghost<Seq<PlanOpened<U>>>,
) -> (r: Result<(), SessionRefused>)
    requires
        h.inv() && wide >= 1,
        forall|q: int|
            0 <= q < plans.len() ==> plan_cells_match_kind(
                h.chain_stores(),
                shapes@,
                #[trigger] plans[q],
            ),
    ensures
        r matches Err(e) ==> !(e is StepInputForm),
        r is Ok ==> retention_windows_valid(h.steps().schema(), shapes@, backs@, plans),
        r is Ok ==> forall|t: int|
            0 <= t < shapes@.len() ==> (#[trigger] declared_retention(backs@, t) matches Some(back)
                ==> row_fits(shapes@[t], back as int, wide as int)),
{
    let s = h.chain_stores_ref();
    if backs.len() > shapes.len() {
        return Err(
            SessionRefused::Schema(
                StepSchemaRefused::Backs { said: backs.len(), stores: shapes.len() },
            ),
        );
    }
    let ghost g = h.steps().schema();
    let mut first: Option<usize> = None;
    let mut t: usize = 0;
    proof {
        reveal(windows_seen);
    }
    while t < backs.len()
        invariant
            s@ == h.chain_stores() && h.inv() && g == h.steps().schema() && wide >= 1 && t
                <= backs@.len() <= shapes@.len(),
            forall|q: int|
                0 <= q < plans.len() ==> plan_cells_match_kind(s@, shapes@, #[trigger] plans[q]),
            windows_seen(g, (shapes@, backs@, plans), wide, first, t as int) && (first matches Some(
                f,
            ) ==> f < t),
        decreases backs@.len() - t,
    {
        let Some(back) = backs[t] else {
            if let Err(reads) = check_store_keeps_all(h, t) {
                return Err(SessionRefused::WindowUnsaid { store: t, reads });
            }
            proof {
                lemma_windows_whole(g, (shapes@, backs@, plans), wide, first, t as int);
            }
            t += 1;
            continue;
        };
        let x = shapes[t];
        let at = match x.table {
            Some(at) => at,
            None => return Err(SessionRefused::Schema(StepSchemaRefused::NoTable { store: t })),
        };
        if x.cells == 0 {
            return Err(SessionRefused::Schema(StepSchemaRefused::NoTable { store: t }));
        }
        if at >= s.len() || s[at].store.0 as usize != t {
            return Err(SessionRefused::WindowElsewhere { store: t });
        }
        let near = match s[at].window {
            Some(w) => w <= back,
            None => false,
        };
        if !near {
            return Err(SessionRefused::WindowReads { store: t, back, reads: s[at].window });
        }
        let ghost before = first;
        match first {
            Some(f) => {
                if backs[f] != Some(back) || shapes[f].cells != x.cells {
                    return Err(SessionRefused::WindowsUnlike { first: f, store: t });
                }
            },
            None => first = Some(t),
        }
        if let Err(lacks) = rooms_fit(&x, back, wide) {
            return Err(SessionRefused::WindowRoom { store: t, back, lacks });
        }
        proof {
            lemma_retention_window_valid(*h, shapes@, plans, t as int, at, back);
            lemma_windows_last(g, (shapes@, backs@, plans), wide, (before, first), t as int, back);
        }
        t += 1;
    }
    proof {
        lemma_windows_all(g, (shapes@, backs@, plans), wide, first);
    }
    Ok(())
}

/// What `retention_windows_valid` says of one store.
spec fn retention_window_valid<U>(
    g: StepSchema,
    shapes: Seq<StoreShape>,
    t: int,
    back: u32,
    plans: Seq<PlanOpened<U>>,
) -> bool {
    &&& reads_back(g, t, back) && one_fits(shapes[t], back as int)
    &&& shapes[t].table matches Some(at) && forall|q: int|
        0 <= q < plans.len() ==> states_first_listed_page(#[trigger] plans[q], at as int)
}

/// How many pages of a store the list of a request slot has room for from the start. For a longer
/// request the list grows once or twice.
const PAGES_AT_FIRST: usize = 64;

/// The weights `bytes`, each with its host buffer, in the form that a path takes: views of what
/// `bytes` owns or borrows.
fn weights_of<'b>(bytes: &'b [(u64, StoredWeight<'_>)]) -> (v: Vec<
    (u64, AllocationSourceBytes<'b>),
>)
    ensures
        v@.len() == bytes@.len() && forall|n: int|
            0 <= n < v@.len() ==> (#[trigger] v@[n]).0 == bytes@[n].0 && v@[n].1@ == bytes@[n].1@,
{
    let mut v: Vec<(u64, AllocationSourceBytes<'b>)> = Vec::with_capacity(bytes.len());
    let mut i: usize = 0;
    while i < bytes.len()
        invariant
            i == v@.len() && i <= bytes@.len(),
            forall|n: int|
                0 <= n < i ==> (#[trigger] v@[n]).0 == bytes@[n].0 && v@[n].1@ == bytes@[n].1@,
        decreases bytes@.len() - i,
    {
        v.push((bytes[i].0, AllocationSourceBytes::Weight(bytes[i].1.pinned())));
        i += 1;
    }
    v
}

/// **What an open path knows of its startup**, in the terms of `opened`.
fn path_facts<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(path: &PathParts<'a, L, R, F, B, K>)
    requires
        path.inv(),
    ensures
        ({
            let (p, o) = (path.view(), path.startup());
            let (d, raw) = (o.served().d(), o.served().raw());
            &&& path_state(p, d) && verified(d, o.served().pe()) && raw.den() == d && readout_facts(
                raw,
            ) && copies_ok(raw)
            &&& load_ints_ok(
                raw,
                o.opened_from().load_plan,
                o.spec_opened_plans().spec_checked_checkpoint().facts(),
            ) && o.spec_opened_plans().spec_checked_checkpoint().plan()
                == o.opened_from().load_plan as nat
            &&& leaf_ground(d, R::links(o.step_rule().words())) && plans_right(
                p.opened.1.raw,
                p.opened.0.spec_plans(),
            )
        }),
{
    let o = path.startup_ref();
    o.facts();
    o.deployment().rule_facts();
    proof {
        lemma_plan_rule_facts::<L>(o.served().raw(), o.served().keys());
        path.lemma_inv_state();
        path.lemma_view_opened();
        reveal(CheckedLoadPlan::checked);
        lemma_leaf_ground::<L::Ops, R>(o.served().d(), o.served().pe(), o.step_rule());
        lemma_opened_pages_and_buffer_part::<F, L, B, K>(
            o.spec_opened_plans(),
            o.served(),
            o.host_kernel(),
            o.opened_from().load_plan,
            (o.opened_from().files, o.opened_from().pins),
            (
                R::links(o.step_rule().words()),
                leaf_shapes::<L::Ops, R>(o.step_rule(), o.opened_from().row_shape),
            ),
        );
        reveal(plans_right);
    }
}

/// What a load leaves for the proof: the bytes that it was given, and the path with its table once
/// it was sent.
type LoadProofState<B, K> = (
    Ghost<Seq<(u64, AllocationSourceBytes<'static>)>>,
    Ghost<(PathView<B, K>, PathTables)>,
);

/// `bytes` has the host buffer of each entry fact of `o`, in their order, with the bytes of its
/// weight in `files` ([`CheckedLoadPlan::host_bytes`]).
#[verifier::opaque]
spec fn weight_buffers_match<F: CheckpointFormat>(
    o: CheckedLoadPlan,
    files: Seq<CheckpointFile<F>>,
    bytes: Seq<(u64, StoredWeight<'_>)>,
) -> bool {
    bytes.len() == o.facts().len() && forall|n: int|
        0 <= n < bytes.len() ==> {
            let x = o.facts()[n];
            (#[trigger] bytes[n]).0 == x.1.buffer && bytes[n].1@ == weight_buffer_bytes(
                files,
                o.places().of(x.0 as int),
                x.1,
            )
        }
}

/// Submits the load record and waits for it. `bytes` are the weights that it is given. `given`: the
/// same, in the form that the path takes; `between`: the path and its table once the record was
/// submitted.
fn run_load<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(path: &mut PathParts<'a, L, R, F, B, K>, bytes: Vec<(u64, StoredWeight<'_>)>) -> (r: Result<
    LoadProofState<B, K>,
    SessionRefused,
>)
    requires
        old(path).inv() && weight_buffers_match(
            old(path).startup().spec_opened_plans().spec_checked_checkpoint(),
            old(path).startup().opened_from().files,
            bytes@,
        ),
        old(path).view().next == 0 && old(path).view().sides.live() && old(
            path,
        ).view().in_flight.len() == 0,
    ensures
        final(path).inv() && final(path).startup() == old(path).startup(),
        same_devices(old(path).view().sides.devices(), final(path).view().sides.devices()),
        r matches Ok(x) ==> {
            let (p1, t1, p) = (x.1@.0, x.1@.1, final(path).view());
            &&& load_asks(old(path).view(), x.0@)
            &&& load_gives(
                (old(path).view(), p1),
                (old(path).table(), t1),
                InvocationSteps { steps: seq![StepId(0)], names: load_names() },
                Ok(()),
            )
            &&& path_later(old(path).view(), p1) && path_later(p1, p) && p.lists == p1.lists
                && p.tables == p1.tables
            &&& p.next == 1 && p.finished_records == 1 && p.in_flight.len() == 0 && p.landed.len()
                == 0 && p.sides.live()
        },
        r matches Err(e) ==> !(e is StepInputForm),
{
    proof {
        lemma_devices_same(path.view().sides.devices());
    }
    let weights = weights_of(bytes.as_slice());
    path.startup_ref().facts();
    let ghost (p0, t0) = (path.view(), path.table());
    proof {
        path.lemma_view_opened();
        // No two weights are for one buffer: verified startup checked it (`images_apart`).
        assert(forall|n: int, m: int|
            0 <= n < m < weights@.len() ==> (#[trigger] weights@[n]).0 != (
            #[trigger] weights@[m]).0) by {
            reveal(CheckedLoadPlan::checked);
            reveal(images_apart);
            reveal(weight_buffers_match);
            let found = path.startup().spec_opened_plans().spec_checked_checkpoint().facts();
            assert forall|n: int, m: int| 0 <= n < m < weights@.len() implies (
            #[trigger] weights@[n]).0 != (#[trigger] weights@[m]).0 by {
                assert(found[n].1.buffer != found[m].1.buffer);
                assert(weights@[n].0 == bytes@[n].0 && weights@[m].0 == bytes@[m].0);
            }
        }
        reveal(weight_buffers_match);
        lemma_files_asked(
            p0,
            path.startup().spec_opened_plans().spec_checked_checkpoint(),
            path.startup().opened_from().files,
            weights@,
        );
    }
    let ghost steps = InvocationSteps { steps: seq![StepId(0)], names: load_names() };
    let sent = path.load_weights(weights.as_slice(), Ghost(steps));
    proof {
        lemma_load_later((p0, path.view()), (t0, path.table()), steps, sent);
        lemma_later_devices(p0, path.view());
    }
    match sent {
        Ok(u) => {
            proof {
                assert(u == ());
            }
        },
        Err(why) => return Err(SessionRefused::Load(why)),
    }
    let ghost (p1, t1) = (path.view(), path.table());
    let waited = path.wait_oldest(true);
    proof {
        lemma_waited((p1, path.view()), (t1, path.table()), true, waited);
        lemma_later_devices(p1, path.view());
        lemma_devices_trans(p0.sides.devices(), p1.sides.devices(), path.view().sides.devices());
    }
    let k = match waited {
        Ok(Some(k)) => k,
        Ok(None) => return Err(SessionRefused::Load(PathFault::OutOfTurn)),
        Err(why) => return Err(SessionRefused::Load(why)),
    };
    let ghost (p2, t2) = (path.view(), path.table());
    // A second look answers only if no outbox waits. The path refuses a load plan that reads back,
    // but no contract of the path says so here.
    let again = path.wait_oldest(false);
    proof {
        lemma_waited((p2, path.view()), (t2, path.table()), false, again);
        lemma_later_devices(p2, path.view());
        lemma_devices_trans(p0.sides.devices(), p2.sides.devices(), path.view().sides.devices());
    }
    let rests = matches!(again, Ok(None));
    if !rests {
        return Err(SessionRefused::LoadReadsBack);
    }
    let ghost (p3, t3) = (path.view(), path.table());
    proof {
        lemma_load_rests((p0, p1, p2, p3), (t0, t1, t2, t3), steps, k);
    }
    // Frees the staging slots of the load, which are as many bytes of pinned memory as the weights
    // have: no later record uses them.
    path.release_load_staging();
    proof {
        lemma_waited((p3, path.view()), (t3, path.table()), false, Ok(None));
        lemma_later_devices(p3, path.view());
        lemma_devices_trans(p0.sides.devices(), p3.sides.devices(), path.view().sides.devices());
        lemma_load_finished(
            (p0, p1, p2, p3, path.view()),
            (t0, t1, t2, t3, path.table()),
            steps,
            k,
        );
    }
    Ok((Ghost(weights@), Ghost((p1, t1))))
}

/// **An engine that is new**, except for the first `n` records, which ran a step each and were
/// waited for. It has the load step alone, no request, no page taken and no output, and a policy
/// and a delivery of its own, with nobody admitted.
#[verifier::opaque]
spec fn engine_ready<P: PageReusePolicy, O: OpList, R: StepRule<O>, W>(
    h: EngineHandle<O, R>,
    policy: Decides<P>,
    d: Delivery<R::ReqState, W>,
    n: nat,
) -> bool {
    let g = h.steps().schema();
    &&& h.inv() && policy.inv(h.name()) && policy.host_cache is None && h.finished_record_count()
        <= n && !h.broken()
    &&& h.steps().step_graph().steps == seq![load_step(g)] && h.steps().requests().reqs == Map::<
        ReqId,
        ReqLine,
    >::empty() && h.steps().learned() == Set::<StepId>::empty() && h.steps().next_req() == 0
        && h.steps().step_in_unit() == Map::<(nat, nat), StepId>::empty()
    &&& h.outputs().table().dom() == Set::<u64>::empty() && h.outputs().client_by_later_run()
        == Map::<u64, u64>::empty() && h.taken().len() == 0 && h.pages().stores().names_none()
    &&& forall|w: Served|
        w.m == Map::<ReqId, ReqSpec>::empty() ==> #[trigger] d.inv(&h.outputs(), &h.rule(), g, w)
    &&& d.emitter().admitted() == Map::<ReqId, AdmissionRecord>::empty() && d.history().len() == 0
    &&& forall|q: ReqId| !#[trigger] d.emitter().request_is_served(q)
}

/// The engine, its policy, its delivery, and the session's half of which states its store saw.
type EngineParts<P, O, R, W> = (
    EngineHandle<O, R>,
    P,
    Delivery<<R as StepRule<O>>::ReqState, W>,
    StatesStoreHalf,
);

/// The stores, and the store of each kept cache (`PathSizes::stores`).
type StoresOf = (Vec<StoreShape>, Vec<usize>);

/// **The engine of a session, with its policy and its delivery**, over the step schema, the links,
/// the rule and the kept leaves of `made`. `on`: the stores with the store of each cache, the plans
/// with their number, and how many steps the config says that each store keeps. `limits`: the live
/// requests, the unread outputs, the most tokens of a request, and the salt.
fn open_engine<
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    made: (StepSchema, Links, R, Vec<NodeIx>),
    on: (&StoresOf, &OpenedPlans<K::Unit>, usize, &[Option<u32>]),
    policy: P::Config,
    number: SessionNumber,
    limits: (usize, usize, u64, u64),
    request_slots: (usize, Option<(usize, usize, usize)>),
    Ghost(gate): Ghost<Loc>,
) -> (r: Result<EngineParts<Decides<P>, L::Ops, R, W>, SessionRefused>)
    requires
        made.1@ == R::links(made.2.words()) && leaves_asked::<L::Ops, R>(made.2, made.3@) && on.2
            == on.1.spec_plans().len() && (request_slots.1 matches Some(u) ==> u.0 > 0)
            && request_slots.0 > 0,
    ensures
        r matches Err(e) ==> !(e is StepInputForm),
        r matches Ok(x) ==> {
            let (h, d, s) = (x.0, x.2, x.0.chain_stores());
            &&& x.3.seen() is Some ==> request_slots.1 is Some
            &&& x.3.name() == h.states_name() && no_state_in(x.3.seen())
            &&& engine_ready(h, x.1, d, 0) && h.steps().schema() == made.0 && h.rule() == made.2
                && h.name().number == number.value()
            &&& units_fit(s, on.0.0@)
            &&& caches_right(s, on.0.0@, on.0.1@, on.1.spec_plans())
            &&& forall|q: int|
                0 <= q < on.1.spec_plans().len() ==> plan_covers_request_length(
                    (#[trigger] on.1.spec_plans()[q]).spec_table_places().cells@,
                    limits.2,
                )
            &&& retention_windows_valid(made.0, on.0.0@, on.3@, on.1.spec_plans())
            &&& d.emitter().numbers() == (EmitterLimits {
                max_live_requests: limits.0,
                queue_capacity: limits.1,
                max_request_tokens: limits.2,
                salt: limits.3,
            })
            &&& d.emitter().gate() == gate
            &&& d.emitter().limit() == limits.2 && d.emitter().submitted() == Map::<
                ReqId,
                ReqInput,
            >::empty()
        },
{
    let (schema, links, rule, leaves) = made;
    // The request slots have the pages: the engine has no memory of its own.
    let why = StepSchemaRefused::Engine {
        stores: on.0.0.len(),
        reads: schema.windows.len(),
        kinds: schema.values.len(),
    };
    let kept = links.kept.len();
    let opened = EngineHandle::<L::Ops, R>::open(
        schema,
        on.0.0.as_slice(),
        rule,
        number,
        (request_slots.0, PAGES_AT_FIRST, request_slots.1),
    );
    let mut handle = match opened {
        Some(h) => h,
        None => return Err(SessionRefused::Schema(why)),
    };
    check_cache_stores(&handle, (on.0.0.as_slice(), on.0.1.as_slice()), (on.1, on.2), limits.2)?;
    let width = handle.rule_ref().width_exec();
    let wide = if width == 0 {
        1
    } else {
        width
    };
    assert forall|q: int| 0 <= q < on.1.spec_plans().len() implies plan_cells_match_kind(
        handle.chain_stores(),
        on.0.0@,
        #[trigger] on.1.spec_plans()[q],
    ) by {
        reveal(caches_right);
    }
    check_retention_windows::<L::Ops, R, K::Unit>(
        &handle,
        on.0.0.as_slice(),
        on.3,
        wide,
        Ghost(on.1.spec_plans()),
    )?;
    let recurrent_states = match handle.take_recurrent_states_half() {
        Some(s) => s,
        None => return Err(SessionRefused::Schema(StepSchemaRefused::Taken)),
    };
    handle.states_agree(&recurrent_states);
    proof {
        reveal(units_since);
        assert(units_of(handle.pages()) is Some ==> request_slots.1 is Some);
    }
    let (live, queue, places, salt) = limits;
    let emit = Emitter::<R::ReqState, W>::new::<L::Ops, R>(
        handle.rule_ref(),
        live,
        queue,
        (places, salt),
        leaves,
        Ghost(gate),
    );
    let delivery = match handle.start_delivery(emit, links) {
        Some(d) => d,
        None => return Err(
            SessionRefused::Schema(StepSchemaRefused::Delivery { delivery_edge_count: kept }),
        ),
    };
    let policy = Decides::<P>::fresh(policy, Ghost(handle.name()));
    proof {
        let e = delivery.emitter();
        assert forall|q: ReqId| !#[trigger] e.request_is_served(q) by {
            if e.request_is_served(q) {
                e.lemma_live_admitted::<L::Ops, R>(&handle.rule(), q);
            }
        }
        let w = Served { m: Map::<ReqId, ReqSpec>::empty(), ..arbitrary::<Served>() };
        delivery.lemma_emit::<L::Ops, R>(
            &handle.outputs(),
            &handle.rule(),
            handle.steps().schema(),
            w,
        );
        assert(handle.outputs().table().dom() =~= Set::<u64>::empty());
        reveal(engine_ready);
    }
    Ok((handle, policy, delivery, recurrent_states))
}

/// What an open sees of its path: the view once the path was opened, and once the load was
/// submitted; the table state at both; the shape of each block table, the pages that its words may
/// name, and the depth; and the bytes that the load was given.
type OpenedPathStates<B, K> = (
    (PathView<B, K>, PathView<B, K>),
    (PathTables, PathTables),
    (Seq<(int, int)>, Seq<int>, nat),
    Seq<(u64, AllocationSourceBytes<'static>)>,
);

/// What an open saw of its path, together with `none`, a run without a step.
spec fn opened_with<B: Backend, K: HostKernel<B>>(
    x: OpenedPathStates<B, K>,
    none: Served,
) -> OpenedWith<B, K> {
    OpenedWith { path: x.0, tables: x.1, shape: x.2, given: x.3, none }
}

/// **A path that is open and loaded, over the verified startup `asked`**: what `opened` says of the
/// path and of its startup. `seen`: what the open saw of the path. `stores`: the stores and the
/// store of each cache.
#[verifier::opaque]
spec fn path_ready<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    path: PathParts<'a, L, R, F, B, K>,
    seen: OpenedPathStates<B, K>,
    asked: VerifiedStartup<'a, L, R, F, B, K>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> bool {
    let (p, x, o) = (path.view(), path.startup(), opened_with(seen, arbitrary()));
    let (d, raw, plans) = (asked.served().d(), asked.served().raw(), p.opened.0.spec_plans());
    &&& x.served() == asked.served() && x.opened_from() == asked.opened_from() && x.host_kernel()
        == asked.host_kernel()
    &&& x.step_rule() == asked.step_rule() && x.spec_rule_index() == asked.spec_rule_index()
    &&& x.spec_opened_plans().spec_checked_checkpoint()
        == asked.spec_opened_plans().spec_checked_checkpoint()
    &&& path.inv() && path_state(p, d) && verified(d, asked.served().pe()) && raw.den() == d
        && readout_facts(raw) && copies_ok(raw)
    &&& load_ints_ok(
        raw,
        asked.opened_from().load_plan,
        x.spec_opened_plans().spec_checked_checkpoint().facts(),
    ) && x.spec_opened_plans().spec_checked_checkpoint().plan()
        == asked.opened_from().load_plan as nat
    &&& leaf_ground(d, R::links(asked.step_rule().words())) && plans_right(p.opened.1.raw, plans)
    &&& open_gives(o.path.0, o.tables.0, o.shape.0, o.shape.1, o.shape.2)
    &&& pools_on_tables(p.pools, p.stores, o.shape.1)
    &&& load_asks(o.path.0, o.given)
    &&& load_gives(
        o.path,
        o.tables,
        InvocationSteps { steps: seq![StepId(0)], names: load_names() },
        Ok(()),
    )
    &&& path_later(o.path.1, p) && p.lists == o.path.1.lists && p.tables == o.path.1.tables
    &&& p.next == 1 && p.finished_records == 1 && p.in_flight.len() == 0 && p.landed.len() == 0
        && p.sides.live()
    &&& p.stores == stores && plans.len() == asked.spec_opened_plans().spec_plans().len()
    &&& forall|q: int|
        0 <= q < plans.len() ==> (#[trigger] plans[q]).spec_table_places()
            == asked.spec_opened_plans().spec_plans()[q].spec_table_places()
            && plans[q].spec_plan_invocation_kind()
            == asked.spec_opened_plans().spec_plans()[q].spec_plan_invocation_kind()
}

/// A path that is open and loaded, with what the open saw of it, and what a record of each plan
/// that copies writes.
type LoadedPath<'a, L, R, F, B, K> = (
    PathParts<'a, L, R, F, B, K>,
    Ghost<OpenedPathStates<B, K>>,
    CopyPlans,
);

/// **The path of a session**: checked against the sizes, opened over the devices, loaded, and
/// waited for. The bytes of the weights stay where the files have them, so the files are dropped
/// when the load is over.
fn open_path<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    startup: VerifiedStartup<'a, L, R, F, B, K>,
    files: Vec<CheckpointFile<F>>,
    devices: OpenedDevices<B>,
    sizes: PathSizes,
) -> (r: Result<LoadedPath<'a, L, R, F, B, K>, OpenFailure>)
    requires
        devices.d() == startup.served().d(),
        files@ == startup.opened_from().files && startup.spec_opened_plans().units_own(),
    ensures
        r matches Ok(x) ==> same_devices(devices.handles(), x.0.view().sides.devices()),
        r matches Err(e) ==> closed_or_fault(devices.handles(), e.1),
        r matches Ok(x) ==> x.2.over() == copies_over::<L>(
            x.0.view().opened.1.raw,
            x.0.view().opened.1.keys.parts,
            x.0.view().pools,
            x.0.view().stores,
        ),
        r matches Ok(x) ==> path_ready(
            x.0,
            x.1@,
            startup,
            (sizes.stores.0@, sizes.stores.1@.map_values(|s: usize| s as int)),
        ),
        r matches Ok(x) ==> {
            let p = x.0.view();
            p.depth == sizes.depth && p.sides.arena().limit() == sizes.limit && numbers_kept(
                p.tables,
            ) == numbers_asked(sizes.tables@)
        },
        r matches Err(e) ==> !(e.0 is StepInputForm),
{
    let ghost d = startup.served().d();
    let ghost numbers = numbers_asked(sizes.tables@);
    // The weights are a function of the model and the files, so the verified startup that the path
    // keeps has the same weights.
    startup.serves_files();
    startup.facts();
    let bytes = match startup.plans().checked_checkpoint().host_bytes(
        files.as_slice(),
        startup.pins(),
    ) {
        Some(v) => v,
        None => return Err(close_refused_devices(devices, Ghost(d), SessionRefused::Weights)),
    };
    proof {
        reveal(weight_buffers_match);
    }
    let (ready, copying) = match ReadyPath::check(startup, sizes) {
        Ok(x) => x,
        Err(why) => return Err(close_refused_devices(devices, Ghost(d), SessionRefused::Path(why))),
    };
    let ghost shape = (ready.shapes(), ready.table_page_counts(), ready.depth());
    let ghost devs = devices.handles();
    // From here on the devices are the path's, which closes them if it refuses.
    let mut path = match PathParts::open(ready, devices) {
        Ok(p) => p,
        Err(e) => return Err((SessionRefused::Path(e.why), e.teardown)),
    };
    let ghost (p0, t0) = (path.view(), path.table());
    proof {
        lemma_opened_idle(p0, t0, shape.0, shape.1, shape.2);
        path.lemma_view_opened();
    }
    let loaded = run_load::<L, R, F, B, K>(&mut path, bytes);
    proof {
        lemma_devices_trans(devs, p0.sides.devices(), path.view().sides.devices());
    }
    let (given, between) = match loaded {
        Ok(x) => x,
        Err(why) => {
            let ghost now = path.view().sides.devices();
            let ghost devs_held = path.view().sides.devices();
            path.mark_lost();
            let (ended, _) = path.close();
            proof {
                if ended is Ok {
                    lemma_rest_closes(devs_held, ended->Ok_0);
                }
            }
            proof {
                if ended is Ok {
                    lemma_closes_same(devs, now, ended->Ok_0);
                }
            }
            return Err((why, ended));
        },
    };
    path_facts::<L, R, F, B, K>(&path);
    path.startup_ref().serves_files();
    let ghost seen = ((p0, between@.0), (t0, between@.1), shape, given@);
    proof {
        lemma_later_parts(p0, between@.0);
        lemma_later_parts(between@.0, path.view());
        path.lemma_view_opened();
        reveal(path_ready);
        lemma_loaded_tables(
            (p0, between@.0),
            (t0, between@.1),
            shape,
            InvocationSteps { steps: seq![StepId(0)], names: load_names() },
        );
        lemma_tables_new(shape.0, shape.1);
        assert(numbers_kept(path.view().tables) =~= numbers);
    }
    Ok((path, Ghost(seen), copying))
}

/// `s` are new stores, of the kinds that the plans of `o` have, with units for them.
spec fn own_new<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: VerifiedStartup<'a, L, R, F, B, K>, s: StoresWithHistories<DriverListOf<L>>) -> bool {
    let (d, n) = (o.served().raw(), o.served().keys().parts);
    &&& s.right() && s.recorded_actions().len() == 0 && forall|m: u64| #[trigger]
        s.drivers().frontiers_at_most(m)
    &&& <L::Kinds as PlacedList>::fits(d, n, s.drivers().units())
    &&& s.plans()@.len() == d.plans@.len() && forall|q: int|
        0 <= q < d.plans@.len() ==> #[trigger] s.keeps(q) == units_per_request_by_store(
            <L::Kinds as PlacedList>::tables(d, n, q),
        )
}

/// **The library's own stores**, opened for the plans of `o`. The plan verifier found that every
/// kind of the library is kept, so these kinds are.
fn own_stores<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'a, L, R, F, B, K>) -> (r: Option<StoresWithHistories<DriverListOf<L>>>)
    ensures
        r matches Some(s) ==> own_new(*o, s),
{
    o.facts();
    let v = o.deployment();
    proof {
        L::lemma_kinds(v.raw(), v.keys().parts, arbitrary());
    }
    opened_stores::<L::Kinds>(v.data(), &v.key_forms().parts)
}

/// The library's own stores, and who has their units (`assign_units_to_request_slots`).
type OwnPlaced<L> = (StoresWithHistories<DriverListOf<L>>, StateStorage);

/// **The library's own stores for the request slots that `options` asks for**, over the `plans`
/// plans of `o`. Refused by name: a store too narrow for a step of `rule`, a store with fewer
/// places than there are request slots or than a record has batched requests, and what
/// `assign_units_to_request_slots` and `check_own_units` refuse. `resumes`: a request may be
/// preempted. `rounds`: the steps of an answer are rounds of a block. `input`: the stage of a
/// prompt's steps.
fn own_placed<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    o: &VerifiedStartup<'a, L, R, F, B, K>,
    rule: &R,
    options: &SessionOptions,
    (plans, resumes, rounds, input): (usize, bool, bool, u64),
) -> (r: Result<OwnPlaced<L>, SessionRefused>)
    requires
        plans == o.spec_opened_plans().spec_plans().len(),
    ensures
        r matches Ok(x) ==> own_new(*o, x.0) && storage_right(x.0, x.1, options.request_slots),
        r is Ok ==> no_pass_beside_rounds(o.spec_opened_plans(), rounds),
        r matches Err(e) ==> !(e is StepInputForm),
{
    let mut own = match own_stores::<L, R, F, B, K>(o) {
        Some(s) => s,
        None => return Err(SessionRefused::StoresNotOpened),
    };
    // Which plan a batched request with several steps to judge goes to is asked when it is
    // submitted (`check_plan`).
    if let Some(store) = own.first_narrow(rule.width_exec()) {
        return Err(SessionRefused::NoStatePerStep { kind: L::Kinds::kind_id(store) });
    }
    // A store that no plan has keeps no request out, and gives no number.

    if let Some((store, places)) = own.places() {
        // A request slot has a unit of the store for as long as a request has the slot. Beside all
        // of these, a record finds the units that it writes.
        let (largest, request_slots) = (
            largest_record(o, fewest_rows(options.sizes.tables.as_slice())),
            options.request_slots as u64,
        );
        let record = if request_slots > largest {
            request_slots
        } else {
            largest
        };
        if record > places {
            return Err(
                SessionRefused::StoreRoom { kind: L::Kinds::kind_id(store), record, places },
            );
        }
    }
    let ghost own0 = own;
    check_no_pass((o.plans(), plans), rounds)?;
    let runs = plans_that_run((o.plans(), plans));
    let stages = o.deployment().key_forms().plans.as_slice();
    check_prompts(&own, runs.as_slice(), (stages, input), rounds)?;
    let opened = assign_units_to_request_slots(
        &mut own,
        runs.as_slice(),
        rounds,
        options.request_slots,
    )?;
    if matches!(opened, StateStorage::StoreManaged) {
        let places = own.places().map(|x: (usize, u64)| (L::Kinds::kind_id(x.0), x.1));
        check_own_units(places, (options.sizes.depth, options.live), resumes)?;
    }
    proof {
        assert forall|m: u64| #[trigger] own.drivers().frontiers_at_most(m) by {
            assert(own0.drivers().frontiers_at_most(m));
        }
        assert forall|q: int| #[trigger] own.keeps(q) == own0.keeps(q) by {}
        assert(own_new(*o, own));
    }
    Ok((own, opened))
}

/// A startup that passed every check that needs no device, with what the checks made: its rule,
/// handed over, the graph and the links that were asked, the leaves that are kept for a request,
/// and the library's own stores.
struct CheckedOpening<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> {
    startup: VerifiedStartup<'a, L, R, F, B, K>,
    engine_rule: R,
    x: EngineOpenInputs,
    leaves: Vec<NodeIx>,
    own: OwnPlaced<L>,
}

/// **All checks of a startup that read no device**, in their order: the auxiliary inputs of
/// requests, the step schema, the GPUs, the fillers, the leaves and the library's own stores. The
/// first one that fails is the refusal.
fn check_opening<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    startup: VerifiedStartup<'a, L, R, F, B, K>,
    options: &SessionOptions,
    kind: coral_spec::model::value::WordKindData,
) -> (r: Result<CheckedOpening<'a, L, R, F, B, K>, SessionRefused>)
    ensures
        r matches Ok(c) ==> {
            let (o, x, l) = (c.startup, c.x, R::links(startup.step_rule().words()));
            &&& o.served() == startup.served() && o.step_rule() == startup.step_rule()
                && o.spec_rule_index() == startup.spec_rule_index() && o.host_kernel()
                == startup.host_kernel()
            &&& o.spec_opened_plans() == startup.spec_opened_plans() && o.opened_from()
                == startup.opened_from() && o.spec_step_facts() == startup.spec_step_facts()
            &&& c.engine_rule == startup.step_rule() && leaves_asked::<L::Ops, R>(
                c.engine_rule,
                c.leaves@,
            )
            &&& x.plan_count == o.spec_opened_plans().spec_plans().len() && x.links@ == l
                && x.for_clients@ == l && schema_links(x.schema) == step_graph_links(l)
            &&& x.schema.input_form.codec == TensorCodec::Int(kind) && nats(
                x.schema.input_form.shape@,
            ) == o.opened_from().row_shape
            &&& as_allowed(
                o.served().raw().devices@,
                options.sizes.depth as nat,
                l,
                options.multi_gpu_limits,
            )
            &&& own_new(o, c.own.0) && storage_right(c.own.0, c.own.1, options.request_slots)
        },
        r matches Err(e) ==> !(e is StepInputForm),
{
    if let Err(why) = check_values::<L, R, F, B, K>(
        &startup,
        startup.links(),
        options.sizes.host_cache.is_some(),
    ) {
        return Err(SessionRefused::Values(why));
    }
    let x = match check_engine_inputs::<L, R, F, B, K>(
        &startup,
        (options.sizes.stores.0.len(), options.sizes.stores.1.as_slice()),
        kind,
        options.remembered_aux_inputs,
    ) {
        Ok(x) => x,
        Err(why) => return Err(SessionRefused::Schema(why)),
    };
    let (startup, engine_rule) = match startup.take_rule() {
        (o, Some(r)) => (o, r),
        _ => return Err(SessionRefused::Schema(StepSchemaRefused::Taken)),
    };
    check_gpus::<L, R, F, B, K>(&startup, options.sizes.depth, &x.links, options.multi_gpu_limits)?;
    if let Err(why) = check_fillers::<L, R, F, B, K>(&startup, &engine_rule, &x.links, &x.schema) {
        return Err(SessionRefused::Filler(why));
    }
    let leaves = leaves_kept::<L, R, F, B, K>(&startup, &engine_rule, &x.links)?;
    let resumes = x.links.fed && x.links.input_first;
    let rounds = x.links.across != x.links.input_edge;
    let own = own_placed::<L, R, F, B, K>(
        &startup,
        &engine_rule,
        options,
        (x.plan_count, resumes, rounds, x.links.input_stage),
    )?;
    Ok(CheckedOpening { startup, engine_rule, x, leaves, own })
}

/// What verified startup says of its own plans (`VerifiedStartup::facts`).
spec fn startup_facts_hold<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(op: VerifiedStartup<'a, L, R, F, B, K>) -> bool {
    plans_opened::<F, L, B, K>(
        op.spec_opened_plans(),
        op.served(),
        op.host_kernel(),
        op.opened_from().load_plan as int,
        (op.opened_from().files, op.opened_from().pins),
        (
            R::links(op.step_rule().words()),
            leaf_shapes::<L::Ops, R>(op.step_rule(), op.opened_from().row_shape),
        ),
    )
}

/// **What `first_state` knows of the session that it makes**, beside its path, its engine and the
/// library's own stores. `none`: a run without a step.
spec fn first_known<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    none: Served,
    asked: VerifiedStartup<'a, L, R, F, B, K>,
) -> bool {
    let (h, rule, g) = (s.handle, asked.step_rule(), s.handle.steps().schema());
    let l = R::links(rule.words());
    &&& s.session_num == h.name().number && h.rule() == rule && schema_links(g) == step_graph_links(
        l,
    )
    &&& g.input_form.codec is Int && nats(g.input_form.shape@) == asked.opened_from().row_shape
    &&& s.fault is None && s.kinds@ == seq![SubmittedAs::Load] && s.ends@.len() == 0
        && super::preempt::none_preempted(s.runs)
    &&& s.gave@ == Map::<u64, Vec<(u64, usize)>>::empty() && s.begun@ == Map::<u64, usize>::empty()
    &&& none_ran(none) && none.d == asked.served().d() && none.sem == sem_of(asked.served().pe())
        && none.r.step_graph.group == h.steps().step_graph().group
    &&& s.table@ == table_next(
        none.m,
        record_below(h.steps().requests(), 1),
        h.steps().step_graph(),
        l,
    )
    &&& s.took@ == took_next(h.steps(), none, l, leaf_value_rules::<L::Ops, R>(rule), 1)
    &&& load_alone_read(s.reads)
    &&& s.intake.rule_index() == asked.spec_rule_index() && s.intake.session()
        == s.delivery.emitter().emitter_id()
    &&& s.intake.serves() == serves::<L::Ops, R>(
        terms_of(s.delivery.emitter(), h),
        asked.spec_rule_index(),
    )
    &&& s.intake.links() == l && s.intake.ledger() == h.steps().ledger()
    &&& s.request_buffers.inv() && s.request_buffers.uses().len() == 0 && s.last_picks.named()
        == Seq::<StepId>::empty() && s.passes@.len() == 0
    &&& s.copying_right()
}

/// The readouts once the load was waited for.
fn first_readouts() -> (x: Readouts)
    ensures
        load_alone_read(x) && x.collected() == 1,
{
    ReadoutCalls::new(1)
}

/// What a session is opened from: the verified startup that was asked, the stores with the store of
/// each cache, and the names of the gate.
type OpenedOf<'a, L, R, F, B, K> = (
    VerifiedStartup<'a, L, R, F, B, K>,
    (Seq<StoreShape>, Seq<usize>),
    (Loc, Loc),
);

/// A session, and the clients' end of its queue.
type FirstState<'a, P, L, R, F, B, K, W> = (
    ExecutionState<'a, P, L, R, F, B, K, W>,
    SubmissionSender<W>,
);

/// **The first state of a session**, over a path that is open and loaded and an engine that is new:
/// the load is record 0, and ran one step. `made`: the session's number, its number of buffer
/// parts, the index of its rule and the rule's links.
fn first_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    path: PathParts<'a, L, R, F, B, K>,
    seen: Ghost<OpenedPathStates<B, K>>,
    engine: EngineParts<Decides<P>, L::Ops, R, W>,
    own: (StoresWithHistories<DriverListOf<L>>, CopyPlans),
    made: (u64, u32, coral_spec::model::value::RuleIx, Links),
    Ghost(of): Ghost<OpenedOf<'a, L, R, F, B, K>>,
) -> (r: FirstState<'a, P, L, R, F, B, K, W>)
    requires
        path_ready(path, seen@, of.0, (of.1.0, of.1.1.map_values(|s: usize| s as int))),
        engine_ready(engine.0, engine.1, engine.2, 0) && own_new(of.0, own.0) && made.2
            == of.0.spec_rule_index() && made.3@ == R::links(of.0.step_rule().words()),
        own.1.over() == copies_over::<L>(
            path.view().opened.1.raw,
            path.view().opened.1.keys.parts,
            path.view().pools,
            path.view().stores,
        ),
        caches_right(engine.0.chain_stores(), of.1.0, of.1.1, of.0.spec_opened_plans().spec_plans())
            && units_fit(engine.0.chain_stores(), of.1.0),
        ({
            let (h, g) = (engine.0, engine.0.steps().schema());
            &&& engine.3.name() == h.states_name() && no_state_in(engine.3.seen()) && (
            engine.3.seen() is Some ==> own.0.follows(|c: StoreCell| None))
            &&& made.0 == h.name().number && h.rule() == of.0.step_rule() && schema_links(g)
                == step_graph_links(R::links(of.0.step_rule().words()))
            &&& g.input_form.codec is Int && nats(g.input_form.shape@)
                == of.0.opened_from().row_shape
        }),
    ensures
        r.0.holds() && r.0.running() && r.0.collected() == 1 && r.0.served_by(r.1)
            && r.0.intake.gate() == of.2,
        r.0.path == path && r.0.delivery == engine.2 && r.0.number() == made.0
            && r.0.engine().steps() == engine.0.steps(),
        engine_ready(r.0.handle, r.0.policy, r.0.delivery, 1),
{
    let (session_num, buffer_parts, row, links) = made;
    let ghost (asked, stores_v, gate) = of;
    let (mut handle, policy, delivery, recurrent_states) = engine;
    let (mut own, copying) = own;
    let ghost (served, rule) = (asked.served(), asked.step_rule());
    // A run without a step: what the first table and the load step's values are made from
    // (`steps::open::none_ran`).
    let ghost none = Served {
        d: served.d(),
        sem: sem_of(served.pe()),
        r: Run {
            step_graph: StepGraph { steps: Seq::empty(), ..handle.steps().step_graph() },
            ingress: IMap::<ValueId, Tensor>::empty(),
            engine_fed: ISet::<ValueId>::empty(),
            ..arbitrary::<Run>()
        },
        m: Map::<ReqId, ReqSpec>::empty(),
    };
    // The load is record 0, and runs one step.
    proof {
        lemma_engine_inv(handle, policy, delivery);
    }
    let ghost h0 = handle;
    handle.note_collected(1);
    proof {
        lemma_engine_noted((h0, handle), policy, delivery);
    }
    let ghost l = R::links(rule.words());
    let ghost terms = serves::<L::Ops, R>(terms_of(delivery.emitter(), handle), row);
    let aux_input_ledger = AuxiliaryInputLedger::new(links, handle.numbers());
    let (front, intake) = pair::<W>(
        row,
        aux_input_ledger,
        Ghost(terms),
        Ghost(delivery.emitter().emitter_id()),
        Ghost(gate),
    );
    let ghost kinds = seq![SubmittedAs::Load];
    let ghost table = table_next(
        none.m,
        record_below(handle.steps().requests(), 1),
        handle.steps().step_graph(),
        l,
    );
    let ghost took = took_next(handle.steps(), none, l, leaf_value_rules::<L::Ops, R>(rule), 1);
    // The load touches no store.
    let ghost own0 = own;
    own.skip(Ghost(1));
    let s = ExecutionState {
        session_num,
        path,
        reads: first_readouts(),
        handle,
        policy,
        delivery,
        intake,
        request_buffers: RequestBuffers::new(buffer_parts),
        last_picks: LastPicks::none(),
        own,
        copying,
        recurrent_states,
        begun: NumberMap::new(),
        gave: NumberMap::new(),
        runs: super::preempt::Runs::none(),
        fault: None,
        ends: Vec::new(),
        late: Vec::new(),
        passes: Vec::new(),
        kinds: super::record_kinds::InvocationKinds::new(Ghost(kinds)),
        table: Ghost(table),
        took: Ghost(took),
    };
    // What verified startup found of the stores' tables, for the path's own startup.
    s.path.startup_ref().facts();
    proof {
        assert(path_ready(
            s.path,
            seen@,
            asked,
            (stores_v.0, stores_v.1.map_values(|s: usize| s as int)),
        )) by {
            reveal(path_ready);
        }
        lemma_first_holds::<P, L, R, F, B, K, W>(s, (seen@, none), own0, asked, stores_v);
    }
    (s, front)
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
    /// **Opens the session over a startup and devices that are open for it, runs the load record,
    /// and makes the clients' queue.**
    pub(super) fn open(
        startup: VerifiedStartup<'a, L, R, F, B, K>,
        files: Vec<CheckpointFile<F>>,
        devices: OpenedDevices<B>,
        policy: P::Config,
        options: SessionOptions,
        Ghost(gate): Ghost<(Loc, Loc)>,
    ) -> (r: SessionCreation<Self, W>)
        requires
            devices.d() == startup.served().d(),
            files@ == startup.opened_from().files,
            startup.spec_opened_plans().units_own(),
        ensures
            open_right(startup, devices.handles(), options, r),
            r matches Ok(x) ==> x.0.intake.gate() == gate && x.0.delivery.emitter().gate()
                == gate.0,
    {
        proof {
            reveal(open_right);
        }
        let ghost d = startup.served().d();
        let kind = match options.codec {
            TensorCodec::Int(k) => k,
            _ => return Err(
                close_refused_devices(devices, Ghost(d), SessionRefused::StepInputForm),
            ),
        };
        Self::open_rows(startup, files, devices, policy, options, kind, Ghost(gate))
    }

    /// **[`ExecutionState::open`] for step inputs whose integers have the format `kind`.** It says
    /// of a refusal only what the refusal is, so `open_right` is revealed only once, in `open`.
    fn open_rows(
        startup: VerifiedStartup<'a, L, R, F, B, K>,
        files: Vec<CheckpointFile<F>>,
        devices: OpenedDevices<B>,
        policy: P::Config,
        options: SessionOptions,
        kind: coral_spec::model::value::WordKindData,
        Ghost(gate): Ghost<(Loc, Loc)>,
    ) -> (r: SessionCreation<Self, W>)
        requires
            devices.d() == startup.served().d() && options.codec == TensorCodec::Int(kind),
            files@ == startup.opened_from().files,
            startup.spec_opened_plans().units_own(),
        ensures
            r is Ok ==> open_right(startup, devices.handles(), options, r),
            r matches Ok(x) ==> x.0.intake.gate() == gate && x.0.delivery.emitter().gate()
                == gate.0,
            r matches Err(e) ==> closed_or_fault(devices.handles(), e.1) && !(e.0 is StepInputForm),
    {
        let ghost d = startup.served().d();
        let ghost devs = devices.handles();
        let rule = startup.row();
        let ghost asked = startup;
        // Before the weights are read. There is one place that refuses, and it closes the devices.
        let c = match check_opening::<L, R, F, B, K>(startup, &options, kind) {
            Ok(c) => c,
            Err(why) => return Err(close_refused_devices(devices, Ghost(d), why)),
        };
        let (startup, engine_rule, x, leaves, (own, opened)) = (
            c.startup,
            c.engine_rule,
            c.x,
            c.leaves,
            c.own,
        );
        let session_num = options.session.get();
        let (stores, limits) = (
            &options.sizes.stores,
            (options.live, options.queue, options.max_request_tokens, options.salt),
        );
        // With places in the host's memory there is one more request slot: it holds what a copy
        // takes there, and no request ever has it.
        let places = if options.sizes.host_cache.is_some() {
            options.request_slots.saturating_add(1)
        } else {
            options.request_slots
        };
        let engine = open_engine::<P, L, R, B, K, W>(
            (x.schema, x.links, engine_rule, leaves),
            (stores, startup.plans(), x.plan_count, options.retained_steps_by_store.as_slice()),
            policy,
            options.session,
            limits,
            (places, opened.of_request_slots()),
            Ghost(gate.0),
        );
        let engine = match engine {
            Ok(e) => e,
            Err(why) => return Err(close_refused_devices(devices, Ghost(d), why)),
        };
        let ghost stores_v = (options.sizes.stores.0@, options.sizes.stores.1@);
        let (path, seen, copying) = open_path::<L, R, F, B, K>(
            startup,
            files,
            devices,
            options.sizes,
        )?;
        proof {
            assert(path_ready(
                path,
                seen@,
                asked,
                (stores_v.0, stores_v.1.map_values(|s: usize| s as int)),
            )) by {
                reveal(path_ready);
            }
        }
        let (s, front) = first_state::<P, L, R, F, B, K, W>(
            path,
            seen,
            engine,
            (own, copying),
            (session_num, x.buffer_parts, rule, x.for_clients),
            Ghost((asked, stores_v, gate)),
        );
        proof {
            lemma_open_right::<P, L, R, F, B, K, W>(s, front, seen@, asked, devs, options);
        }
        Ok((s, front))
    }
}

} // verus!
#[cfg(test)]
mod windows_tests;

#[cfg(test)]
mod tests;

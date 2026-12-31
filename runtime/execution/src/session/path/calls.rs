//! **The contracts of the path's calls**, as named statements about the path before a call (`p0`)
//! and after it (`p1`). The files that implement a call state its `requires` and `ensures` with
//! these. `send_record`, which both `load_weights` and `submit` use, has its contract in `send`.
//!
//! Every call but `open` requires `PathParts::inv` and ensures it again, after Ok and after Err. An
//! Err of `load_weights`, `submit`, `wait_oldest` or `read_outbox` ends the path for good.
//! `close(self)` returns the path unchanged, for the proofs (`r.1@ == self`), after Ok and after
//! Err.
//!
//! A path that has ended does nothing: each of those four calls returns Err at once and changes
//! nothing (`ended_stays`). The bodies of these statements are open to the path's own files.
//! Outside, a proof reads them through the path's lemmas.
//!
//! `submit_gives` says that the records of a table update run no step, and that each sent its run
//! to every GPU's copy by an update plan of its length (`input_runs_shown`). For the updates that
//! were noted, the invariant keeps this too (`update_given`).
#[cfg(verus_keep_ghost)]
use crate::session::path::each_table::{
    lemma_tables_new, lemma_tables_same, noted_all, tables_later, initial_table_notes,
    updates_given,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::{path_state, read_back, sent_whole, table_kept};
#[cfg(verus_keep_ghost)]
use crate::session::path::view::{KeptSides, PathTables, PathView};
use crate::session::path::PathParts;
#[cfg(verus_keep_ghost)]
use crate::session::path::{
    covered::{fixed_of, sides_right, sides_tied},
    host_cache_slot_changes::host_cache_table_right,
    prepare::ready_for,
    take::PlanTakes,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::{InFlightSubmission, PathFault};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::Names;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::inbox_given::inbox_given,
    crate::session::host_read::listed_read,
    crate::session::opened::leaf_shapes,
    crate::session::opened_ok::ctx_of,
    crate::session::opened_plans::PlanOpened,
    crate::session::control::record_works::part_of,
    crate::session::homes::fixed::bases_in_order,
    crate::session::homes::opened::AllocationSourceBytes,
    crate::session::path::ends::{handed_later, lemma_handed_one},
    crate::session::path::outs::steps_in_flight,
    crate::session::path::send::all_weights_given,
    crate::session::pinned_ingress::{loaded_weights, LoadedWeights},
    coral_runtime_table_checks::frame_names::frame_names,
    coral_runtime_table_checks::staged_facts::kept_block::step::{
        block_belongs_to_side, input_runs_shown, late_tokens_given,
    },
    coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys,
    coral_graph_ir::data::reference_node_id,
    coral_runtime_plugin::plugin::step_rule::plain_place,
    coral_runtime_table_checks::staged_facts::record_check::InboxPart,
    coral_runtime_table_checks::staged_facts::record_group::{
        all_runs, all_vouched, fed_given, judged_for, step_checked, CheckedStepInvocations,
        StepInvocationsFault, CheckedStep,
    },
    crate::session::control::planned::exits_of,
    coral_runtime_runner::runner::plan_meet::read_of,
    coral_runtime_runner::runner::record::between::{grew, lemma_grew_same, listed_events},
    coral_runtime_runner::runner::record::kept::LoggedHostRead,
    coral_runtime_runner::runner::record::{occurrence, EventWork},
    coral_runtime_runner::runner::record::reads_planned::read_planned,
    crate::session::opened_ok::top_ints_of,
    coral_plan_analysis::args::ints_den,
    coral_plan_ir::data::FrameData,
    coral_spec::execution::plan_verifier::buffer_span,
    coral_spec::execution::memory::{Args, ParamId},
    coral_runtime_plugin::plugin::backend::{frame_args, DevRange, InvocationFrame},
    coral_runtime_plugin::plugin::host::{HostReadBytes, ReadOf},
    coral_spec::execution::run::written::SubmittedInvocation,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::run::{ref_lt, EventRef},
};

pub mod given;
pub mod opened;
pub mod waited;

verus! {

// ---------------------------------------------------------------- What a caller says of a record
/// Which steps an invocation runs, and the step that each key of its block stands for. The caller
/// chooses both, not the path.
pub ghost struct InvocationSteps {
    /// The steps.
    pub steps: Seq<StepId>,
    /// The names.
    pub names: Names,
}

/// How a checked step is submitted. The invocations of its table update need nothing from a caller,
/// since they run no step.
pub struct TokenInvocationTarget {
    /// The plan of the step's record.
    pub plan: usize,
    /// Its steps.
    pub steps: Ghost<InvocationSteps>,
}

/// A record that runs no step: only the load key names a step, the load's.
// verus-lint: allow(no-new-open-spec): one constructor
pub open(super) spec fn no_step_record_keys() -> InvocationSteps {
    InvocationSteps { steps: Seq::empty(), names: frame_names(Seq::empty(), StepId(0)) }
}

// ---------------------------------------------------------------- The path between calls
impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **The path between two calls**: its groups hold (`path_state`). There is a table state
    /// exactly while the path is live, and it is the one that the last noted update left. What
    /// startup computed for every plan is right.
    // verus-lint: allow(no-new-open-spec): three clauses, each a name
    pub open(super) spec fn inv(&self) -> bool {
        &&& path_state(self.view(), self.startup.served().d())
        &&& table_kept(self.table, self.sides.live(), self.notes@.tables)
        &&& self.ready()
    }

    /// **How the view relates to verified startup**: the opened plans with what they were opened
    /// from, and what startup fixed for the weights.
    pub proof fn lemma_view_opened(&self)
        ensures
            self.view().host.0 == self.startup().host_kernel(),
            self.view().opened == (
                self.startup().spec_opened_plans(),
                ctx_of(
                    self.startup().served(),
                    self.startup().opened_from().load_plan,
                    (
                        R::links(self.startup().step_rule().words()),
                        leaf_shapes::<L::Ops, R>(
                            self.startup().step_rule(),
                            self.startup().opened_from().row_shape,
                        ),
                    ),
                ),
            ),
            self.view().load == loaded_weights(
                self.startup().spec_opened_plans().spec_checked_checkpoint(),
                self.startup().opened_from().files,
            ),
    {
        reveal(PathParts::view);
    }

    /// What startup computed for every plan for its records.
    pub closed spec fn spec_host_requirements(&self) -> Seq<PlanTakes> {
        self.takes@
    }

    /// The memory with which the path writes each plan's blocks belongs to that plan
    /// (`covered::sides_right`). What it keeps of the host cache slots is right
    /// (`host_cache_slot_changes::host_cache_table_right`). The places that the sides tie to the
    /// steps' places follow the step rule (`covered::sides_tied`).
    pub closed spec fn block_sides_and_cache_valid(&self) -> bool {
        &&& sides_right(self.view().opened, self.view().writers, self.covered)
            && host_cache_table_right(self.host_cache_slots.by_gpu@, self.view())
        &&& sides_tied::<L::Ops, R>(self.startup.step_rule(), self.view().fixed)
    }

    /// **The places that the sides tie to the steps' places follow the step rule**, for the
    /// session, which gives the values (`runs_match_leaves`).
    pub proof fn lemma_tied(&self)
        requires
            self.inv(),
        ensures
            forall|q: int, j: int|
                0 <= q < self.view().fixed.len() && self.view().fixed[q] is Some && 0 <= j
                    < self.view().fixed[q]->0.tied().len() ==> plain_place::<L::Ops, R>(
                    self.startup().step_rule(),
                    reference_node_id((#[trigger] self.view().fixed[q]->0.tied()[j]).0),
                ),
    {
        reveal(PathParts::view);
        reveal(sides_tied);
    }

    /// **The invariant in terms of the view, the table state and what startup computed for every
    /// plan**, for a proof outside the path.
    pub proof fn lemma_inv_view(&self)
        ensures
            self.inv() == {
                let p = self.view();
                &&& path_state(p, self.startup().served().d())
                &&& table_kept(self.table(), p.sides.live(), p.tables)
                &&& ready_for(p, self.spec_host_requirements())
                    && self.block_sides_and_cache_valid()
            },
    {
        reveal(PathParts::view);
    }
}

/// **What no call changes**: the logs and the lists only grow, what was fixed at startup stays, and
/// a path that has ended stays ended.
#[verifier::opaque]
pub open(super) spec fn path_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
) -> bool {
    &&& grew(p0.sides, p1.sides) && p1.sides.arena() == p0.sides.arena() && (p1.sides.live()
        ==> p0.sides.live())
    &&& forall|j: int|
        0 <= j < p0.sides.hosts().len() ==> (#[trigger] p0.sides.hosts()[j]).ran().is_prefix_of(
            p1.sides.hosts()[j].ran(),
        )
    &&& p1.comms == p0.comms && p1.graphs == p0.graphs && p1.replays == p0.replays
        && p1.side_indices == p0.side_indices && p1.host == p0.host && p1.opened == p0.opened
    &&& p1.update == p0.update && p1.writers == p0.writers && p1.fixed == p0.fixed && p1.shapes()
        == p0.shapes() && tables_later(p0.tables, p1.tables)
    &&& p1.load == p0.load && p1.pools == p0.pools && p1.stores == p0.stores && p1.depth == p0.depth
    &&& p0.lists.0.is_prefix_of(p1.lists.0) && p0.lists.1.is_prefix_of(p1.lists.1)
        && p0.lists.2.is_prefix_of(p1.lists.2)
    &&& p1.homes.at_open() == p0.homes.at_open() && p1.homes.allocation_ranges_of_plans()
        == p0.homes.allocation_ranges_of_plans()
    &&& p0.homes.log().is_prefix_of(p1.homes.log()) && p0.names.names().is_prefix_of(
        p1.names.names(),
    ) && p1.names.start() == p0.names.start()
    &&& p0.names.loaded() ==> p1.names.loaded()
    &&& forall|k: int|
        0 <= k < p0.lists.0.len() ==> #[trigger] (p1.placed.invocation_homes)(k) == (
        p0.placed.invocation_homes)(k)
    &&& p0.next <= p1.next && p0.finished_records <= p1.finished_records && handed_later(
        p0.finished_at_submission,
        p1.finished_at_submission,
        p0.finished_records,
    )
}

/// `path_later` is reflexive.
pub proof fn lemma_later_same<B: Backend, K: HostKernel<B>>(p: PathView<B, K>)
    requires
        p.sides.inv(),
    ensures
        path_later(p, p),
{
    reveal(path_later);
    lemma_tables_same(p.tables);
    lemma_handed_one(p.finished_at_submission, p.finished_records);
    lemma_grew_same(p.sides);
    assert forall|j: int| 0 <= j < p.sides.hosts().len() implies (
    #[trigger] p.sides.hosts()[j]).ran().is_prefix_of(p.sides.hosts()[j].ran()) by {}
}

/// **A path that has ended does nothing**: a call on it is refused before any vendor call, and
/// leaves it as it was.
#[verifier::opaque]
pub open(super) spec fn ended_stays<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    table: PathTables,
    err: bool,
) -> bool {
    !p.0.sides.live() ==> err && p.1 == p.0 && table is None
}

/// The last record of each submission in flight, oldest first.
// verus-lint: allow(no-new-open-spec): one map
pub open(super) spec fn lasts_of<B: Backend>(out: Seq<InFlightSubmission<B>>) -> Seq<nat> {
    out.map_values(|x: InFlightSubmission<B>| x.last as nat)
}

/// **The tables are unchanged, or gone**: a call that fails ends the path.
// verus-lint: allow(no-new-open-spec): one choice, which the session reads
pub open spec fn tables_stay(was: PathTables, now: PathTables) -> bool {
    now is Some ==> now == was
}

// ---------------------------------------------------------------- open
/// **A path that was just opened**: it is live, and nothing was submitted, named or seen. `shapes`:
/// for each block table, its number of rows and the entries of a row. `pools`: for each, how many
/// pages its words may name, which is the number of units of its store. The path bounds every noted
/// word by it, so with another number it would accept a word that is no page of the store.
#[verifier::opaque]
pub open(super) spec fn open_gives<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    table: PathTables,
    shapes: Seq<(int, int)>,
    pools: Seq<int>,
    depth: nat,
) -> bool {
    &&& p.sides.live() && p.next == 0 && p.finished_records == 0 && p.ends.steps is None
        && p.ends.copies is None && p.depth == depth && depth >= 1
    &&& p.lists.0.len() == 0 && p.lists.1.len() == 0 && p.lists.2.len() == 0 && p.in_flight.len()
        == 0 && p.landed.len() == 0
    &&& p.names.names().len() == 0 && !p.names.loaded() && p.tables == initial_table_notes(
        shapes,
        pools,
    )
    &&& table matches Some(t) && t.submitted().len() == p.tables.len() && forall|i: int|
        0 <= i < p.tables.len() ==> #[trigger] t.submitted()[i] is None
}

/// Control: a path that bounds its pages by 1000, for a session with a pool of 64, is not one that
/// `open` returns.
proof fn lemma_other_pool_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    table: PathTables,
    shape: (int, int),
    depth: nat,
)
    requires
        p.tables.len() == 1 && p.tables[0].page_count == 1000,
    ensures
        !open_gives(p, table, seq![shape], seq![64int], depth),
{
    reveal(open_gives);
    lemma_tables_new(seq![shape], seq![64int]);
    assert(initial_table_notes(seq![shape], seq![64int])[0].page_count == seq![64int][0]);
}

// ---------------------------------------------------------------- What a submission puts on the
// list
/// **The records that a call put on the list are those that it was given, in order**: `u` for the
/// block tables, each of an update plan of `opened` and running no step, then one of plan `plan`
/// with `steps`. After Ok all of them are there. After an error a first part of them is there, or
/// none, and the last one may have been submitted only in part.
#[verifier::opaque]
pub open(super) spec fn records_added<U>(
    opened: Seq<PlanOpened<U>>,
    l0: Seq<SubmittedInvocation>,
    l1: Seq<SubmittedInvocation>,
    u: nat,
    plan: int,
    steps: InvocationSteps,
) -> bool {
    &&& l0.is_prefix_of(l1) && l1.len() <= l0.len() + u + 1
    &&& forall|i: int|
        l0.len() <= i < l1.len() && i < l0.len() + u ==> {
            &&& (#[trigger] l1[i]).steps == no_step_record_keys().steps && l1[i].names
                == no_step_record_keys().names
            &&& l1[i].plan < opened.len()
                && opened[l1[i].plan as int].spec_plan_invocation_kind() is Update
        }
    &&& l1.len() == l0.len() + u + 1 ==> l1.last().plan == plan && l1.last().steps == steps.steps
        && l1.last().names == steps.names
}

/// **Record `k` of the list is what the caller gave**: the plan, its integers, its steps and names,
/// and for each part of its block a host unit that reads the part's bytes. Its frame has one base
/// for each buffer of the plan, and no other. That `plan` is a plan of verified startup follows
/// from `records_added`, which stands beside this in `submit_gives`. This does not say how much of
/// the record was submitted, so it also holds for one that failed part way.
// verus-lint: allow(bytes): the block is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open(super) spec fn record_given<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    k: int,
    plan: int,
    ints: Seq<i64>,
    steps: InvocationSteps,
    block: (Seq<InboxPart>, Seq<u8>),
) -> bool {
    let (x, s) = (p.lists.0[k], p.lists.2[k]);
    &&& 0 <= k < p.lists.0.len() && k < p.lists.2.len() && x.k == k
    &&& s == (SubmittedInvocation {
        steps: steps.steps,
        plan: plan as nat,
        args: frame_args(x.frame),
        names: steps.names,
    })
    &&& frame_args(x.frame).ints == ints_den(ints) && bases_in_order(
        p.opened.1.raw.plans@[plan].frame,
        x.frame,
    )
    &&& inbox_given(x.frame, x.ws, block.0, block.1)
}

/// Control: a record whose frame has one entry more than its plan has buffers is refused.
proof fn lemma_other_base_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    k: int,
    plan: int,
    ints: Seq<i64>,
    steps: InvocationSteps,
    block: (Seq<InboxPart>, Seq<u8>),
)
    requires
        p.lists.0[k].frame.bases@.len() == p.opened.1.raw.plans@[plan].frame.buffers@.len() + 1,
    ensures
        !record_given(p, k, plan, ints, steps, block),
{
    reveal(record_given);
    reveal(bases_in_order);
}

/// **What a record was given stays true**: it is read from the record's entries in the lists, which
/// no call changes.
pub(crate) proof fn lemma_given_stays<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    k: int,
    plan: int,
    ints: Seq<i64>,
    steps: InvocationSteps,
    block: (Seq<InboxPart>, Seq<u8>),
)
    requires
        path_later(p0, p1),
        record_given(p0, k, plan, ints, steps, block),
    ensures
        record_given(p1, k, plan, ints, steps, block),
{
    reveal(path_later);
    reveal(record_given);
    assert(p1.lists.0[k] == p0.lists.0[k] && p1.lists.2[k] == p0.lists.2[k]);
}

// ---------------------------------------------------------------- load
/// What `load_weights` requires besides the invariant, for a live path without a record: every
/// weight of the load plan by its host buffer, whole and once, and nothing else. No call checks the
/// bytes at run time: the session takes them from the files with which it was opened.
#[verifier::opaque]
pub open(super) spec fn load_asks<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
) -> bool {
    p.sides.live() && p.next == 0 ==> {
        &&& all_weights_given(p.load, weights)
        &&& forall|n: int|
            0 <= n < weights.len() ==> exists|x: int|
                0 <= x < p.load.facts.len() && (#[trigger] p.load.facts[x]).0.0 == (
                #[trigger] weights[n]).0
    }
}

/// `src` lies in the bytes of a weight at its buffer, and `from` are the bytes there.
// verus-lint: allow(bytes): the source is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open(super) spec fn reads_weight_part(
    load: LoadedWeights,
    frame: InvocationFrame,
    src: DevRange,
    from: Seq<u8>,
) -> bool {
    exists|x: int|
        0 <= x < load.facts.len() && part_of(
            frame,
            (#[trigger] load.facts[x]).0.0 as u64,
            load.facts[x].1,
            src,
            from,
        )
}

/// **The load reads weights or zeros**: each host unit of its record reads a part of a weight, or
/// bytes that are all zero, such as the first contents of the block tables' copies.
#[verifier::opaque]
pub open(super) spec fn load_fills(
    load: LoadedWeights,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
) -> bool {
    forall|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).work is Host ==> reads_weight_part(
            load,
            frame,
            ws[i].work->Host_from.range(),
            ws[i].work->Host_from@,
        ) || forall|n: int|
            0 <= n < ws[i].work->Host_from@.len() ==> #[trigger] ws[i].work->Host_from@[n] == 0
}

/// Control: a load is refused if one of its units fills a table's inbox with bytes that are not all
/// zero and are not part of a weight.
proof fn lemma_filled_inbox_refused(load: LoadedWeights, frame: InvocationFrame, ws: Seq<EventWork>)
    requires
        ws.len() > 0 && ws[0].work is Host,
        ws[0].work->Host_from@.len() > 0 && ws[0].work->Host_from@[0] == 0xff,
        !reads_weight_part(load, frame, ws[0].work->Host_from.range(), ws[0].work->Host_from@),
    ensures
        !load_fills(load, frame, ws),
{
    reveal(load_fills);
    assert(ws[0].work is Host);
}

/// **Every weight fits its buffer**: at the integers `ints`, the buffer of each entry fact has room
/// for all the fact's bytes. So buffers that do not overlap have weights that do not overlap, and a
/// weight is never what a table's inbox reads.
#[verifier::opaque]
pub open(super) spec fn weights_fit(f: FrameData, ints: Seq<i64>, load: LoadedWeights) -> bool {
    forall|x: int, args: Args|
        #![trigger load.facts[x], buffer_span(args, f.den(), f.buffers@[load.facts[x].0.0 as int].den())]
        0 <= x < load.facts.len() && args.ints == ints_den(ints) ==> load.facts[x].0.0
            < f.buffers@.len() && (buffer_span(
            args,
            f.den(),
            f.buffers@[load.facts[x].0.0 as int].den(),
        ) matches Some((lo, hi)) && load.facts[x].1.len() <= hi - lo)
}

/// **What `load_weights` returns**: record 0 is submitted, with every weight of the load plan by
/// its host buffer and zeros for its other sources. A second load is refused, and the path ends.
/// The record runs with each parameter at the top of its range, on a frame with one base for each
/// of the plan's buffers. That the bytes are the weights' is a premise of `load_weights`, not
/// something that it checks.
#[verifier::opaque]
pub open(super) spec fn load_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    steps: InvocationSteps,
    r: Result<(), PathFault>,
) -> bool {
    let (p0, p1) = p;
    &&& path_later(p0, p1) && ended_stays(p, tables.1, r is Err) && records_added(
        p0.opened.0.spec_plans(),
        p0.lists.2,
        p1.lists.2,
        0,
        p0.opened.1.load_plan,
        steps,
    )
    &&& p1.tables == p0.tables && p1.lists.1 == p0.lists.1 && p1.landed == p0.landed
        && p1.finished_records == p0.finished_records
    &&& p1.sides.live() == (r is Ok)
    &&& r is Ok ==> {
        &&& p0.next == 0 && p0.lists.2.len() == 0 && p1.next == 1 && p1.lists.2.len() == 1
            && sent_whole(p1.lists.0, 0) && p1.names.loaded()
        &&& tables.1 == tables.0 && lasts_of(p1.in_flight) == seq![0nat]
        &&& load_fills(p1.load, p1.lists.0[0].frame, p1.lists.0[0].ws)
        &&& frame_args(p1.lists.0[0].frame).ints == ints_den(
            top_ints_of(p1.opened.1.raw.plans@[p1.opened.1.load_plan].frame),
        )
        &&& bases_in_order(p1.opened.1.raw.plans@[p1.opened.1.load_plan].frame, p1.lists.0[0].frame)
        &&& weights_fit(
            p1.opened.1.raw.plans@[p1.opened.1.load_plan].frame,
            top_ints_of(p1.opened.1.raw.plans@[p1.opened.1.load_plan].frame),
            p1.load,
        )
    }
}

/// Control: a load is refused if its record has another value for parameter `i` than the top of the
/// range, even one within the range.
proof fn lemma_load_other_int_refused<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    steps: InvocationSteps,
    i: nat,
)
    requires
        ({
            let ps = p.1.opened.1.raw.plans@[p.1.opened.1.load_plan].frame.params@;
            let ints = frame_args(p.1.lists.0[0].frame).ints;
            i < ps.len() && ints[ParamId(i)] != ps[i as int].1
        }),
    ensures
        !load_gives(p, tables, steps, Ok(())),
{
    reveal(load_gives);
    let top = top_ints_of(p.1.opened.1.raw.plans@[p.1.opened.1.load_plan].frame);
    assert(ints_den(top)[ParamId(i)] == top[i as int]);
}

/// **The one record of a load has the steps and the names that it was given.**
pub proof fn lemma_load_listed<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    steps: InvocationSteps,
)
    requires
        load_gives(p, tables, steps, Ok(())),
    ensures
        p.1.lists.2.len() == 1 && p.1.lists.2[0].steps == steps.steps && p.1.lists.2[0].names
            == steps.names,
{
    reveal(load_gives);
    reveal(records_added);
    assert(p.1.lists.2.last() == p.1.lists.2[0]);
}

// ---------------------------------------------------------------- build
/// **The runs of `g` agree with the leaves**, for the inputs of plan `plan` except the late tokens
/// (`input_runs_shown`). The session proves it, and nothing checks it at run time.
#[verifier::opaque]
pub open spec fn runs_match_leaves(p: KeptSides, plan: int, g: CheckedStep) -> bool {
    0 <= plan < p.0.len() && plan < p.1.len() ==> (p.0[plan] matches Some(s) ==> (
    p.1[plan] matches Some(w) ==> input_runs_shown(s, w, g)))
}

/// The same for the late tokens.
#[verifier::opaque]
pub open spec fn late_tokens_match_leaves(p: KeptSides, plan: int, g: CheckedStep) -> bool {
    0 <= plan < p.0.len() && plan < p.1.len() ==> (p.0[plan] matches Some(s) ==> (
    p.1[plan] matches Some(w) ==> late_tokens_given(s, w, g)))
}

/// Both, for a record of tokens. For a record of one request: its list agrees with the leaves.
// verus-lint: allow(no-new-open-spec): two premises, read as stated
pub open spec fn numbers_match_leaves<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    g: CheckedStep,
    plan: int,
) -> bool {
    match *g.keys {
        InvocationKeys::Tokens(_) => runs_match_leaves(p.kept_sides(), plan, g)
            && late_tokens_match_leaves(p.kept_sides(), plan, g),
        InvocationKeys::Last(_) => g.leaves.listed(),
    }
}

/// What `build` requires besides the invariant. The path makes `g` from what the session chose and
/// from the plan's own places (`rows_of`, in `build`), so it is no premise that the places are the
/// plan's.
// verus-lint: allow(no-new-open-spec): premises, read as stated
pub open(super) spec fn build_asks<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    g: CheckedStep,
    plan: int,
) -> bool {
    &&& 0 <= plan < p.opened.0.spec_plans().len()
    &&& g.keys.wf() && g.leaves.wf() && g.uploads.wf() && fed_given(g) && numbers_match_leaves(
        p,
        g,
        plan,
    )
}

/// **What `build` returns**: a step that was checked against the current table. Nothing is
/// submitted, and the path's view is unchanged. The buffer that the path lends is not part of the
/// view.
#[verifier::opaque]
pub open(super) spec fn build_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    g: CheckedStep,
    r: Result<CheckedStepInvocations, StepInvocationsFault>,
) -> bool {
    &&& p.1 == p.0 && tables.1 == tables.0
    &&& r matches Ok(c) ==> {
        &&& judged_for(c.record(), g) && step_checked(c.record(), c.updates(), c.tables())
        &&& tables.0 matches Some(t) && c.checked_against_tables(t)
        &&& block_belongs_to_side(c.record(), p.0.fixed)
    }
}

// ---------------------------------------------------------------- submit
/// What `submit` requires besides the invariant: the step was checked against the current table,
/// and fewer than `depth` submissions that use the steps' slots are in flight. The session refuses
/// by name before that. The record's block must also be one that can return to its plan, where the
/// next record takes it.
// verus-lint: allow(no-new-open-spec): three premises, read as stated
pub open(super) spec fn submit_asks<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    table: PathTables,
    c: CheckedStepInvocations,
) -> bool {
    &&& table matches Some(t) ==> c.checked_against_tables(t)
    &&& block_belongs_to_side(c.record(), p.fixed)
    &&& p.sides.live() ==> steps_in_flight(p.in_flight) < p.depth
}

/// `e` is the runner's error for record `k`: the record is on the list, as far as it was submitted.
// verus-lint: allow(no-new-open-spec): one variant and its number
pub open spec fn reached(e: PathFault, k: int) -> bool {
    e matches PathFault::Submit { record, .. } && record == k
}

/// **What an error says about record `k`**: `Submit` with its number if the record reached the
/// runner, any other error if it did not.
// verus-lint: allow(no-new-open-spec): one choice
pub open(super) spec fn fault_says(e: PathFault, sent: bool, k: int) -> bool {
    if sent {
        reached(e, k)
    } else {
        !(e is Submit)
    }
}

/// **What `submit` returns**: each changed run of each table is a record of its own, table by
/// table, and then comes the step's record. If all of them were submitted, the updates are noted
/// (`noted_all`) and the table state is updated. Each run on the list was sent right
/// (`updates_given`), whether it was noted or not, and also if its record failed part way: the
/// checks of a later step read what it left.
#[verifier::opaque]
pub open(super) spec fn submit_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    r: Result<(), PathFault>,
) -> bool {
    let (p0, p1) = p;
    let (k, u) = (p0.lists.0.len() as int, all_runs(c.updates()).len());
    &&& path_later(p0, p1) && ended_stays(p, tables.1, r is Err) && records_added(
        p0.opened.0.spec_plans(),
        p0.lists.2,
        p1.lists.2,
        u,
        at.plan as int,
        at.steps@,
    )
    &&& p1.lists.0.len() > k ==> c.updates()@.len() == p0.tables.len()
    &&& updates_given(p0.update, p0.tables, c.updates(), (p1.lists.0, p1.lists.2), k)
    &&& p1.lists.1 == p0.lists.1 && p1.landed == p0.landed && p1.finished_records
        == p0.finished_records
    &&& p1.lists.0.len() == k + u + 1 ==> k + u < u64::MAX && record_given(
        p1,
        k + u,
        at.plan as int,
        c.record().made().params,
        at.steps@,
        (c.record().made().parts, c.record().block()),
    )
    &&& p1.sides.live() == (r is Ok)
    &&& r is Ok ==> {
        &&& 1 <= k == p0.next && p1.next == k + u + 1 && p1.lists.0.len() == p1.next && sent_whole(
            p1.lists.0,
            k + u,
        )
        &&& lasts_of(p1.in_flight) == lasts_of(p0.in_flight).push((k + u) as nat)
        &&& c.tables().len() == p0.tables.len() && p1.tables == noted_all(
            p0.tables,
            c.tables(),
            c.updates(),
            k,
        )
        &&& tables.1 matches Some(s) && tables.0 matches Some(s0) && forall|i: int|
            0 <= i < c.tables().len() ==> s.submitted()[i] == match #[trigger] c.tables()[i] {
                Some(t) => Some(t.update.after),
                None => s0.submitted()[i],
            }
            // The numbers of the lists that the step used are vouched for by the issuer of the new
            // table state too.
        &&& (tables.0, tables.1) matches (Some(s0), Some(s)) && forall|id: Loc|
            s0.vouched(id) && #[trigger] all_vouched(c.record().made().pages, id) ==> s.vouched(id)
    }
    &&& r is Err ==> p1.tables == p0.tables && tables.1 is None && p1.next <= k
        + u
    // The error says whether the step's record reached the runner, so the session knows whether the
    // step's buffer part was used.
    &&& r matches Err(e) ==> (p1.lists.0.len() == k + u + 1 <==> reached(e, k + u))
}

// ---------------------------------------------------------------- wait_oldest
/// The outboxes that wait to be read are the readbacks of record `k`, in order.
#[verifier::opaque]
pub open(super) spec fn reads_landed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    k: nat,
) -> bool {
    let ws = p.lists.0[k as int].ws;
    let rs = listed_events(ws, true, ws.len() as int);
    p.landed.len() == rs.len() && forall|i: int|
        0 <= i < rs.len() ==> (#[trigger] p.landed[i]).0 == (k, rs[i] as int)
}

/// **What `wait_oldest` returns**: the number of the last record of the oldest submission, once all
/// its work has finished. Its staging slots are free and its outboxes wait to be read. If there are
/// none to read, every record up to that one was seen finished. `Ok(None)`: nothing is in flight,
/// or the submission has not finished and `wait` is false. A path that has ended refuses before any
/// vendor call.
///
/// `live() == (r is Ok)` is part of the contract and must not be weakened: a failed wait that left
/// the path live would satisfy every other clause of the session, and nothing else would refuse it.
#[verifier::opaque]
pub open(super) spec fn wait_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    wait: bool,
    r: Result<Option<u64>, PathFault>,
) -> bool {
    let (p0, p1) = p;
    &&& path_later(p0, p1) && ended_stays(p, tables.1, r is Err) && (r is Err
        ==> p1.finished_records == p0.finished_records)
    &&& p1.lists == p0.lists && p1.next == p0.next && p1.tables == p0.tables
    &&& p1.sides.live() == (r is Ok) && (r is Ok ==> tables.1 == tables.0 && p0.landed.len()
        == 0)
    // A failed wait frees nothing: what was in flight stays with the path, with its slots.
    &&& r is Err ==> p1.in_flight == p0.in_flight && p1.landed == p0.landed && p1.free == p0.free
        && p1.busy == p0.busy && tables.1 is None
    &&& r matches Ok(Some(k)) ==> {
        &&& p0.in_flight.len() > 0 && k == lasts_of(p0.in_flight)[0] && p1.in_flight
            == p0.in_flight.drop_first() && reads_landed(p1, k as nat)
        &&& p1.landed.len() == 0 ==> p1.finished_records == k + 1
        &&& p1.landed.len() > 0 ==> p1.finished_records == p0.finished_records
    }
    &&& r matches Ok(None) ==> p1.in_flight == p0.in_flight && p1.landed == p0.landed
        && p1.finished_records == p0.finished_records && (wait ==> p0.in_flight.len() == 0)
}

// ---------------------------------------------------------------- read
/// What `read_outbox` requires besides the invariant, for a live path: an outbox waits to be read
/// and lies on host `j`. `call`, the occurrence and the code, is the read that the outbox's
/// plan has there: one that verified startup listed, and after the readback. That it may come next
/// in that device's log is for the path to prove (`lemma_reader_free`).
// verus-lint: allow(bytes): the code is the core's Launch.digest, as `LoggedHostRead` holds it
#[verifier::opaque]
pub open(super) spec fn read_asks<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: int,
    call: (EventRef, Seq<u8>),
) -> bool {
    let ((k, i), x) = p.landed[0];
    p.sides.live() ==> {
        &&& p.landed.len() > 0 && call.0.step == k && ref_lt(
            occurrence(k, p.lists.0[k as int].ws[i]),
            call.0,
        )
        &&& 0 <= j < p.sides.hosts().len() && B::slot(&x.slot).range.device()
            == p.sides.hosts()[j].host()
        &&& read_planned(
            d,
            p.sides,
            p.lists.2,
            LoggedHostRead {
                j: j as usize,
                n: 0,
                at: call.0,
                code: call.1,
                rb: arbitrary(),
                src: arbitrary(),
            },
        )
        &&& read_of(exits_of(p.opened.0)(p.lists.2[k as int].plan as int), call.0.unit as int)
    }
}

/// **What `read_outbox` returns**: the bytes of the first outbox that waits. Host `j` keeps
/// them too (`read_back`), as read by the plan's read unit `call.0` with the code `call.1`. The
/// result names this read and no other (`HostReadBytes::of`). The outbox is free. After the last
/// outbox, every record up to that one was seen finished.
// verus-lint: allow(bytes): the outbox's host bytes, as `HostWorkEntry` holds them
#[verifier::opaque]
pub open(super) spec fn read_gives<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    j: int,
    call: (EventRef, Seq<u8>),
    r: Result<HostReadBytes, PathFault>,
) -> bool {
    let (p0, p1) = p;
    &&& path_later(p0, p1) && ended_stays(p, tables.1, r is Err) && (r is Err
        ==> p1.finished_records == p0.finished_records && tables.1 is None)
    &&& p1.next == p0.next && p1.in_flight == p0.in_flight && p1.tables == p0.tables && p1.lists.0
        == p0.lists.0 && p1.lists.2 == p0.lists.2
    &&& p1.sides.live() == (r is Ok)
    &&& r matches Ok(b) ==> {
        let (x, slot, h) = (p1.lists.1.last(), B::slot(&p0.landed[0].1.slot), p0.sides.hosts()[j]);
        &&& tables.1 == tables.0 && p0.landed.len() > 0 && p1.landed == p0.landed.drop_first()
            && p1.lists.1 == p0.lists.1.push(x)
        &&& x.j == j && x.n == h.log().len() && x.at == call.0 && x.code == call.1 && x.src
            == slot.range
        &&& b@ == slot.bytes && read_back(p1.sides, x, b@) && b@.len() == x.src.len()
            && listed_read(p1.sides, x)
        &&& b.of() == (ReadOf { host_id: h.host(), n: h.ran().len(), at: call.0, src: slot.range })
        &&& p1.finished_records == if p1.landed.len() == 0 {
            p0.landed[0].0.0 + 1
        } else {
            p0.finished_records
        }
    }
}

} // verus!

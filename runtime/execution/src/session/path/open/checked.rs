//! **What is checked about the plans before any device is used** ([`check_plans`],
//! [`check_updates`]), stated as the later steps of verified startup need it. Each statement still
//! holds after the host units move into the session's list (`lemma_checked_moved`).
use super::refusal::PathRefused;
use super::sizes::{filling_row, required_slots_of_plan};
use crate::session::opened_ok::OpenCtx;
use crate::session::opened_plans::launches_bound::{writer_of, WriterRefused};
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::launches_bound::{no_mid_prompt_state, writer_held};
use crate::session::opened_plans::OpenedPlans;
use crate::session::path::prepare::fills_last_first;
use crate::session::path::take::PlanTakes;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::kind_stepless;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::kept_block::step::{late_input, BlockBuilder};
use coral_runtime_table_checks::staged_facts::kept_block::writer::OwnTablesWriter;
use coral_runtime_table_checks::staged_facts::record_leaves::leaf_places;
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUploads;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUpload;
use coral_runtime_table_checks::staged_facts::record_writer::{
    open_tables_writer, with_reads, PlanBlockWriter,
};
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
use coral_runtime_runner::runner::plan_events::sources::plan_sources;
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_plan_dataflow::table_writer::{KernelHint, TableWriter};
use coral_plan_dataflow::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::PluginBlockTable;
use crate::session::opened_plans::plugin_table::table_of;
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::plugin_table::table_isolated;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::lemma_claims_columns;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::opened_ok::{lemma_opened_plan, opened_ok, plan_ok},
    crate::session::opened_plans::{units_listed, PlanOpened},
    crate::session::path::covered::{side_right, sides_match_plans},
    coral_runtime_table_checks::staged_facts::record_uploads::{uploads_opened, uploads_ordered},
    crate::session::path::groups::{
        plan_slot_count, takes_slot, update_plans_have_kind, writers_right,
    },
    crate::session::path::take::{of_kind, takes_asked, SlotTake},
    coral_runtime_runner::runner::plan_events::{events_match, pairs_ok},
    coral_runtime_runner::runner::plan_meet::reads::reads_have_own_hosts,
    coral_plan_devices::copy::copies_ok,
    coral_runtime_runner::runner::plan_events::sources::sources_match,
    coral_runtime_table_checks::staged_facts::record_leaves::leaf_reads_at,
    coral_plan_ir::bounds::input_bounds_ok,
};

verus! {

/// `t` is what the records of plan `q` need from the host: the slots of its copies, and the opened
/// host that its units run on. The load plan reads nothing back.
#[verifier::opaque]
pub(super) open spec fn host_requirements_checked(
    raw: DeploymentData,
    load: int,
    hosts: nat,
    q: int,
    t: PlanTakes,
) -> bool {
    &&& takes_asked((raw, q), t.takes@) && t.host < hosts
    &&& q == load ==> forall|i: int| 0 <= i < t.takes@.len() ==> !(#[trigger] t.takes@[i]).is_outbox
}

/// `host_requirements_checked` of every plan.
#[verifier::opaque]
pub(super) open spec fn plans_checked(
    raw: DeploymentData,
    load: int,
    hosts: nat,
    takes: Seq<PlanTakes>,
) -> bool {
    takes.len() == raw.plans@.len() && forall|q: int|
        0 <= q < takes.len() ==> host_requirements_checked(raw, load, hosts, q, #[trigger] takes[q])
}

/// A plan whose records take no outbox has none counted (`plan_slot_count`), on any GPU and for any
/// length.
pub(super) proof fn lemma_no_outbox(of: (DeploymentData, int), ts: Seq<SlotTake>, x: u64, n: int)
    requires
        takes_asked(of, ts),
        forall|i: int| 0 <= i < ts.len() ==> !(#[trigger] ts[i]).is_outbox,
    ensures
        plan_slot_count(of.0, of.1, x, n, true) == 0,
{
    let p = |b: int| takes_slot(of.0, of.1, x, n, true, b);
    let all = Seq::new(of.0.plans@[of.1].frame.buffers@.len(), |b: int| b);
    all.filter_lemma(p);
    if all.filter(p).len() > 0 {
        let b = all.filter(p)[0];
        assert(p(b));
        reveal(takes_asked);
        assert(takes_slot(of.0, of.1, x, n, true, b));
        let i = choose|i: int|
            0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, true);
        assert(!ts[i].is_outbox);
    }
}

/// The leaf places kept for plan `q` are where its entry facts read a client's value
/// (`leaf_places`).
#[verifier::opaque]
pub(super) open spec fn leaves_right<U>(
    raw: DeploymentData,
    po: PlanOpened<U>,
    q: int,
    t: PlanTakes,
) -> bool {
    forall|i: int|
        0 <= i < t.leaves@.len() ==> #[trigger] leaf_reads_at(
            raw.plans@[q].entry@,
            po.spec_plan_entry_facts().kinds(),
            t.leaves@[i].1 as int,
            t.leaves@[i].0,
        )
}

/// `leaves_right` of every plan.
#[verifier::opaque]
pub(super) open spec fn leaves_found<U>(
    raw: DeploymentData,
    plans: Seq<PlanOpened<U>>,
    takes: Seq<PlanTakes>,
) -> bool {
    forall|q: int| 0 <= q < takes.len() ==> leaves_right(raw, plans[q], q, #[trigger] takes[q])
}

/// `writers_right` of one plan: `w` is the writer of the blocks of the opened plan `po`.
pub(super) open spec fn writer_right<U>(
    po: PlanOpened<U>,
    raw: DeploymentData,
    q: int,
    w: Option<PlanBlockWriter>,
) -> bool {
    match w {
        Some(w) => w.for_plan(po.spec_table_places(), raw.plans@[q].entry@),
        None => kind_stepless(po.spec_plan_invocation_kind()),
    }
}

/// What verified startup showed about plan `q`, as far as these checks need it.
pub(super) proof fn lemma_plan_facts<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    q: int,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= q < c.raw.plans@.len(),
    ensures
        ({
            let po = o.spec_plans()[q];
            &&& o.spec_plans().len() == c.raw.plans@.len() && po.spec_host_units().len()
                == o.spec_hosts().len()
            &&& events_match(c.raw, q, po.spec_plan_host_reads(), po.spec_events().events@)
            &&& po.spec_plan_entry_facts().wf() && po.spec_plan_entry_facts().facts()
                == c.raw.plans@[q].entry@
            &&& (po.spec_params() is Some ==> uploads_ordered(c.raw.contracts@, po.spec_uploads()))
                && copies_ok(c.raw) && pairs_ok(po.spec_events().events@) && reads_have_own_hosts(
                c.raw,
                q,
                po.spec_plan_host_reads(),
            )
        }),
{
    lemma_opened_plan::<B, K>(o, c, k, q);
    reveal(plan_ok);
    reveal(uploads_opened);
}

/// What is kept of one plan: what its records take, the writer of its block, and the side that
/// writes the blocks.
type PlanChecked<W, T> = (PlanTakes, Option<PlanBlockWriter>, Option<BlockBuilder<W, T>>);

/// What verified startup knows from the plugins: the leaf that takes a request's last token, if the
/// host feeds it; the roles of the arguments of the kernels that a plugin writes tables for; and
/// the leaves that the step rule declares to be the steps' positions.
type PluginInputs<'a, S> = (Option<NodeIx>, &'a [KernelHint<S>], &'a [NodeIx]);

/// Checks one plan: where its events read, the slots of its copies, and the writer of its block.
fn check_plan<B: Backend, K: HostKernel<B>, W: TableWriter, T: BlockTable>(
    d: &DeploymentData,
    o: &OpenedPlans<K::Unit>,
    load: usize,
    q: usize,
    plugin_inputs: PluginInputs<'_, W::Slots>,
    at: Ghost<(OpenCtx, K)>,
) -> (r: Result<PlanChecked<W, T>, PathRefused>)
    requires
        q < d.plans@.len() && input_bounds_ok(*d),
        opened_ok::<B, K>(*o, at@.0, at@.1) && at@.0.raw == *d,
    ensures
        r matches Ok(x) ==> host_requirements_checked(
            *d,
            load as int,
            o.spec_hosts().len(),
            q as int,
            x.0,
        ) && writer_right(o.spec_plans()[q as int], *d, q as int, x.1) && leaves_right(
            *d,
            o.spec_plans()[q as int],
            q as int,
            x.0,
        ),
        r matches Ok(x) ==> (x.2 matches Some(s) ==> x.1 matches Some(w)
            && o.spec_plans()[q as int].spec_params() matches Some(p) && s.right(
            w,
            o.spec_plans()[q as int].spec_table_places(),
            o.spec_plans()[q as int].spec_plan_entry_facts(),
            p.names,
            (d.contracts@, o.spec_plans()[q as int].spec_uploads()),
        ) && s.fixed().tied() == plugin_inputs.2@),
        r matches Ok(x) ==> side_held(
            *d,
            q as int,
            plugin_inputs.1@,
            x.1,
            x.2,
            o.spec_plans()[q as int].spec_uploads(),
        ),
{
    proof {
        lemma_plan_facts::<B, K>(*o, at@.0, at@.1, q as int);
    }
    let plan = o.plan(q);
    let reads = Ghost(plan.spec_plan_host_reads());
    let evs = plan.events().events.as_slice();
    if let Err((fill, event)) = fills_last_first(evs) {
        return Err(PathRefused::FillOrder { plan: q, fill, event });
    }
    let bufs = if q == load {
        o.checked_checkpoint().buffers()
    } else {
        Vec::new()
    };
    let from = match plan_sources(d, q, reads, evs, bufs.as_slice()) {
        Ok(from) => from,
        Err(why) => return Err(PathRefused::Sources { plan: q, why }),
    };
    assert(sources_match(*d, q as int, bufs@, plan.spec_events().events@, from));
    let host = match filling_row(plan.events(), o.hosts()) {
        Some(h) => h,
        None => return Err(PathRefused::HostRow { plan: q }),
    };
    let has_readbacks = q == load && !from.outboxes.is_empty();
    if has_readbacks {
        return Err(PathRefused::LoadReads);
    }
    let takes = required_slots_of_plan(d, q, plan.events(), &from, reads)?;
    let leaves = leaf_places(d.plans[q].entry.as_slice(), plan.plan_entry_facts());
    let mut own: Option<OwnTablesWriter<W>> = None;
    let mut table: Option<PluginBlockTable<T>> = None;
    let writer = match plan.plan_invocation_kind() {
        InvocationKind::Load
        | InvocationKind::Update
        | InvocationKind::Proposes
        | InvocationKind::Copies => None,
        _ => {
            let w = match open_tables_writer(d, q, plan.table_places(), plan.plan_entry_facts()) {
                Ok(w) => w,
                Err(why) => return Err(PathRefused::Writer { plan: q, why }),
            };
            // What a plugin writes in addition to the engine's tables is included in the check of
            // the plan's reads.
            if let (InvocationKind::Tokens | InvocationKind::TakesValue, Some(p)) = (
                plan.plan_invocation_kind(),
                plan.params(),
            ) {
                let u = BlockUploads { contracts: d.contracts.as_slice(), list: plan.uploads() };
                own =
                match writer_of::<W>(
                    d,
                    q,
                    &w,
                    plan.table_places(),
                    (&p.names, p.base.len()),
                    &u,
                    plugin_inputs.1,
                ) {
                    Ok(x) => x,
                    Err(why) => return Err(PathRefused::PluginTables { plan: q, why }),
                };
                table =
                match table_of::<T>(d, q, &w, &u, p.names.steps) {
                    Ok(x) => x,
                    Err(why) => return Err(PathRefused::PluginTables { plan: q, why }),
                };
                proof {
                    lemma_claims_columns(table, w.block_len as int);
                }
                if own.is_some() && table.is_some() {
                    return Err(
                        PathRefused::PluginTables {
                            plan: q,
                            why: WriterRefused {
                                unit: None,
                                why:
                                    "a plan has both a writer of a kernel's own tables and a plugin's table of the block",
                            },
                        },
                    );
                }
            }
            let beside = match (&own, &table) {
                (Some(x), _) => x.columns.as_slice(),
                (None, Some(t)) => t.columns.as_slice(),
                (None, None) => &[],
            };
            match with_reads(d, q, plan.table_places(), w, beside) {
                Ok(w) => {
                    proof {
                        // The check of the reads leaves the stores of recurrent states as they are.
                        reveal(no_mid_prompt_state);
                    }
                    Some(w)
                },
                Err(why) => return Err(PathRefused::Writer { plan: q, why }),
            }
        },
    };
    // The block of a plan of batch tokens, or of an auxiliary input's one batch token, is written
    // and never read back. A plan that the writer cannot serve is refused here, by name.
    let side = match (&writer, plan.plan_invocation_kind(), plan.params()) {
        (Some(w), InvocationKind::Tokens | InvocationKind::TakesValue, Some(p)) => {
            let u = BlockUploads { contracts: d.contracts.as_slice(), list: plan.uploads() };
            match BlockBuilder::open(
                w,
                plan.table_places(),
                plan.plan_entry_facts(),
                d.plans[q].entry.as_slice(),
                (&p.names, p.base.len(), plugin_inputs.2),
                leaves.as_slice(),
                (&u, own, table),
            ) {
                Ok(s) => {
                    let mut s = s;
                    if let Some(x) = late_input(w, plugin_inputs.0) {
                        s.take_late(
                            w,
                            x,
                            Ghost(
                                (
                                    plan.spec_table_places(),
                                    plan.spec_plan_entry_facts(),
                                    p.names,
                                    (d.contracts@, plan.spec_uploads()),
                                ),
                            ),
                        );
                    }
                    Some(s)
                },
                Err(why) => return Err(PathRefused::Block { plan: q, why }),
            }
        },
        _ => None,
    };
    let t = PlanTakes { read_sources: from, host, takes, leaves };
    proof {
        reveal(host_requirements_checked);
        reveal(leaves_right);
    }
    Ok((t, writer, side))
}

/// **If some store of a plan leaves states before the end of the prompt, a plugin's writer holds
/// each unit of the plan.** And if the plan's block has a plugin's table, the plan goes by none of
/// its words (`table_isolated`). `w`: the writer of the plan's blocks; `s`: its side; `list`: the
/// uploads of its block.
pub(super) open(super) spec fn side_held<W: TableWriter, T: BlockTable>(
    d: DeploymentData,
    q: int,
    hints: Seq<KernelHint<W::Slots>>,
    w: Option<PlanBlockWriter>,
    s: Option<BlockBuilder<W, T>>,
    list: Seq<BlockUpload>,
) -> bool {
    s matches Some(s) ==> {
        &&& writer_held::<W>(d, q, hints, s.fixed().columns.own@)
        &&& s.fixed().columns.own@ is None ==> (w matches Some(w) && no_mid_prompt_state(w))
        &&& s.fixed().columns.plugin@ matches Some(c) ==> (w matches Some(w) && table_isolated(
            d,
            q,
            c.columns,
            w.part_starts@,
            list,
        ))
    }
}

/// What [`check_plans`] keeps, one entry per plan: what its records take, the writer of its block,
/// and the side that writes the blocks.
type PlansChecked<W, T> = (
    Vec<PlanTakes>,
    Vec<Option<PlanBlockWriter>>,
    Vec<Option<BlockBuilder<W, T>>>,
);

/// **Every plan's records fit a path**: what they take from the host, and the writers of their
/// blocks. `plugin_inputs`: see [`PluginInputs`].
pub(super) fn check_plans<B: Backend, K: HostKernel<B>, W: TableWriter, T: BlockTable>(
    d: &DeploymentData,
    o: &OpenedPlans<K::Unit>,
    load: usize,
    plugin_inputs: PluginInputs<'_, W::Slots>,
    at: Ghost<(OpenCtx, K)>,
) -> (r: Result<PlansChecked<W, T>, PathRefused>)
    requires
        input_bounds_ok(*d) && opened_ok::<B, K>(*o, at@.0, at@.1) && at@.0.raw == *d,
    ensures
        r matches Ok(x) ==> plans_checked(*d, load as int, o.spec_hosts().len(), x.0@)
            && writers_right(*d, o.spec_plans(), x.1@) && leaves_found(*d, o.spec_plans(), x.0@)
            && sides_match_plans(d.contracts@, o.spec_plans(), x.1@, x.2@) && x.2@.len()
            == d.plans@.len(),
        r matches Ok(x) ==> forall|p: int|
            0 <= p < x.2@.len() ==> ((#[trigger] x.2@[p]) matches Some(s) ==> s.fixed().tied()
                == plugin_inputs.2@),
        r matches Ok(x) ==> forall|p: int|
            0 <= p < x.2@.len() ==> side_held(
                *d,
                p,
                plugin_inputs.1@,
                x.1@[p],
                #[trigger] x.2@[p],
                o.spec_plans()[p].spec_uploads(),
            ),
{
    let mut takes: Vec<PlanTakes> = Vec::with_capacity(d.plans.len());
    let mut writers: Vec<Option<PlanBlockWriter>> = Vec::with_capacity(d.plans.len());
    let mut sides: Vec<Option<BlockBuilder<W, T>>> = Vec::with_capacity(d.plans.len());
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && takes@.len() == q && writers@.len() == q && sides@.len() == q,
            forall|p: int|
                0 <= p < q ==> side_held(
                    *d,
                    p,
                    plugin_inputs.1@,
                    writers@[p],
                    #[trigger] sides@[p],
                    o.spec_plans()[p].spec_uploads(),
                ),
            forall|p: int|
                0 <= p < q ==> #[trigger] side_right(
                    d.contracts@,
                    o.spec_plans(),
                    writers@,
                    sides@,
                    p,
                ),
            forall|p: int|
                0 <= p < q ==> ((#[trigger] sides@[p]) matches Some(s) ==> s.fixed().tied()
                    == plugin_inputs.2@),
            input_bounds_ok(*d) && opened_ok::<B, K>(*o, at@.0, at@.1) && at@.0.raw == *d,
            forall|p: int|
                0 <= p < q ==> host_requirements_checked(
                    *d,
                    load as int,
                    o.spec_hosts().len(),
                    p,
                    #[trigger] takes@[p],
                ),
            forall|p: int|
                0 <= p < q ==> writer_right(o.spec_plans()[p], *d, p, #[trigger] writers@[p]),
            forall|p: int|
                0 <= p < q ==> leaves_right(*d, o.spec_plans()[p], p, #[trigger] takes@[p]),
        decreases d.plans@.len() - q,
    {
        let (t, w, s) = check_plan::<B, K, W, T>(d, o, load, q, plugin_inputs, at)?;
        let ghost (w0, s0) = (writers@, sides@);
        takes.push(t);
        writers.push(w);
        sides.push(s);
        proof {
            assert forall|p: int| 0 <= p < q + 1 implies #[trigger] side_right(
                d.contracts@,
                o.spec_plans(),
                writers@,
                sides@,
                p,
            ) by {
                if p < q {
                    assert(side_right(d.contracts@, o.spec_plans(), w0, s0, p));
                }
            }
        }
        q += 1;
    }
    proof {
        reveal(plans_checked);
        reveal(leaves_found);
        reveal(writers_right);
        reveal(sides_match_plans);
        assert forall|p: int| 0 <= p < writers@.len() implies match #[trigger] writers@[p] {
            Some(w) => w.for_plan(o.spec_plans()[p].spec_table_places(), d.plans@[p].entry@),
            None => kind_stepless(o.spec_plans()[p].spec_plan_invocation_kind()),
        } by {
            assert(writer_right(o.spec_plans()[p], *d, p, writers@[p]));
        }
    }
    Ok((takes, writers, sides))
}

/// Every plan in the update list was opened as a plan that writes a block table.
pub(super) fn check_updates<U>(o: &OpenedPlans<U>, n: usize, update: &[UpdatePlan]) -> (r: Result<
    (),
    PathRefused,
>)
    requires
        n == o.spec_plans().len(),
    ensures
        r is Ok ==> update_plans_have_kind(o.spec_plans(), update@),
{
    let mut u: usize = 0;
    while u < update.len()
        invariant
            u <= update@.len() && n == o.spec_plans().len(),
            forall|x: int|
                0 <= x < u ==> o.spec_plans()[(
                #[trigger] update@[x]).plan as int].spec_plan_invocation_kind() is Update,
        decreases update@.len() - u,
    {
        let q = update[u].plan;
        if q >= n || !matches!(o.plan(q).plan_invocation_kind(), InvocationKind::Update) {
            return Err(PathRefused::UpdateKind { plan: q });
        }
        u += 1;
    }
    proof {
        reveal(update_plans_have_kind);
    }
    Ok(())
}

/// **`leaves_found` still holds after the host units move**: it does not depend on where a list of
/// units lies.
pub(super) proof fn lemma_leaves_moved<U>(
    raw: DeploymentData,
    o: (OpenedPlans<U>, OpenedPlans<U>),
    list: Seq<U>,
    takes: Seq<PlanTakes>,
)
    requires
        o.1.spec_plans().len() == o.0.spec_plans().len() && o.0.spec_plans().len() == takes.len(),
        forall|p: int|
            0 <= p < o.0.spec_plans().len() ==> units_listed(
                o.0.spec_plans()[p],
                #[trigger] o.1.spec_plans()[p],
                list,
            ),
        leaves_found(raw, o.0.spec_plans(), takes),
    ensures
        leaves_found(raw, o.1.spec_plans(), takes),
{
    reveal(leaves_found);
    assert forall|q: int| 0 <= q < takes.len() implies leaves_right(
        raw,
        o.1.spec_plans()[q],
        q,
        #[trigger] takes[q],
    ) by {
        assert(units_listed(o.0.spec_plans()[q], o.1.spec_plans()[q], list) && leaves_right(
            raw,
            o.0.spec_plans()[q],
            q,
            takes[q],
        ));
        reveal(units_listed);
        reveal(leaves_right);
    }
}

/// So do the statements about the writers and the update plans.
pub(super) proof fn lemma_checked_moved<U>(
    raw: DeploymentData,
    o: (OpenedPlans<U>, OpenedPlans<U>),
    list: Seq<U>,
    writers: Seq<Option<PlanBlockWriter>>,
    update: Seq<UpdatePlan>,
)
    requires
        o.1.spec_plans().len() == o.0.spec_plans().len() && o.0.spec_plans().len()
            == raw.plans@.len(),
        forall|p: int|
            0 <= p < o.0.spec_plans().len() ==> units_listed(
                o.0.spec_plans()[p],
                #[trigger] o.1.spec_plans()[p],
                list,
            ),
        writers_right(raw, o.0.spec_plans(), writers) && update_plans_have_kind(
            o.0.spec_plans(),
            update,
        ),
        forall|x: int| 0 <= x < update.len() ==> (#[trigger] update[x]).plan < raw.plans@.len(),
    ensures
        writers_right(raw, o.1.spec_plans(), writers) && update_plans_have_kind(
            o.1.spec_plans(),
            update,
        ),
{
    assert forall|p: int| 0 <= p < o.0.spec_plans().len() implies (
    #[trigger] o.1.spec_plans()[p]).spec_plan_invocation_kind()
        == o.0.spec_plans()[p].spec_plan_invocation_kind()
        && o.1.spec_plans()[p].spec_table_places() == o.0.spec_plans()[p].spec_table_places() by {
        assert(units_listed(o.0.spec_plans()[p], o.1.spec_plans()[p], list));
        reveal(units_listed);
    }
    reveal(writers_right);
    reveal(update_plans_have_kind);
    assert forall|x: int| 0 <= x < update.len() implies o.1.spec_plans()[(
    #[trigger] update[x]).plan as int].spec_plan_invocation_kind() is Update by {
        let q = update[x].plan as int;
        assert(o.0.spec_plans()[q].spec_plan_invocation_kind() is Update
            && o.1.spec_plans()[q].spec_plan_invocation_kind()
            == o.0.spec_plans()[q].spec_plan_invocation_kind());
    }
}

} // verus!

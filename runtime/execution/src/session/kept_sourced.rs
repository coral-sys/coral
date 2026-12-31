//! **The record that wrote the outputs kept on the GPUs**: the last one before the reader whose
//! plan writes them. `kept_entry` ties its exit fact to the reader's entry fact.
//!
//! The list by which the reader names the outputs consists of that record's own picks, so such a
//! record exists if the list has an entry (`lemma_last_keeper`).
//!
//! The record's plan computes the output, so it leaves it where the reader's fact reads it, under
//! the names of its own steps (`picks_followed`). No plan between the two writes there, and the
//! buffer has the same home in every plan (`lemma_picks_untouched`).
#[cfg(verus_keep_ghost)]
use {
    super::kept_outputs_run::*,
    super::names::kept_before::kept_before,
    super::names::SubmittedAs,
    super::buffer_part_sources::entry_data,
    super::sources::one_place,
    super::weights_sourced::{
        FactCell, RunUpToInvocation, lemma_entry_data, lemma_fact_stays, lemma_fixed_agree,
        lemma_off_host_kept, lemma_record_homes, lemma_record_leaves, lemma_term_one,
        weights_ready,
    },
    coral_plan_ir::data::*,
    coral_plan_analysis::inside::{cells_in, lemma_view_in, view_fits, view_in},
    coral_plan_dataflow::kept_picks::*,
    coral_plan_dataflow::kept_stated::{leaves, same_buffer, same_buffers},
    coral_plan_dataflow::kept_whole::{off_host, term_of_point},
    coral_spec::execution::plan_verifier::*,
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::unfinished_physical,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **The last record before record `m` that wrote the kept outputs**, if the list has an entry. It
/// is a record of tokens, and the list is its picks.
pub(crate) proof fn lemma_last_keeper(x: KeptOutputsRun, m: int) -> (j: int)
    requires
        0 <= m && x.before(m).len() > 0,
    ensures
        0 <= j < m && (x.keeps)(j),
        x.kinds[j] matches SubmittedAs::Tokens(b) && x.before(m) == b.output_steps_before(
            b.requests@.len() as int,
        ),
        forall|i: int| j < i < m ==> !#[trigger] (x.keeps)(i),
    decreases m,
{
    if (x.keeps)(m - 1) {
        m - 1
    } else {
        lemma_last_keeper(x, m - 1)
    }
}

/// An entry fact about kept outputs reads the same place in every record, not on a host and
/// inside its buffers.
proof fn lemma_pick_place(dx: DeploymentData, x: KeptOutputsRun, q: int, e: int)
    requires
        picks_followed(dx, x.key_params),
        0 <= q < dx.plans@.len() && 0 <= e < dx.plans@[q].entry@.len(),
        kept_pick(dx.plans@[q].entry@[e].den()),
    ensures
        off_host(dx, q, dx.plans@[q].entry@[e]),
        dx.plans@[q].entry@[e] matches AssertData::Stores { view, .. } && view_fits(
            dx.plans@[q].frame,
            view,
        ),
        dx.plans@[q].entry@[e].den() matches MemAssert::Stores { view, .. } && cells_fixed(
            dx.den(),
            view.cells,
            view.rank,
        ),
{
    assert(pick_followed(dx, x.key_params, q, e)) by {
        reveal(picks_followed);
    }
    reveal(pick_followed);
    reveal(pick_form);
}

/// **A record whose plan does not write the kept outputs stores nothing into the allocations of a
/// fact about them.**
proof fn lemma_pick_let_be(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    q: int,
    e: int,
    m: int,
)
    requires
        picks_followed(dx, x.key_params) && kept_records_match(dx, w.r, x, w.last_record),
        0 <= q < dx.plans@.len() && 0 <= e < dx.plans@[q].entry@.len(),
        kept_pick(dx.plans@[q].entry@[e].den()),
        0 <= m <= w.last_record && w.r.invocations[m].plan < dx.plans@.len() && !(x.keeps)(m),
    ensures
        leaves(dx, w.r.invocations[m].plan as int, dx.plans@[q].entry@[e]),
{
    let p = w.r.invocations[m].plan as int;
    assert(!keeps_outputs(dx, p)) by {
        reveal(kept_records_match);
    }
    assert(!computes_value(dx, p, dx.plans@[q].entry@[e])) by {
        reveal(keeps_outputs);
        reveal(kept_at);
        assert(kept_at(dx, q, e));
    }
    assert(pick_followed(dx, x.key_params, q, e)) by {
        reveal(picks_followed);
    }
    assert(pick_kept_by(dx, x.key_params, p, dx.plans@[q].entry@[e])) by {
        reveal(pick_followed);
    }
    reveal(pick_kept_by);
}

/// At a point of the reader's fact, cell `c` has the same bytes at the end of the writer's record
/// as in the reader's record, and they are inside its buffer.
proof fn lemma_pick_bytes(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    at: (int, int),
    j: int,
    pt: Point,
    c: int,
)
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
        0 <= j <= w.last_record && 0 <= at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        w.r.invocations[at.0].plan < dx.plans@.len(),
        kept_pick(entry_data(dx, w.r, at.0, at.1).den()),
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. } && in_box(
            w.r.invocations[at.0].args,
            pt,
            view.rank,
            view.bounds,
        ) && 0 <= c < view.cells.len(),
    ensures
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. } && cell_bytes(
            invocation_exit(w.r.invocations[j]),
            w.r.invocations[j].args,
            pt,
            view.cells[c],
        ).subset_of(
            buffer_bytes(
                w.r.invocations[at.0].args,
                dx.den().plans[w.r.invocations[at.0].plan as int].frame,
                view.cells[c].buffer,
            ),
        ),
{
    let (r, d) = (w.r, dx.den());
    let (sk, sj) = (r.invocations[at.0], r.invocations[j]);
    let q = sk.plan as int;
    let a = entry_data(dx, r, at.0, at.1);
    lemma_pick_place(dx, x, q, at.1);
    lemma_entry_data(dx, q, at.1);
    lemma_fact_stays(dx, w, (q, at.1), at.0, j);
    assert(args_ok(d, sk.plan, sk.args) && args_ok(d, sj.plan, sj.args)) by {
        assert(unfinished_physical(d, r, w.last_record)) by {
            reveal(weights_ready);
        }
        lemma_finished_invocations(d, r, w.last_record);
        assert(invocation_physical(d, r.invocations[at.0]) && invocation_physical(
            d,
            r.invocations[j],
        ));
        reveal(invocation_physical);
    }
    let (m1, m0) = (invocation_entry(sk), invocation_exit(sj));
    lemma_view_in(d, sk.plan, sk.args, m1, dx.plans@[q].frame, a->Stores_view);
    if let MemAssert::Stores { view, .. } = a.den() {
        let cell = view.cells[c];
        lemma_fixed_agree(d, sk.plan, sk.args, sj.plan, sj.args);
        assert(term_of_point(d, cell.offset, pt.len())) by {
            reveal(cells_fixed);
        }
        lemma_term_one(d, cell.offset, (m1, sk.args), (m0, sj.args), pt);
        assert(cells_in(m1, sk.args, dx.plans@[q].frame.den(), pt, view.cells)) by {
            reveal(view_in);
        }
        reveal(cells_in);
        assert(cell.buffer == BufferId(a->Stores_view.cells@[c].buffer.0 as nat));
        assert(cell_bytes(m0, sj.args, pt, cell) == cell_bytes(m1, sk.args, pt, cell));
    }
}

/// The buffers of the cells have the same address in the reader's record and in an earlier one.
proof fn lemma_pick_one_place(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    at: (int, int),
    j: int,
)
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
        0 <= j < at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        kept_pick(entry_data(dx, w.r, at.0, at.1).den()),
    ensures
        w.last_record < w.r.invocations.len() && w.r.invocations[at.0].plan < dx.plans@.len(),
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. } && one_place(
            view.cells,
            w.r.invocations[at.0].args,
            w.r.invocations[j].args,
        ),
{
    let q = w.r.invocations[at.0].plan as int;
    let a = entry_data(dx, w.r, at.0, at.1);
    assert(w.last_record < w.r.invocations.len() && q < dx.plans@.len()) by {
        reveal(weights_ready);
        reveal(unfinished_physical);
        lemma_record_homes(dx, w.r, w.last_record, w.homes, at.0);
    }
    lemma_pick_place(dx, x, q, at.1);
    lemma_entry_data(dx, q, at.1);
    lemma_fact_stays(dx, w, (q, at.1), at.0, j);
    reveal(one_place);
    if let MemAssert::Stores { view, .. } = a.den() {
        assert forall|c: int| 0 <= c < view.cells.len() implies #[trigger] view.cells[c].buffer
            == BufferId(a->Stores_view.cells@[c].buffer.0 as nat) by {}
    }
}

/// **Event `ev` (its record, unit and index) of a record that does not write the kept outputs
/// stores nothing into the cells of the reader's point**, as the writer's record `j` left them.
proof fn lemma_pick_missed(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    at: (int, int),
    j: int,
    pt: Point,
    ev: (int, int, int),
)
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
        0 <= j < at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        kept_pick(entry_data(dx, w.r, at.0, at.1).den()),
        w.r.invocations[at.0].plan < dx.plans@.len(),
        j < ev.0 < at.0 && !(x.keeps)(ev.0),
        0 <= ev.1 < w.r.invocations[ev.0].units.len() && 0 <= ev.2
            < w.r.invocations[ev.0].units[ev.1].events.len(),
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. } && in_box(
            w.r.invocations[at.0].args,
            pt,
            view.rank,
            view.bounds,
        ),
    ensures
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. }
            && w.r.invocations[ev.0].units[ev.1].events[ev.2].stores.disjoint(
            cells_bytes(
                invocation_exit(w.r.invocations[j]),
                w.r.invocations[j].args,
                pt,
                view.cells,
            ),
        ),
{
    let (r, q, e, m) = (w.r, w.r.invocations[at.0].plan as int, at.1, ev.0);
    let (sj, p) = (r.invocations[j], r.invocations[m].plan as int);
    let a = entry_data(dx, r, at.0, e);
    lemma_pick_place(dx, x, q, e);
    lemma_entry_data(dx, q, e);
    lemma_fact_stays(dx, w, (q, e), at.0, m);
    lemma_pick_let_be(dx, w, x, q, e, m);
    reveal(weights_ready);
    lemma_finished_invocations(dx.den(), r, w.last_record);
    assert(invocation_physical(dx.den(), r.invocations[m]));
    lemma_off_host_kept(dx, (q, e), p);
    lemma_entry_data(dx, p, 0);
    let stores = r.invocations[m].units[ev.1].events[ev.2].stores;
    if let MemAssert::Stores { view, .. } = a.den() {
        let bytes = cells_bytes(invocation_exit(sj), sj.args, pt, view.cells);
        assert forall|y: Addr| !(#[trigger] stores.contains(y) && bytes.contains(y)) by {
            if stores.contains(y) && bytes.contains(y) {
                let c = choose|c: int|
                    0 <= c < view.cells.len() && #[trigger] cell_bytes(
                        invocation_exit(sj),
                        sj.args,
                        pt,
                        view.cells[c],
                    ).contains(y);
                let fc = FactCell { plan: q, fact: e, cell: c };
                assert(a->Stores_view.cells@[c].buffer.0 == fc.buffer(dx));
                assert(view.cells[c].buffer == BufferId(fc.buffer(dx) as nat));
                assert(same_buffer(dx, q, p, fc.buffer(dx))) by {
                    reveal(same_buffers);
                }
                lemma_pick_bytes(dx, w, x, at, j, pt, c);
                lemma_record_leaves(dx, r, w.last_record, w.homes, fc, m, (ev.1, ev.2));
            }
        }
    }
}

/// **Nothing wrote the cells of the reader's point since the writer's record**, and both records
/// have the cells' buffers at the same address. `at`: the reader's record and its entry fact; `j`:
/// the writer's record.
pub(crate) proof fn lemma_picks_untouched(
    dx: DeploymentData,
    w: RunUpToInvocation,
    x: KeptOutputsRun,
    at: (int, int),
    j: int,
    pt: Point,
)
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
        0 <= j < at.0 <= w.last_record && 0 <= at.1
            < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len(),
        kept_pick(entry_data(dx, w.r, at.0, at.1).den()),
        forall|i: int| j < i < at.0 ==> !#[trigger] (x.keeps)(i),
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. } && in_box(
            w.r.invocations[at.0].args,
            pt,
            view.rank,
            view.bounds,
        ),
    ensures
        entry_data(dx, w.r, at.0, at.1).den() matches MemAssert::Stores { view, .. } && {
            &&& one_place(view.cells, w.r.invocations[at.0].args, w.r.invocations[j].args)
            &&& protected(
                w.r,
                j,
                at.0,
                cells_bytes(
                    invocation_exit(w.r.invocations[j]),
                    w.r.invocations[j].args,
                    pt,
                    view.cells,
                ),
            )
        },
{
    lemma_pick_one_place(dx, w, x, at, j);
    let r = w.r;
    if let MemAssert::Stores { view, .. } = entry_data(dx, r, at.0, at.1).den() {
        let bytes = cells_bytes(
            invocation_exit(r.invocations[j]),
            r.invocations[j].args,
            pt,
            view.cells,
        );
        assert forall|m: int, u: int, v: int|
            #![trigger r.invocations[m].units[u].events[v]]
            j < m < at.0 && 0 <= u < r.invocations[m].units.len() && 0 <= v
                < r.invocations[m].units[u].events.len() implies r.invocations[m].units[u].events[v].stores.disjoint(
        bytes) by {
            assert(!(x.keeps)(m));
            lemma_pick_missed(dx, w, x, at, j, pt, (m, u, v));
        }
    }
}

} // verus!

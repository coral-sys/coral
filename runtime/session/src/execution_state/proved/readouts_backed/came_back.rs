//! **What went out whole, and what came back**
//! (`execution::session::invocations_sent_and_emissions_read_back`), on no condition: each record
//! that was collected is on its GPUs' logs, and each output that was written down came back through
//! a host read of its own record, of the bytes that the plan's exit fact names.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::read_ran_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{lemma_output_step, lemma_round_step};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::records_sent::lemma_records_sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_listed_steps;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::lemma_one_output;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::steps_of_subs;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_read_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::{dense_rows, lemma_dense_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    emission_read_back, emissions_apart, emissions_read_back, places_apart, emission_read_by_host,
    emitted_item_counted, emission_items_apart, invocations_sent_and_emissions_read_back,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{byte_range, cell_addr, cell_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{is_event, submitted_launches_ok};
use vstd::prelude::*;
// The trait that gives `@`. `execution::memory::View` hides its name.
use vstd::view::View as _;

verus! {

/// The record of an output lists the output's step.
proof fn lemma_step_listed<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    i: int,
)
    requires
        session_says(z),
        e.invocation <= z.last_collected,
        output_place(z.session.kinds[e.invocation as int], i, e.value.step),
    ensures
        e.invocation < z.run.r.invocations.len()
            && z.run.r.invocations[e.invocation as int].steps.contains(e.value.step),
{
    let q = e.invocation as int;
    lemma_listed_as(z, q);
    assert(names_recorded(z.session, z.run.r, z.last_collected) && z.run.r.invocations[q].steps
        == z.session.lists.2[q].steps) by {
        reveal(session_says);
        reveal(names_right);
        lemma_path(z.path, z.run.d, z.run.r);
        coral_runtime_execution::session::session_run::lemma_records_are(z.path.lists.2, z.run.r);
    }
    if z.session.kinds[q] is Tokens {
        lemma_output_step(z.session, z.run.r, z.last_collected, q, i, e.value.step);
    } else {
        lemma_round_step(z.session, z.run.r, z.last_collected, q, i, e.value.step);
    }
}

/// The host read of an output is an event of its record.
proof fn lemma_read_is_event<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
    ensures
        is_event(z.run.d, z.run.r, e.read),
{
    let (d, r, k) = (z.run.d, z.run.r, e.invocation as int);
    reveal(read_for);
    lemma_listed_as(z, k);
    assert(steps_of_subs(d, r, z.path.lists.2)) by {
        reveal(session_says);
        lemma_path(z.path, d, r);
        coral_runtime_execution::session::session_run::lemma_records_are(z.path.lists.2, r);
        lemma_listed_steps(d, r, z.path.lists.2);
    }
    reveal(steps_of_subs);
    assert(host_read_unit(
        d,
        r.invocations[k].plan,
        e.read.unit as int,
        DeviceId(f.host as nat),
        view_of(d, r, k, f),
    )) by {
        reveal(output_fact_ok);
    }
    reveal(host_read_unit);
    assert(r.invocations[k].units[e.read.unit as int].events.len() == 1);
}

/// **An output came back through a host read of its own record**, of the bytes that exit fact
/// `e.via` names.
proof fn lemma_emission_read_back<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>, i: int)
    requires
        session_says(z),
        0 <= i < z.run.r.emitted.len(),
    ensures
        emission_read_back(
            z.run.d,
            z.run.r,
            z.path.sides.ran(),
            z.last_collected,
            z.run.r.emitted[i],
        ),
{
    let (d, r, ran, e) = (z.run.d, z.run.r, z.path.sides.ran(), z.run.r.emitted[i]);
    let k = e.invocation as int;
    let (q, o) = lemma_found(z, i);
    lemma_says_emitted(z);
    assert(e.invocation <= z.last_collected) by {
        reveal(emitted_right);
        assert(z.session.emitted[i].invocation < z.last_collected + 1);
    }
    lemma_placed_of(z, e, q, o);
    lemma_step_listed(z, e, o.output_index);
    lemma_read_of(z, e, q, o);
    lemma_read_is_event(z, q, e, o.output_fact);
    let (f, st, src) = (o.output_fact, r.invocations[k], z.path.lists.1[q].src);
    let view = view_of(d, r, k, f);
    assert(f.exit == e.via) by {
        reveal(emitted_from);
    }
    assert(f.exit < exit_of(d, r, k).len() && (exit_of(
        d,
        r,
        k,
    )[f.exit as int] matches MemAssert::Stores { target, .. } && target.node == e.value.node)
        && dense_rows(view, BufferId(f.buffer as nat), f.at as nat, f.n as nat, f.width as nat))
        by {
        reveal(output_fact_ok);
    }
    lemma_two_views(z, q, e, f);
    assert(view_footprint(invocation_exit(st), st.args, view).subset_of(src.addrs())) by {
        reveal(view_ready);
    }
    lemma_slot_in_buffer(z, q, e, f);
    assert(src.len() > 0 && src.addrs().subset_of(
        buffer_bytes(st.args, d.plans[st.plan as int].frame, BufferId(f.buffer as nat)),
    )) by {
        reveal(slot_inside);
    }
    assert(view.cells.len() == 1 && view.cells[0].buffer == BufferId(f.buffer as nat)) by {
        reveal(dense_rows);
    }
    lemma_read_did(z, q, e, f);
    reveal(read_ran);
    let at = choose|at: (DeviceId, int)| #[trigger] read_ran_at(d, r, ran, e.read, src, at);
    assert(emission_read_by_host(d, r, ran, e, view, at)) by {
        reveal(emission_read_by_host);
        reveal(read_ran_at);
        reveal(read_for);
        assert(ran[at]->Read_src == src@);
    }
    reveal(emission_read_back);
}

/// **An output is one of those that its exit fact counts**, by the record's arguments alone.
proof fn lemma_row_below<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    f: OutputFact,
    i: int,
)
    requires
        session_says(z),
        e.invocation <= z.last_collected,
        output_place(z.session.kinds[e.invocation as int], i, e.value.step),
        output_fact_ok(
            z.run.d,
            z.run.r.invocations[e.invocation as int].plan,
            z.session.links.output,
            f,
        ),
    ensures
        0 <= i && row_below(z.run.d, z.run.r, e.invocation as int, f, i),
{
    let n = e.invocation as int;
    lemma_record_named(z, n);
    if let SubmittedAs::Tokens(b) = z.session.kinds[n] {
        let (x, j) = choose|x: int, j: int| #[trigger]
            gives(b, x, j) && output_count_before(b, x) + j == i && e.value.step == output_step(
                b,
                x,
                j,
            );
        lemma_emitting(b, x, b.requests@.len() as int);
        lemma_counts_past(z, n, f, b, (x, j));
    } else {
        let (m, block) = lemma_block_made(z, n);
        assert(z.path.opened.0.spec_plans()[z.run.r.invocations[n].plan as int].spec_table_places().picks is None)
            by {
            reveal(block_checked);
        }
        lemma_plan_says(z, n, f);
    }
}

/// A point of the exit fact has its place: the fact has no guard, and its one cell has an address
/// at the record's arguments.
proof fn lemma_row_placed<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
    pt: Point,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
        pt.len() == 3,
    ensures
        ({
            let (st, v) = (
                z.run.r.invocations[e.invocation as int],
                view_of(z.run.d, z.run.r, e.invocation as int, f),
            );
            &&& v.cells.len() == 1 && v.guards.len() == 0
            &&& v.cells[0].dtype.width > 0 && cell_addr(
                invocation_exit(st),
                st.args,
                pt,
                v.cells[0],
            ) is Some
        }),
{
    let (d, k) = (z.run.d, e.invocation as int);
    let st = z.run.r.invocations[k];
    let v = view_of(d, z.run.r, k, f);
    lemma_slot_placed(z, q, e, f);
    reveal(read_for);
    lemma_listed_as(z, k);
    assert(d.plans[st.plan as int].exit[f.exit as int] is Stores && dense_rows(
        v,
        BufferId(f.buffer as nat),
        f.at as nat,
        f.n as nat,
        f.width as nat,
    )) by {
        reveal(output_fact_ok);
    }
    reveal(dense_rows);
    lemma_offset_value(d, st.plan, z.session.links.output, f, st.args, pt);
    let c = v.cells[0];
    assert(eval_linear(st.args, pt, c.offset.linear) is Some);
    assert(sum_words(invocation_exit(st), st.args, pt, c.offset.words, c.offset.words.len())
        == Some(0int)) by {
        reveal_with_fuel(sum_words, 1);
    }
    assert(st.args.base.contains_key(c.buffer));
}

/// The view of an output's place is dense, and at a point of it the one cell is `width` bytes from
/// the cell's offset on.
proof fn lemma_place_bytes<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
    x: Point,
)
    requires
        session_says(z),
        read_for(z, q, e, f) && f.exit == e.via,
        in_box(
            z.run.r.invocations[e.invocation as int].args,
            x,
            view_of(z.run.d, z.run.r, e.invocation as int, f).rank,
            view_of(z.run.d, z.run.r, e.invocation as int, f).bounds,
        ),
    ensures
        ({
            let (st, v) = (
                z.run.r.invocations[e.invocation as int],
                view_of(z.run.d, z.run.r, e.invocation as int, f),
            );
            let c = v.cells[0];
            &&& exit_of(z.run.d, z.run.r, e.invocation as int)[f.exit as int] is Stores
                && v.cells.len() == 1
            &&& dense_rows(v, BufferId(f.buffer as nat), f.at as nat, f.n as nat, f.width as nat)
            &&& eval_linear(st.args, x, c.offset.linear) is Some && cell_bytes(
                invocation_exit(st),
                st.args,
                x,
                c,
            ) == byte_range(
                addr_plus(st.args.base[c.buffer], eval_linear(st.args, x, c.offset.linear)->Some_0),
                f.width as nat,
            )
        }),
{
    let v = view_of(z.run.d, z.run.r, e.invocation as int, f);
    assert(exit_of(z.run.d, z.run.r, e.invocation as int)[f.exit as int] is Stores && dense_rows(
        v,
        BufferId(f.buffer as nat),
        f.at as nat,
        f.n as nat,
        f.width as nat,
    )) by {
        reveal(read_for);
        reveal(output_fact_ok);
    }
    assert(v.rank == 3 && v.cells.len() == 1 && v.cells[0].dtype.width == f.width
        && v.cells[0].offset.words.len() == 0) by {
        reveal(dense_rows);
    }
    lemma_row_placed(z, q, e, f, x);
    reveal_with_fuel(sum_words, 1);
}

/// So two points of two rows have no byte in common.
proof fn lemma_two_places<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
    x: Point,
    y: Point,
)
    requires
        session_says(z),
        read_for(z, q, e, f) && f.exit == e.via,
        ({
            let (args, v) = (
                z.run.r.invocations[e.invocation as int].args,
                view_of(z.run.d, z.run.r, e.invocation as int, f),
            );
            in_box(args, x, v.rank, v.bounds) && in_box(args, y, v.rank, v.bounds) && x[0] != y[0]
        }),
    ensures
        ({
            let (st, c) = (
                z.run.r.invocations[e.invocation as int],
                view_of(z.run.d, z.run.r, e.invocation as int, f).cells[0],
            );
            cell_bytes(invocation_exit(st), st.args, x, c).disjoint(
                cell_bytes(invocation_exit(st), st.args, y, c),
            )
        }),
{
    lemma_place_bytes(z, q, e, f, x);
    lemma_place_bytes(z, q, e, f, y);
    lemma_dense_apart(
        view_of(z.run.d, z.run.r, e.invocation as int, f),
        (BufferId(f.buffer as nat), f.at as nat, f.n as nat, f.width as nat),
        z.run.r.invocations[e.invocation as int].args,
        x,
        y,
    );
}

/// Any two points of two rows of view `v`, which has one cell, have no byte in common.
spec fn rows_apart(m: Mem, args: Args, v: coral_spec::execution::memory::View) -> bool {
    forall|x: Point, y: Point|
        #![trigger cell_bytes(m, args, x, v.cells[0]), cell_bytes(m, args, y, v.cells[0])]
        in_box(args, x, v.rank, v.bounds) && in_box(args, y, v.rank, v.bounds) && x.len() > 0
            && y.len() > 0 && x[0] != y[0] ==> cell_bytes(m, args, x, v.cells[0]).disjoint(
            cell_bytes(m, args, y, v.cells[0]),
        )
}

/// An output's place is stored at its exit, in a view of one cell.
proof fn lemma_place_stored<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
        f.exit == e.via,
    ensures
        exit_of(z.run.d, z.run.r, e.invocation as int)[e.via as int] is Stores,
        view_of(z.run.d, z.run.r, e.invocation as int, f).cells.len() == 1,
{
    reveal(read_for);
    reveal(output_fact_ok);
    reveal(dense_rows);
}

/// The rows of an output's place lie apart.
proof fn lemma_rows_lie_apart<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
        f.exit == e.via,
    ensures
        rows_apart(
            invocation_exit(z.run.r.invocations[e.invocation as int]),
            z.run.r.invocations[e.invocation as int].args,
            view_of(z.run.d, z.run.r, e.invocation as int, f),
        ),
{
    let (m, args, v) = (
        invocation_exit(z.run.r.invocations[e.invocation as int]),
        z.run.r.invocations[e.invocation as int].args,
        view_of(z.run.d, z.run.r, e.invocation as int, f),
    );
    assert forall|x: Point, y: Point|
        #![trigger cell_bytes(m, args, x, v.cells[0]), cell_bytes(m, args, y, v.cells[0])]
        in_box(args, x, v.rank, v.bounds) && in_box(args, y, v.rank, v.bounds) && x.len() > 0
            && y.len() > 0 && x[0] != y[0] implies cell_bytes(m, args, x, v.cells[0]).disjoint(
        cell_bytes(m, args, y, v.cells[0]),
    ) by {
        lemma_two_places(z, q, e, f, x, y);
    }
}

/// Two items of one exit fact lie apart, where its view has one cell and that lies apart at any two
/// of its rows.
proof fn lemma_one_cell_apart(
    d: Deployment,
    r: Run,
    e: Emission,
    e2: Emission,
    v: coral_spec::execution::memory::View,
)
    requires
        e2.invocation == e.invocation && e2.via == e.via,
        v == exit_of(d, r, e.invocation as int)[e.via as int]->Stores_view && v.cells.len() == 1,
        rows_apart(
            invocation_exit(r.invocations[e.invocation as int]),
            r.invocations[e.invocation as int].args,
            v,
        ),
    ensures
        places_apart(d, r, e, e2),
{
    reveal(places_apart);
    let st = r.invocations[e.invocation as int];
    assert forall|p: Point, q: Point, c: int, c2: int|
        #![trigger cell_bytes(invocation_exit(st), st.args, p, v.cells[c]), cell_bytes(invocation_exit(st), st.args, q, v.cells[c2])]
        in_box(st.args, p, v.rank, v.bounds) && in_box(st.args, q, v.rank, v.bounds) && p.len() > 0
            && q.len() > 0 && p[0] != q[0] && 0 <= c < v.cells.len() && 0 <= c2
            < v.cells.len() implies cell_bytes(
        invocation_exit(st),
        st.args,
        p,
        v.cells[c],
    ).disjoint(cell_bytes(invocation_exit(st), st.args, q, v.cells[c2])) by {
        assert(c == 0 && c2 == 0);
    }
}

/// **Two rows that two outputs of one record came from have no byte in common**: both outputs left
/// at the one place of their plan, whose rows are packed (`dense_rows`, which verified startup
/// checked).
proof fn lemma_places_apart<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    e2: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
        f.exit == e.via && e2.invocation == e.invocation && e2.via == e.via,
    ensures
        places_apart(z.run.d, z.run.r, e, e2),
{
    lemma_place_stored(z, q, e, f);
    lemma_rows_lie_apart(z, q, e, f);
    lemma_one_cell_apart(
        z.run.d,
        z.run.r,
        e,
        e2,
        view_of(z.run.d, z.run.r, e.invocation as int, f),
    );
}

/// Two outputs of one record at one place are of one step.
proof fn lemma_one_row(kind: SubmittedAs, i: int, s: StepId, s2: StepId)
    requires
        output_place(kind, i, s) && output_place(kind, i, s2),
    ensures
        s == s2,
{
    if let SubmittedAs::Tokens(b) = kind {
        let x = choose|x: int, j: int| #[trigger]
            gives(b, x, j) && output_count_before(b, x) + j == i && s == output_step(b, x, j);
        let y = choose|x: int, j: int| #[trigger]
            gives(b, x, j) && output_count_before(b, x) + j == i && s2 == output_step(b, x, j);
        lemma_one_output(b, x, y);
    }
}

/// Two outputs of one record that left by one exit fact lie in rows that are apart.
proof fn lemma_two_apart<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>, i: int, j: int)
    requires
        session_says(z),
        0 <= i < z.run.r.emitted.len() && 0 <= j < z.run.r.emitted.len(),
        z.run.r.emitted[i].invocation == z.run.r.emitted[j].invocation
            && z.run.r.emitted[i].invocation <= z.last_collected,
    ensures
        places_apart(z.run.d, z.run.r, z.run.r.emitted[i], z.run.r.emitted[j]),
{
    let (e, e2) = (z.run.r.emitted[i], z.run.r.emitted[j]);
    let ((q, o), (q2, o2)) = (lemma_found(z, i), lemma_found(z, j));
    assert(o.output_fact.exit == e.via && o2.output_fact.exit == e2.via && o.output_fact
        == o2.output_fact) by {
        reveal(emitted_from);
    }
    lemma_read_of(z, e, q, o);
    lemma_places_apart(z, q, e, e2, o.output_fact);
}

/// Output `i` of those written down came back in row `row`.
spec fn in_row<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>, i: int, row: int) -> bool {
    exists|q: int, o: Returned| #[trigger]
        emitted_from(z.session, z.run, z.run.r.emitted[i], q, o) && o.output_index == row
}

/// Which returned output emission `i` is, whose row is `row`: one of a record before the end, by
/// the exit that the emission names.
proof fn lemma_row_from<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    i: int,
    row: int,
) -> (of: (int, Returned))
    requires
        session_says(z),
        0 <= i < z.run.r.emitted.len(),
        in_row(z, i, row),
    ensures
        z.run.r.emitted[i].invocation <= z.last_collected,
        emitted_from(z.session, z.run, z.run.r.emitted[i], of.0, of.1) && of.1.output_index == row
            && of.1.output_fact.exit == z.run.r.emitted[i].via,
{
    lemma_says_emitted(z);
    let (q, o) = choose|q: int, o: Returned| #[trigger]
        emitted_from(z.session, z.run, z.run.r.emitted[i], q, o) && o.output_index == row;
    assert(z.run.r.emitted[i].invocation <= z.last_collected) by {
        reveal(emitted_right);
        assert(z.session.emitted[i].invocation < z.last_collected + 1);
    }
    assert(o.output_fact.exit == z.run.r.emitted[i].via) by {
        reveal(emitted_from);
    }
    (q, o)
}

/// The view of an output's place is the one that its exit fact states, and its rows are dense.
proof fn lemma_dense_place<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        read_for(z, q, e, f) && f.exit == e.via,
    ensures
        exit_of(z.run.d, z.run.r, e.invocation as int)[e.via as int] matches MemAssert::Stores {
            view,
            ..
        } && view == view_of(z.run.d, z.run.r, e.invocation as int, f),
        dense_rows(
            view_of(z.run.d, z.run.r, e.invocation as int, f),
            BufferId(f.buffer as nat),
            f.at as nat,
            f.n as nat,
            f.width as nat,
        ),
{
    reveal(read_for);
    reveal(output_fact_ok);
}

/// The first element of a row below the record's rows is a point of the view.
proof fn lemma_first_point(d: Deployment, r: Run, k: int, f: OutputFact, i: int)
    requires
        0 <= i && row_below(d, r, k, f, i),
        dense_rows(
            view_of(d, r, k, f),
            BufferId(f.buffer as nat),
            f.at as nat,
            f.n as nat,
            f.width as nat,
        ),
    ensures
        in_box(
            r.invocations[k].args,
            row_pt(i, 0),
            view_of(d, r, k, f).rank,
            view_of(d, r, k, f).bounds,
        ),
{
    lemma_rows_boxed(d, r, k, f, i);
    assert(f.n > 0) by {
        reveal(dense_rows);
    }
}

/// A point of the exit fact's view, in row `i` and with an address for its one cell, is what counts
/// the row.
proof fn lemma_counted_by(
    d: Deployment,
    r: Run,
    e: Emission,
    v: coral_spec::execution::memory::View,
    i: int,
    pt: Point,
)
    requires
        exit_of(d, r, e.invocation as int)[e.via as int] matches MemAssert::Stores { view, .. }
            && view == v,
        in_box(r.invocations[e.invocation as int].args, pt, v.rank, v.bounds) && pt.len() > 0
            && pt[0] == i,
        v.cells.len() == 1 && v.guards.len() == 0 && v.cells[0].dtype.width > 0,
        cell_addr(
            invocation_exit(r.invocations[e.invocation as int]),
            r.invocations[e.invocation as int].args,
            pt,
            v.cells[0],
        ) is Some,
    ensures
        emitted_item_counted(d, r, e, i),
{
    reveal(emitted_item_counted);
}

/// A row below the record's rows is one that the exit fact counts: its first element is a point of
/// the fact's view.
proof fn lemma_row_counted<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
    i: int,
)
    requires
        session_says(z),
        read_for(z, q, e, f) && f.exit == e.via,
        0 <= i && row_below(z.run.d, z.run.r, e.invocation as int, f, i),
    ensures
        emitted_item_counted(z.run.d, z.run.r, e, i),
{
    lemma_dense_place(z, q, e, f);
    lemma_first_point(z.run.d, z.run.r, e.invocation as int, f, i);
    lemma_row_placed(z, q, e, f, row_pt(i, 0));
    lemma_counted_by(
        z.run.d,
        z.run.r,
        e,
        view_of(z.run.d, z.run.r, e.invocation as int, f),
        i,
        row_pt(i, 0),
    );
}

/// Output `i` came back in row `row`: a row of its record that holds the output's step, and one
/// that its exit fact counts.
proof fn lemma_row_kept<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>, i: int, row: int)
    requires
        session_says(z),
        0 <= i < z.run.r.emitted.len(),
        in_row(z, i, row),
    ensures
        z.run.r.emitted[i].invocation <= z.last_collected,
        output_place(
            z.session.kinds[z.run.r.emitted[i].invocation as int],
            row,
            z.run.r.emitted[i].value.step,
        ),
        emitted_item_counted(z.run.d, z.run.r, z.run.r.emitted[i], row),
{
    let e = z.run.r.emitted[i];
    let (q, o) = lemma_row_from(z, i, row);
    lemma_placed_of(z, e, q, o);
    lemma_row_below(z, e, o.output_fact, o.output_index);
    lemma_read_of(z, e, q, o);
    lemma_row_counted(z, q, e, o.output_fact, row);
}

/// **Each output has a row of its own** among those that its exit fact counts.
proof fn lemma_emissions_apart<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>)
    requires
        session_says(z),
    ensures
        emissions_apart(z.run.d, z.run.r),
{
    let (d, r) = (z.run.d, z.run.r);
    let row = |i: int| choose|y: int| in_row(z, i, y);
    assert forall|i: int| 0 <= i < r.emitted.len() implies (#[trigger] r.emitted[i]).invocation
        <= z.last_collected && output_place(
        z.session.kinds[r.emitted[i].invocation as int],
        row(i),
        r.emitted[i].value.step,
    ) && emitted_item_counted(d, r, r.emitted[i], row(i)) by {
        let (q0, o0) = lemma_found(z, i);
        assert(in_row(z, i, o0.output_index));
        lemma_row_kept(z, i, row(i));
    }
    assert(emission_items_apart(d, r, row)) by {
        reveal(emission_items_apart);
        assert forall|i: int, j: int|
            0 <= i < r.emitted.len() && 0 <= j < r.emitted.len() && (
            #[trigger] r.emitted[i]).invocation == (
            #[trigger] r.emitted[j]).invocation implies places_apart(
            d,
            r,
            r.emitted[i],
            r.emitted[j],
        ) by {
            lemma_two_apart(z, i, j);
        }
        assert forall|i: int, j: int|
            0 <= i < r.emitted.len() && 0 <= j < r.emitted.len() && (
            #[trigger] r.emitted[i]).invocation == (#[trigger] r.emitted[j]).invocation
                && r.emitted[i].via == r.emitted[j].via && row(i) == row(
                j,
            ) implies r.emitted[i].value.step == r.emitted[j].value.step by {
            lemma_one_row(
                z.session.kinds[r.emitted[i].invocation as int],
                row(i),
                r.emitted[i].value.step,
                r.emitted[j].value.step,
            );
        }
    }
    reveal(emissions_apart);
}

/// **The statement holds of a session's run**, for its records `0..=k`.
pub(in crate::execution_state) proof fn lemma_records_sent_and_emissions_read_back<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
        submitted_launches_ok(w.d, w.r),
        input_bounds_ok(s.path.view().opened.1.raw),
    ensures
        invocations_sent_and_emissions_read_back(w.d, w.r, s.path.view().sides.ran(), k),
{
    let z = OutputProofInputs {
        path: s.path.view(),
        session: s.session(),
        written: s.written(),
        run: w,
        last_collected: k,
    };
    lemma_session_lines(s, w, k, ck);
    lemma_session_says(s, w, k, ck);
    assert(path_holds(z.path, w.d, w.r) && k < z.path.next) by {
        reveal(session_says);
    }
    lemma_records_sent(z.path, w.d, w.r, k);
    reveal(emissions_read_back);
    assert forall|i: int| 0 <= i < w.r.emitted.len() implies emission_read_back(
        w.d,
        w.r,
        z.path.sides.ran(),
        k,
        #[trigger] w.r.emitted[i],
    ) by {
        lemma_emission_read_back(z, i);
    }
    lemma_emissions_apart(z);
}

} // verus!

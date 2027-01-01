//! **A block that closes in a record is written there by an earlier unit, and read from where it
//! was written** (`lemma_live_writes`). This speaks of every token record up to a finished one, and
//! of every unit and every port that has one item for each closed block of a chain. Each point of
//! the port whose block ends at a place that is new in the record loads, at one address, the
//! element that a point of an earlier unit's output stores, of one value: that of the chain's step
//! at that place, which that unit, or one before it, computes. And each point, new or old, loads
//! its own request's cached position of the session's own store (`live_reads`), which for the older
//! places names the last writer among the records before.
//!
//! **Nobody writes over it before it is read**, whatever values a unit would store: for a new place
//! no unit between the two stores a byte there (`written_there`), and for an older one no unit of
//! the record does (`older_rows`).
//!
//! **A port with the blocks from before the record alone has no new place** (`lemma_older_place`):
//! its own guards end it before the request's old length. So no earlier unit is asked for it.
//!
//! **What it leaves to the values**: that a unit which copies the value got it from the one that
//! computed it (the plan verifier's reaching definitions). And that the kernel stored the right
//! numbers is its own contract.
//!
//! The parts: the plan verifier has the writer (`closed_block_reads`, data against data) and
//! verified startup its slots (`names::step_write`), the record's block holds the slots where that
//! unit starts and ends (`words_there`), and the ground of the read (`live_reads`) gives the
//! point's request, place and page.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::live_reads::{
    first_of, has_older_alone, lemma_point_said_at, lemma_point_there, lemma_read_ground,
    lemma_reads_own, loads_own, of_session, older_found, port_found, read_ground,
};
use super::live_reads::{PortFound, ReadGround, StoreRead};
#[cfg(verus_keep_ghost)]
use super::older_rows::{left_alone, lemma_older_left};
#[cfg(verus_keep_ghost)]
use super::serving_names::{lemma_session_ground, read_block, serving_at};
#[cfg(verus_keep_ghost)]
use super::serving_paged::{
    found_here, lemma_reads, lemma_store_here, paged_at, paged_run, paging_base, paging_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{kept_for, lemma_recorded_lines};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::kept_there::lemma_kept_agree;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::live_read::{batch_read, read_over, reads_own_position};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::closed_block_reads::unit_data;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::{
    all_tokens, has_tokens, is_port_as_step, lemma_token_bound, parameter_plus, port_as_step,
    said_as_step, step_point, unit::unit_as_step,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::step_write::{
    block_written, is_item, lemma_writer_items, lemma_written_there, new_place, page_buffer,
    store_of, token_read, write_found, written_there,
};
use coral_runtime_execution::session::names::step_write::{StepPlace, StepWrite};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::store_cells::{cell_of_fact, cell_on, lemma_moved_word};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::words::{blocks_read, names_words, unit_words};
use coral_runtime_execution::session::names::words_there::SentBlock;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::words_there::rows_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    lemma_named_lines, named_as, batched_requests_of_kind, step_across::names_over, SubmittedAs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::{
    first_listed_page, lemma_page_value, page_of, page_read, pages_at, record_batched_requests,
};
use coral_runtime_execution::session::covers::JudgedTables;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::BatchEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{
    frame_names, lemma_position_names_step, first_token_index,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::tokens_before;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::by_blocks;
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::counts_before;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::closed_block_reads::block_of;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
#[cfg(verus_keep_ghost)]
use coral_plan_units::own_pages::{
    lemma_older_pages, member_place, member_places, older_form, page_places,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::entry as entry_at;
use coral_plan_units::read_points::ReadForm;
#[cfg(verus_keep_ghost)]
use coral_plan_units::read_points::lemma_port_parts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::{cells_load, found_at, found_by_page, page_word};
use coral_plan_dataflow::kept_named::PageKey;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, plan_unit};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The place that point `pt` of the read `o` stands for is one that its record runs.
// verus-lint: allow(no-new-open-spec): one comparison
pub(super) open spec fn is_new_place(o: StoreRead, pt: Point) -> bool {
    o.h.paged_run.records[o.h.record].taken.requests[pt[3]].old <= closing_place(o.block, pt[1])
}

/// **What the point loads was stored in this record**, by `written_there`: an earlier unit's output
/// has a point of the same value, element and address, and the value is that of the step at the
/// point's place of the request's chain, computed by that unit or one before it.
#[verifier::opaque]
pub(super) open spec fn loads_written(
    d: Deployment,
    o: StoreRead,
    on: (int, int),
    pt: Point,
) -> bool {
    let step = o.h.paged_run.records[o.h.record].taken.requests[pt[3]].chain[closing_place(
        o.block,
        pt[1],
    )];
    exists|y: StepWrite| #[trigger] written_there(d, o.h.r.invocations[o.h.record], on, pt, step, y)
}

/// The batch token of place `x` of batched request `s` names the same step as the place does.
spec fn step_named(names: Names, bt: Batch, s: int, x: int) -> bool {
    let key = ItemKey { group: -2, index: tokens_before(bt, s) + x - bt.requests@[s].old };
    names.contains_key(key) && names[key] == names[ItemKey { group: s, index: x }]
}

/// Each place that the record runs has two keys, its request's and its batch token's, and both name
/// one step.
#[verifier::opaque]
spec fn new_places_named(names: Names, bt: Batch) -> bool {
    forall|s: int, x: int|
        0 <= s < bt.requests@.len() && bt.requests@[s].old <= x < bt.requests@[s].old
            + bt.requests@[s].count ==> #[trigger] names.contains_key(
            ItemKey { group: s, index: x },
        ) && step_named(names, bt, s, x)
}

/// The new places of a token record are named so.
proof fn lemma_places_named(names: Names, bt: Batch, prev: Seq<StepId>)
    requires
        bt.wf(),
        names_over(
            names,
            SubmittedAs::Tokens(bt),
            batched_requests_of_kind(SubmittedAs::Tokens(bt)).names(StepId(0)),
            prev,
        ),
    ensures
        new_places_named(names, bt),
{
    reveal(new_places_named);
    let (b, kind) = (bt.den(), SubmittedAs::Tokens(bt));
    let own = frame_names(b, StepId(0));
    assert(batched_requests_of_kind(kind).names(StepId(0)) == own);
    bt.lemma_batch();
    assert forall|s: int, x: int|
        0 <= s < bt.requests@.len() && bt.requests@[s].old <= x < bt.requests@[s].old
            + bt.requests@[s].count implies #[trigger] names.contains_key(
        ItemKey { group: s, index: x },
    ) && step_named(names, bt, s, x) by {
        assert(b[s].wf() && b[s].chain.len() == bt.requests@[s].old + bt.requests@[s].count) by {
            reveal(Batch::wf);
            reveal(BatchEntry::wf);
            assert(bt.requests@[s].wf());
        }
        lemma_position_names_step(b, StepId(0), s, x);
        lemma_kept_agree(names, kind, own, prev, ItemKey { group: s, index: x });
        lemma_kept_agree(
            names,
            kind,
            own,
            prev,
            ItemKey { group: -2, index: tokens_before(bt, s) + x - bt.requests@[s].old },
        );
    }
}

/// The batch token of a new place is at or before the one that reads it, so it is one of the unit's
/// items.
proof fn lemma_row_there(mem: (Mem, Args), f: ReadForm, bt: Batch, pt: Point, place: int)
    requires
        batch_read(mem.0, mem.1, f, bt) && 0 <= pt[3] < bt.requests@.len() && f.request_of(
            mem.0,
            mem.1,
            pt[0],
            pt[3],
        ),
        bt.requests@[pt[3]].old <= place < f.own(mem.0, mem.1, pt[0], pt[3]),
    ensures
        0 <= tokens_before(bt, pt[3]) + place - bt.requests@[pt[3]].old <= pt[0],
{
    reveal(batch_read);
    let s = pt[3];
    bt.lemma_batch();
    lemma_starts_grow(bt, s);
    assert(first_token_index(bt.den(), s + 1) == first_token_index(bt.den(), s)
        + bt.den()[s].count);
    assert(entry_at(mem.0, mem.1, f.lens, s) == Some(bt.requests@[s].old + bt.requests@[s].count));
}

/// No batched request starts before batch token 0.
proof fn lemma_starts_grow(bt: Batch, s: int)
    ensures
        0 <= first_token_index(bt.den(), s),
    decreases s,
{
    if s > 0 {
        lemma_starts_grow(bt, s - 1);
    }
}

/// The page word that the port loads at a point is the page that the request lists for the point's
/// place.
proof fn lemma_page_there(
    mem: (Mem, Args),
    v: View,
    a: MemAssert,
    by: (PageKey, int, JudgedTables),
    pt: Point,
)
    requires
        a matches MemAssert::Stores { view, .. } && view.cells.len() == 1 && v.cells.len() == 1
            && cell_on(v.cells[0], view.cells[0]),
        found_at(a, by.0, None) && pages_at(mem.0, mem.1, by.0, by.1, by.2) && pt.len() == 6,
        0 <= pt[3] < by.2.batch.requests@.len() && first_listed_page(by.2, pt[3]) == 0 && 0
            <= pt[4],
        pt[4] * by.2.cells.cells < by.2.batch.requests@[pt[3]].old
            + by.2.batch.requests@[pt[3]].count,
    ensures
        v.cells[0].offset.words.len() == 1 && v.cells[0].offset.words[0].1.buffer == BufferId(
            by.0.table as nat,
        ),
        word_value(mem.0, mem.1, pt, v.cells[0].offset.words[0].1) == Some(
            page_of(by.2, pt[3], pt[4]),
        ),
{
    let ((m, args), (key, block, j), c) = (mem, by, a->Stores_view.cells[0]);
    assert(c.offset.words.len() == 1 && c.offset.words[0].1 == page_word(key)) by {
        reveal(cells_load);
    }
    lemma_moved_word(m, args, pt, v.cells[0], c);
    lemma_page_value(key, m, args, pt.skip(1));
    assert(page_read(m, args, key, pt[3], pt[4]) == Some(page_of(j, pt[3], pt[4]))) by {
        reveal(pages_at);
        assert(page_read(m, args, key, pt[3], pt[4]) == Some(
            page_of(j, pt[3], first_listed_page(j, pt[3]) + pt[4]),
        ));
    }
}

/// Verified startup found the writer in the port's own store: of a port that has the blocks which
/// the record closes.
proof fn lemma_writer<U>(z: ReadGround<U>, at: (int, int, int), by: (SentBlock, Batch)) -> (w: (
    int,
    int,
))
    requires
        read_ground(z, at, by.0, by.1) && by.0 == read_block(z.g.x, z.g.lw.r, at.0),
        by_blocks(z.y.bd.inputs@[at.2].index.den()) && !has_older_alone(z.y, at.2),
        page_buffer(z.y.kd, at.2) == BufferIx(z.key.table),
    ensures
        write_found(
            z.g.x.raw,
            z.g.lw.r.invocations[at.0].plan as int,
            by.0.table_places.cells@[z.g.e].at,
            w,
            (at.1, at.2),
        ),
        0 <= z.g.e < by.0.table_places.cells@.len() && by.0.table_places.cells@[z.g.e].at
            == paged_at(z.g, at.0).tables.cells,
        by.0.made.pages[z.g.e] == paged_at(z.g, at.0).tables.pages,
{
    reveal(read_ground);
    let ((n, u, p), g, (b, bt)) = (at, z.g, by);
    let (dx, q) = (g.x.raw, g.lw.r.invocations[n].plan as int);
    let fact = dx.plans@[q].entry@[z.y.x];
    assert(names_words(dx, q, b.table_places)) by {
        reveal(rows_read);
    }
    assert(unit_words(dx, q, b.table_places, u)) by {
        reveal(names_words);
    }
    assert(block_written(dx, q, b.table_places, u, p)) by {
        reveal(unit_words);
    }
    assert(0 <= z.y.x < dx.plans@[q].entry@.len()) by {
        reveal(cell_of_fact);
    }
    let table = page_buffer(z.y.kd, p);
    assert(exists|e: int, w: (int, int)|
        store_of(b.table_places, e, table) && #[trigger] write_found(
            dx,
            q,
            b.table_places.cells@[e].at,
            w,
            (u, p),
        )) by {
        reveal(block_written);
        reveal(has_older_alone);
    }
    let (e, w) = choose|e: int, w: (int, int)|
        store_of(b.table_places, e, table) && #[trigger] write_found(
            dx,
            q,
            b.table_places.cells@[e].at,
            w,
            (u, p),
        );
    lemma_reads(dx, q, z.y.x);
    assert(found_by_page(fact.den(), z.key)) by {
        reveal(found_by_page);
    }
    assert(b.table_places == g.x.opened[q].spec_table_places()) by {
        reveal(paging_base);
    }
    lemma_store_here(g, n, table, e);
    w
}

/// The unit's items are counted by one parameter, and its port has a point for each: of a unit that
/// was asked as the step's, that of the GPU's own tokens.
proof fn lemma_own_count(dx: DeploymentData, q: int, on: (int, int), y: PortFound) -> (own: ParamId)
    requires
        0 <= q && y.kd == unit_data(dx, q, on.0).0 && y.bd == unit_data(dx, q, on.0).1,
        0 <= on.1 < y.kd.inputs@.len() == y.bd.inputs@.len(),
        contract_of(dx.den(), q as nat, on.0).items == y.kd.items.den(),
        y.by is None ==> y.ks == (y.kd, y.bd),
        y.by matches Some(x) ==> unit_as_step(dx, q, on.0, y.ks, x),
        y.f.port(y.ks.0.inputs@[on.1].den(), y.ks.0.items.den()),
    ensures
        y.kd.items.den() == (Affine { linear: parameter_plus(own, 0), words: seq![] }),
        y.kd.inputs@[on.1].den().view.bounds[0] == parameter_plus(own, 0),
        y.by matches Some(x) ==> has_tokens(dx.den(), q as nat, on.0, x),
{
    let (v, said) = (y.kd.inputs@[on.1].den().view, y.ks.0.inputs@[on.1].den().view);
    assert(said.bounds[0] == y.ks.0.items.den().linear) by {
        reveal(ReadForm::port);
    }
    match y.by {
        None => {
            let own = ParamId(y.f.token_count_param as nat);
            assert(y.kd.items.den() == (Affine { linear: parameter_plus(own, 0), words: seq![] }))
                by {
                reveal(ReadForm::port);
            }
            own
        },
        Some(x) => {
            assert(port_as_step((y.kd, y.bd), y.ks, on.1, x) && y.ks.0.items.den() == all_tokens(x)
                && has_tokens(dx.den(), q as nat, on.0, x)) by {
                reveal(unit_as_step);
            }
            assert(y.kd.items.den() == (Affine { linear: parameter_plus(x.own, 0), words: seq![] }))
                by {
                reveal(has_tokens);
            }
            assert(said.bounds.len() == 6) by {
                reveal(ReadForm::port);
                reveal(coral_plan_units::paged_read::TokenStarts::shape);
            }
            // A port that stays as it is does not count the step's tokens.
            let (t, t2) = (y.bd.inputs@[on.1].den(), y.ks.1.inputs@[on.1].den());
            assert(said_as_step((v, t), v.guards, (said, t2), x)) by {
                reveal(port_as_step);
                reveal(is_port_as_step);
            }
            assert(v.bounds[0] == parameter_plus(x.own, 0)) by {
                reveal(said_as_step);
            }
            x.own
        },
    }
}

/// The unit's items are the live batch tokens, and each up to the point's own is an item of the
/// unit `w` that stores there.
proof fn lemma_token_item<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    pt: Point,
    w: (int, int),
    t: int,
)
    requires
        read_ground(z, at, by.0, by.1) && 0 <= t <= pt[0] + first_of(z.y.by),
        !has_older_alone(z.y, at.2),
        point_ok(
            entry(z.g.lw.r.invocations[at.0].units[at.1]),
            z.g.lw.r.invocations[at.0].args,
            z.y.kd.inputs@[at.2].view.den(),
            pt,
        ),
        write_found(
            z.g.x.raw,
            z.g.lw.r.invocations[at.0].plan as int,
            by.0.table_places.cells@[z.g.e].at,
            w,
            (at.1, at.2),
        ),
    ensures
        is_item(
            unit_data(z.g.x.raw, z.g.lw.r.invocations[at.0].plan as int, w.0).0,
            z.g.lw.r.invocations[at.0].args,
            t,
        ),
{
    let ((n, u, p), g, y) = (at, z.g, z.y);
    let (st, port) = (g.lw.r.invocations[n], y.kd.inputs@[p].den());
    let (m, args, q, dx) = (entry(st.units[u]), st.args, st.plan as int, g.x.raw);
    assert(port_found(dx, q, by.0, (u, p), y) && input_bounds_ok(dx) && unfinished_physical(
        dx.den(),
        g.lw.r,
        g.lw.last_record,
    ) && 0 <= n <= g.lw.last_record && q < dx.plans@.len() && port == contract_of(
        dx.den(),
        st.plan,
        u,
    ).inputs[p] && contract_of(dx.den(), st.plan, u).items == y.kd.items.den()) by {
        reveal(read_ground);
    }
    lemma_point_said_at(z, at, by, (m, args, port), pt);
    let own = lemma_own_count(dx, q, (u, p), y);
    lemma_token_bound(args, pt, own);
    lemma_token_bound(args, Seq::empty(), own);
    assert(token_read(dx, q, u, args, t)) by {
        reveal(token_read);
    }
    lemma_writer_items(
        g.x.raw,
        g.lw.r,
        (g.lw.last_record, n),
        by.0.table_places.cells@[g.e].at,
        ((u, p), w),
        t,
    );
}

/// **The point's place, where it is new in the record**, in the form in which its write is looked
/// up.
proof fn lemma_new_place<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    pt: Point,
) -> (o: ((int, int), StepPlace))
    requires
        read_ground(z, at, by.0, by.1) && by.0 == read_block(z.g.x, z.g.lw.r, at.0),
        by_blocks(z.y.bd.inputs@[at.2].index.den()) && !has_older_alone(z.y, at.2),
        point_ok(
            entry(z.g.lw.r.invocations[at.0].units[at.1]),
            z.g.lw.r.invocations[at.0].args,
            z.y.kd.inputs@[at.2].view.den(),
            pt,
        ),
        is_new_place(z.beside(at.0), pt) && new_places_named(
            z.g.lw.r.invocations[at.0].names,
            by.1,
        ),
    ensures
        write_found(
            z.g.x.raw,
            z.g.lw.r.invocations[at.0].plan as int,
            by.0.table_places.cells@[o.1.store_index].at,
            o.0,
            (at.1, at.2),
        ) && 0 <= o.1.store_index < by.0.table_places.cells@.len(),
        new_place(z.g.x.raw, z.g.lw.r.invocations[at.0], by.0, by.1, ((at.1, at.2), o.0), pt, o.1),
        o.1.step == z.beside(
            at.0,
        ).h.paged_run.records[at.0].taken.requests[pt[3]].chain[member_place(z.y.f, pt[1])],
{
    reveal(read_ground);
    reveal(cell_of_fact);
    let ((n, u, p), g, f, (b, bt)) = (at, z.g, z.y.f, by);
    let (st, port) = (g.lw.r.invocations[n], z.y.kd.inputs@[p].den());
    let (m, args, v) = (entry(st.units[u]), st.args, port.view);
    let (said, items) = (z.y.ks.0.inputs@[p].den(), z.y.ks.0.items.den());
    let far = step_point(pt, first_of(z.y.by));
    let (h, j) = (z.beside(n).h, paged_at(g, n).tables);
    let (fact, kk) = (
        g.x.raw.plans@[st.plan as int].entry@[z.y.x],
        block_of(z.y.bd.inputs@[p].index.den()),
    );
    let (place, req) = (member_place(f, pt[1]), pt[3]);
    assert(h.paged_run.records[n] == paged_at(g, n));
    lemma_point_there(z, at, by, (m, args, port), pt);
    lemma_point_said_at(z, at, by, (m, args, port), pt);
    assert(first_listed_page(j, req) == 0 && 0 <= req < bt.requests@.len() && place
        < bt.requests@[req].old + bt.requests@[req].count
        && h.paged_run.records[n].taken.requests[req].old == bt.requests@[req].old && 0 <= page_of(
        j,
        req,
        pt[4],
    )) by {
        reveal(reads_own_position);
        reveal(record_batched_requests);
    }
    assert(page_places(f) == j.cells.cells) by {
        reveal(read_over);
    }
    vstd::arithmetic::mul::lemma_mul_is_commutative(j.cells.cells as int, pt[4]);
    lemma_page_there((m, args), v, fact.den(), (z.key, kk, j), pt);
    assert(page_buffer(z.y.kd, p) == BufferIx(z.key.table)) by {
        reveal(ViewData::den);
        assert(v.cells[0] == z.y.kd.inputs@[p].view.cells@[0].den());
        assert(v.cells[0].offset.words[0].1
            == z.y.kd.inputs@[p].view.cells@[0].offset.words@[0].1.den());
    }
    let w = lemma_writer(z, at, by);
    lemma_row_there((m, args), f, bt, far, place);
    lemma_port_parts(f, said, items);
    assert(member_places(f) == kk && v.bounds[5].constant == f.r.pp) by {
        reveal(blocks_read);
        reveal(coral_plan_units::paged_read::TokenStarts::shape);
    }
    let x = StepPlace {
        store_index: g.e,
        step: h.paged_run.records[n].taken.requests[req].chain[place],
    };
    assert(st.names.contains_key(ItemKey { group: req, index: place }) && st.names[ItemKey {
        group: req,
        index: place,
    }] == x.step) by {
        reveal(reads_own_position);
    }
    let t = tokens_before(bt, req) + place - bt.requests@[req].old;
    lemma_token_item(z, at, by, pt, w, t);
    reveal(new_places_named);
    reveal(new_place);
    (w, x)
}

/// The port as the plan data has it.
proof fn lemma_ground_port<U>(z: ReadGround<U>, at: (int, int, int), by: (SentBlock, Batch))
    requires
        read_ground(z, at, by.0, by.1),
    ensures
        contract_of(z.g.x.raw.den(), z.g.lw.r.invocations[at.0].plan, at.1).inputs[at.2]
            == z.y.kd.inputs@[at.2].den(),
{
    reveal(read_ground);
}

/// The place of a point of a read of older blocks is below the length that its request had before
/// the record, where the read's tables have the batch's words.
proof fn lemma_below_old(mem: (Mem, Args), f: ReadForm, v: View, bt: Batch, pt: Point)
    requires
        older_form(f, v) && point_ok(mem.0, mem.1, v, pt) && batch_read(mem.0, mem.1, f, bt),
        pt.len() == 6 && 0 <= pt[3] < bt.requests@.len(),
    ensures
        member_place(f, pt[1]) < bt.requests@[pt[3]].old,
{
    let ((m, args), s) = (mem, pt[3]);
    lemma_older_pages(m, args, f, v, pt);
    assert(entry_at(m, args, f.lens, s) == Some(bt.requests@[s].old + bt.requests@[s].count)
        && entry_at(m, args, f.r.b, s) == Some(tokens_before(bt, s)) && entry_at(
        m,
        args,
        f.r.b,
        s + 1,
    ) == Some(tokens_before(bt, s + 1))) by {
        reveal(batch_read);
    }
    bt.lemma_batch();
    assert(first_token_index(bt.den(), s + 1) == first_token_index(bt.den(), s)
        + bt.den()[s].count);
}

/// **No place of a port with the older blocks alone is new**: its own guards end it before the
/// request's old length.
proof fn lemma_older_place<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    pt: Point,
)
    requires
        read_ground(z, at, by.0, by.1) && has_older_alone(z.y, at.2),
        point_ok(
            entry(z.g.lw.r.invocations[at.0].units[at.1]),
            z.g.lw.r.invocations[at.0].args,
            z.y.kd.inputs@[at.2].view.den(),
            pt,
        ),
    ensures
        !is_new_place(z.beside(at.0), pt),
{
    let ((n, u, p), f, bt) = (at, z.y.f, by.1);
    let (st, v) = (z.g.lw.r.invocations[n], z.y.kd.inputs@[p].view.den());
    let (m, args, h, s) = (entry(st.units[u]), st.args, z.beside(n).h, pt[3]);
    lemma_ground_port(z, at, by);
    lemma_point_there(z, at, by, (m, args, z.y.kd.inputs@[p].den()), pt);
    assert(older_form(f, v) && batch_read(m, args, f, bt) && h.ready()
        && h.paged_run.records[n].tables.batch == bt) by {
        reveal(read_ground);
        reveal(older_found);
        assert(h.paged_run.records[n] == paged_at(z.g, n));
    }
    assert(0 <= s < bt.requests@.len() && h.paged_run.records[n].taken.requests[s].old
        == bt.requests@[s].old) by {
        reveal(reads_own_position);
        reveal(record_batched_requests);
    }
    lemma_below_old((m, args), f, v, bt, pt);
}

/// The port's kind, as the contract has it.
proof fn lemma_ground_kind<U>(z: ReadGround<U>, at: (int, int, int), by: (SentBlock, Batch))
    requires
        read_ground(z, at, by.0, by.1),
    ensures
        ({
            let port = contract_of(
                z.g.x.raw.den(),
                z.g.lw.r.invocations[at.0].plan,
                at.1,
            ).inputs[at.2];
            counts_before(port.view, port.members) == has_older_alone(z.y, at.2)
        }),
{
    lemma_ground_port(z, at, by);
    reveal(has_older_alone);
}

/// A point whose place is new loads what an earlier unit stored there.
proof fn lemma_point_written<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    pt: Point,
)
    requires
        read_ground(z, at, by.0, by.1) && by.0 == read_block(z.g.x, z.g.lw.r, at.0),
        !has_older_alone(z.y, at.2),
        point_ok(
            entry(z.g.lw.r.invocations[at.0].units[at.1]),
            z.g.lw.r.invocations[at.0].args,
            z.y.kd.inputs@[at.2].view.den(),
            pt,
        ),
        is_new_place(z.beside(at.0), pt) && new_places_named(
            z.g.lw.r.invocations[at.0].names,
            by.1,
        ),
    ensures
        loads_written(z.g.x.raw.den(), z.beside(at.0), (at.1, at.2), pt),
{
    let ((n, u, p), dx, r) = (at, z.g.x.raw, z.g.lw.r);
    assert(input_bounds_ok(dx) && unfinished_physical(dx.den(), r, z.g.lw.last_record) && rows_read(
        dx,
        r,
        n,
        by.0,
        by.1,
    ) && 0 <= n <= z.g.lw.last_record && r.invocations[n].plan < dx.plans@.len() && z.y.bd
        == dx.plans@[r.invocations[n].plan as int].units@[u].binding && by_blocks(
        z.y.bd.inputs@[p].index.den(),
    )) by {
        reveal(read_ground);
        reveal(blocks_read);
    }
    let (w, x) = lemma_new_place(z, at, by, pt);
    let y = lemma_written_there(dx, r, (z.g.lw.last_record, n), by, ((u, p), w), pt, x);
    let o = z.beside(n);
    let step = o.h.paged_run.records[o.h.record].taken.requests[pt[3]].chain[closing_place(
        o.block,
        pt[1],
    )];
    assert(o.h.record == n && o.h.r.invocations[o.h.record] == r.invocations[n] && x.step == step);
    assert(written_there(dx.den(), o.h.r.invocations[o.h.record], (at.1, at.2), pt, step, y));
    reveal(loads_written);
}

/// The names of record `n` are those of its batch.
proof fn lemma_names_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int)
    requires
        serving_at(s, w, k, ck),
        0 <= n <= k && s.kinds@[n] is Tokens,
    ensures
        new_places_named(w.r.invocations[n].names, s.kinds@[n]->Tokens_0),
{
    let (h, r) = (s.session(), w.r);
    lemma_session_ground(s, w, k, ck);
    lemma_records_are(s.path.view().lists.2, r);
    lemma_recorded_lines(h, r, k);
    lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
    assert(named_as(h.lists.2[n], n, h.kinds[n], kept_for(h, n)));
    lemma_places_named(r.invocations[n].names, s.kinds@[n]->Tokens_0, kept_for(h, n));
}

/// **Every read of closed blocks loads its own request's cached positions, of the session's own
/// store (`of_session`), and for a block that closes in the record, what an earlier unit of the
/// record stored at that address, and it or one before it computed.** That a unit which copies the
/// value got it from the one that computed it rests on the value alone (the plan verifier's
/// reaching definitions). No unit between the two stores a byte of it, and no unit of the record
/// stores what a point loads of an older block (`left_alone`). A port that has the blocks from
/// before the record alone (`counts_before`) has no block that closes in the record. `at`: the
/// record, the unit and the port.
pub(super) proof fn lemma_live_writes<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    at: (int, int, int),
) -> (o: StoreRead)
    requires
        serving_at(s, w, k, ck),
        0 <= at.0 <= k && s.kinds@[at.0] is Tokens,
        0 <= at.1 < w.r.invocations[at.0].units.len(),
        0 <= at.2 < contract_of(w.d, w.r.invocations[at.0].plan, at.1).inputs.len(),
        by_blocks(plan_unit(w.d, w.r.invocations[at.0].plan, at.1).binding.inputs[at.2].index),
    ensures
        of_session(s, w, k, at, o),
        ({
            let (st, port) = (
                w.r.invocations[at.0],
                contract_of(w.d, w.r.invocations[at.0].plan, at.1).inputs[at.2],
            );
            let m = entry(st.units[at.1]);
            forall|pt: Point| #[trigger]
                point_ok(m, st.args, port.view, pt) ==> loads_own(o, m, st.args, port, pt) && (
                if is_new_place(o, pt) {
                    loads_written(w.d, o, (at.1, at.2), pt)
                } else {
                    left_alone(o, m, st.args, port, pt)
                }) && (counts_before(port.view, port.members) ==> !is_new_place(o, pt))
        }),
{
    let z = lemma_read_ground(s, w, k, ck, at);
    let ((n, u, p), bt, o) = (at, s.kinds@[at.0]->Tokens_0, z.beside(at.0));
    let b = read_block(s.written(), w.r, n);
    let (st, port) = (w.r.invocations[n], contract_of(w.d, w.r.invocations[n].plan, u).inputs[p]);
    let (m, dx) = (entry(st.units[u]), z.g.x.raw);
    assert(z.g.lw.r.invocations[n] == st && contract_of(dx.den(), st.plan, u) == contract_of(
        w.d,
        st.plan,
        u,
    ) && o.h.r == w.r);
    lemma_names_there(s, w, k, ck, n);
    lemma_ground_port(z, at, (b, bt));
    lemma_ground_kind(z, at, (b, bt));
    assert forall|pt: Point| #[trigger] point_ok(m, st.args, port.view, pt) implies loads_own(
        o,
        m,
        st.args,
        port,
        pt,
    ) && (if is_new_place(o, pt) {
        loads_written(w.d, o, (u, p), pt)
    } else {
        left_alone(o, m, st.args, port, pt)
    }) && (counts_before(port.view, port.members) ==> !is_new_place(o, pt)) by {
        lemma_reads_own(z, at, (b, bt), (m, st.args, port), pt);
        if has_older_alone(z.y, p) {
            lemma_older_place(z, at, (b, bt), pt);
        }
        if is_new_place(o, pt) {
            lemma_point_written(z, at, (b, bt), pt);
        } else {
            lemma_older_left(z, at, (b, bt), (m, st.args, port), pt);
        }
    }
    o
}

} // verus!

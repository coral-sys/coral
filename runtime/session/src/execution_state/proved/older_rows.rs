//! **A record leaves alone the cached positions of older places that it reads**
//! (`lemma_older_left`): where a read of closed blocks loads the cached position of a block that
//! closed before the record, no event of the whole record stores a byte of what is loaded. So the
//! reader finds what the record that `live_read` names as its last writer had left, by address and
//! whatever values a unit would store.
//!
//! The parts, none of them proved twice: the record stores only into the cached positions of its
//! new steps' cells (`sources::rows_left`), and the cell of a new step was empty when the record
//! was linked, so it holds no older step of a batched request of the record
//! (`origins::lemma_new_cell_apart`). `serving_paged::leaves_older` has both, and `live_reads` the
//! cached position that a point loads.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::live_reads::{lemma_point_said_at, lemma_reads_own, loads_own, read_ground};
use super::live_reads::{ReadGround, StoreRead};
#[cfg(verus_keep_ghost)]
use super::live_writes::is_new_place;
#[cfg(verus_keep_ghost)]
use super::serving_paged::{leaves_older, paged_at, paged_run};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::values_in_memory::record_misses;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::live_read::{cell_there, read_over, reads_own_position};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::store_cells::cell_of_fact;
use coral_runtime_execution::session::names::words_there::SentBlock;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::paged_store::older_left_alone;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::{
    lemma_no_step_there, no_row_stored, others_left, page_of, record_batched_requests, rows_left,
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::cell_facts::no_new_step;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, lemma_place_cell};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_table_entry;
#[cfg(verus_keep_ghost)]
use coral_plan_units::own_pages::{member_place, member_places, page_places};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{
    lemma_paged_cell, stores_cached_positions, cached_position_bytes,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
use coral_spec::execution::kernel_contract::Port;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_equality_converse, lemma_mul_inequality, lemma_mul_is_commutative,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **What point `pt` of the read loads is stored by no event of its record**, in whichever unit,
/// before the reader or after it.
#[verifier::opaque]
pub(super) open spec fn left_alone(o: StoreRead, m: Mem, args: Args, p: Port, pt: Point) -> bool {
    record_misses(o.h.r, o.h.record, cell_bytes(m, args, pt, p.view.cells[0]))
}

/// The read counts places as the cache does: as many in a cached position, and as many cached
/// positions a page.
proof fn lemma_one_count<U>(z: ReadGround<U>, at: (int, int, int), by: (SentBlock, Batch))
    requires
        read_ground(z, at, by.0, by.1),
        paged_at(z.g, at.0).tables.cells.cells == z.facts.entry.c.places
            * z.facts.entry.c.rows_per_page,
    ensures
        member_places(z.y.f) == z.facts.entry.c.places && z.y.f.r.pp
            == z.facts.entry.c.rows_per_page && 0 < z.facts.entry.c.rows_per_page,
{
    let ((n, u, p), g, f, c) = (at, z.g, z.y.f, z.facts.entry.c);
    let fact = g.x.raw.plans@[g.lw.r.invocations[n].plan as int].entry@[z.y.x];
    reveal(read_ground);
    lemma_paged_cell(fact.den(), c);
    assert(f.r.pp == c.rows_per_page && 0 < c.rows_per_page);
    assert(paged_run(g).records[n] == paged_at(g, n));
    assert(page_places(f) == paged_at(g, n).tables.cells.cells) by {
        reveal(read_over);
    }
    lemma_mul_is_commutative(member_places(f), c.rows_per_page);
    lemma_mul_is_commutative(c.places, c.rows_per_page);
    lemma_mul_equality_converse(c.rows_per_page, member_places(f), c.places);
}

/// The cell of an older place is no new step's.
proof fn lemma_older_cell<U>(z: ReadGround<U>, n: int, at: (int, int, int))
    requires
        z.beside(n).h.ready() && 0 <= n <= z.g.lw.last_record,
        older_left_alone(paged_at(z.g, n).taken, z.g.x.chain[z.g.e].0),
        reads_own_position(z.beside(n).h, at) && at.1 < paged_at(z.g, n).taken.requests[at.0].old,
    ensures
        ({
            let (j, y) = (paged_at(z.g, n).tables, cell_there(paged_run(z.g), n, at.0, at.1, at.2));
            &&& paged_at(z.g, n).taken.leaves ==> no_new_step(
                j.pages,
                j.batch,
                j.cells.cells as int,
                y.unit * j.cells.cells + y.cell,
            )
            &&& 0 <= y.unit < z.g.x.chain[z.g.e].1 && paged_at(z.g, n).taken.requests.len() > 0 && 0
                < j.cells.cells
        }),
{
    let (g, w, (s, x, q)) = (z.g, paged_run(z.g), at);
    let (rec, y) = (paged_at(g, n), cell_there(w, n, s, x, q));
    assert(w.records[n] == rec);
    assert(0 <= s < rec.taken.requests.len() && 0 <= x && rec.taken.lies(s, x, y) && y.unit
        < w.units) by {
        reveal(reads_own_position);
    }
    assert(record_batched_requests(g.lw.r.step_graph, g.lw.r.invocations[n], rec, w) && 0
        < rec.tables.cells.cells) by {
        reveal(record_batched_requests);
    }
    assert(!rec.taken.writes(y)) by {
        reveal(older_left_alone);
    }
    vstd::arithmetic::div_mod::lemma_mod_bound(x, rec.tables.cells.cells as int);
    if rec.taken.leaves {
        lemma_no_step_there(g.lw.r.step_graph, g.lw.r.invocations[n], rec, w, y);
    }
}

/// **No event of the record stores what a point of the read loads, where its place is older than
/// the record.** `on`: the memory where the unit starts, the arguments and the port.
pub(super) proof fn lemma_older_left<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    on: (Mem, Args, Port),
    pt: Point,
)
    requires
        read_ground(z, at, by.0, by.1) && leaves_older(z.g, at.0, z.facts.entry.c),
        on.0 == entry(z.g.lw.r.invocations[at.0].units[at.1]) && on.1
            == z.g.lw.r.invocations[at.0].args,
        on.2 == contract_of(z.g.x.raw.den(), z.g.lw.r.invocations[at.0].plan, at.1).inputs[at.2],
        point_ok(on.0, on.1, on.2.view, pt) && !is_new_place(z.beside(at.0), pt),
    ensures
        left_alone(z.beside(at.0), on.0, on.1, on.2, pt),
{
    let ((n, u, p), g, f, c, o) = (at, z.g, z.y.f, z.facts.entry.c, z.beside(at.0));
    let (rec, w, r) = (paged_at(g, n), paged_run(g), g.lw.r);
    let (s, x, q) = (pt[3], member_place(f, pt[1]), pt[4]);
    let y = cell_there(w, n, s, x, q);
    lemma_reads_own(z, at, by, on, pt);
    lemma_point_said_at(z, at, by, on, pt);
    assert(0 <= n <= g.lw.last_record && o.h.ready()) by {
        reveal(read_ground);
    }
    assert(w.records[n] == rec);
    assert(reads_own_position(o.h, (s, x, q)) && cell_bytes(
        on.0,
        on.1,
        pt,
        on.2.view.cells[0],
    ).subset_of(cached_position_bytes(on.1, c, c.rows_per_page * y.unit + pt[5]))) by {
        reveal(loads_own);
    }
    assert(others_left(r, n, c, rec, w.units) && older_left_alone(rec.taken, w.store) && (
    !rec.taken.leaves ==> no_row_stored(r, n, c, w.units))) by {
        reveal(leaves_older);
    }
    lemma_older_cell(z, n, (s, x, q));
    lemma_one_count(z, at, by);
    // The cached position in the pool, and the place that it stands for.
    let v = c.rows_per_page * y.unit + pt[5];
    let cells = rec.tables.cells.cells as int;
    assert(1 <= c.places) by {
        // A page of the read has a place, so a cached position has one.
        if member_places(f) <= 0 {
            lemma_mul_inequality(member_places(f), 0, f.r.pp);
        }
    }
    vstd::arithmetic::div_mod::lemma_mod_bound(pt[1], c.rows_per_page);
    lemma_place_cell(c.places, c.rows_per_page, pt[1], y.unit);
    lemma_mul_is_commutative(cells, y.unit);
    lemma_table_entry(c.rows_per_page, y.unit, pt[5], w.units);
    lemma_mul_is_commutative(c.rows_per_page, w.units);
    assert(closing_place(c.places, v) == y.unit * cells + y.cell);
    assert(record_misses(r, n, cached_position_bytes(on.1, c, v))) by {
        if rec.taken.leaves {
            reveal(rows_left);
            assert(no_new_step(
                rec.tables.pages,
                rec.tables.batch,
                c.places * c.rows_per_page,
                closing_place(c.places, v),
            ));
        } else {
            reveal(no_row_stored);
        }
    }
    assert(record_misses(r, n, cell_bytes(on.0, on.1, pt, on.2.view.cells[0]))) by {
        reveal(record_misses);
    }
    reveal(left_alone);
}

} // verus!

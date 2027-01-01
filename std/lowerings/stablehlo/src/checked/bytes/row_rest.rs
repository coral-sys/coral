//! **A store of rows keeps all that the event does not name** (`check_rows_rest`): the launch says
//! that it writes, run by run, every number that a stored row brings, at the row's place. So a byte
//! that no write view names is of a place that no row is stored at, or one that no row brings, and
//! the store leaves it as it was (`proofs/rows_left.rs`, `lemma_rows_come_back`).
//!
//! The runs are found one behind the other: from the first number that a row brings on, the view
//! that begins there, then the one that begins where that ends. A gap is refused.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::checked::bytes::named::lemma_cell_written;
use crate::checked::bytes::named::Lies;
use crate::checked::ending_view::{check_ending_view, EndsSeen, RunPlace};
#[cfg(verus_keep_ghost)]
use crate::checked::ending_view::{is_ending_view, lemma_ending_point, ending_point};
use crate::checked::entries_kept::{find_entries, goes_to_ended_blocks};
#[cfg(verus_keep_ghost)]
use crate::checked::outputs::entry_runs::{
    ends_at, entry_is_ended, lemma_one_is_ended, stores_ended_alone,
};
use crate::checked::pool::{facts::SlotWords, view::check_run};
#[cfg(verus_keep_ghost)]
use crate::checked::pool::{
    facts::{self, has_both, live},
    flat::param_sum,
    numbers_fit,
    view::{is_run, lemma_point_in_run, run_of, word_there},
};
#[cfg(verus_keep_ghost)]
use crate::checked::rows_found::{goes_by_table, is_store_at, rows_there, SlotsSeen};
use crate::checked::rows_found::{find_rows, find_slots, RowsSeen};
#[cfg(verus_keep_ghost)]
use crate::checked::stored_rows::StoredRowsNote;
use crate::compose::dense::same_cell;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::ArrayIn, row_store::*, row_store_calls::numbered, rows_left::*,
    rows_output::lies_at, store::slot_of,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, RunsOwn};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    kernel_contract::*,
    memory::{View, *},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- A byte that a view writes
/// A point whose one cell is number `n` of the array names each byte of that element of the result.
proof fn lemma_element_named(
    u: UnitBytes,
    (s, a): (RowsLeft, ArrayIn),
    (args, m): (Args, Mem),
    (v, pt, n): (int, Point, int),
)
    requires
        rows_there(u.p, u.k, (s, a)) && u.starts(args, m),
        0 <= v < u.k.events[0].writes.len(),
        ({
            let w = u.k.events[0].writes[v];
            &&& w.cells.len() == 1 && w.write_units == w.cells && point_ok(m, args, w, pt)
            &&& w.cells[0].buffer == a.buffer && w.cells[0].dtype.width == width(a.element)
            &&& eval_affine(m, args, pt, w.cells[0].offset) == Some(a.start + n * width(a.element))
        }),
    ensures
        u.is_named(args, m, s.result, n),
{
    let (vs, w) = (u.k.events[0].writes, u.k.events[0].writes[v]);
    assert(launched(u.p, u.k, args, m)) by {
        reveal(UnitBytes::starts);
    }
    reveal(rows_there);
    assert(args.base.contains_key(a.buffer) && given_at(u.p, launch_of(u.k), args, m, s.result)
        == Some(a.begins(args))) by {
        reveal(lies_at);
    }
    assert(u.element(s.result) == s.k.t.element) by {
        reveal(rows_lie);
    }
    let at = u.at(args, m, s.result, n);
    assert(cell_addr(m, args, pt, w.cells[0]) == Some(at));
    assert forall|j: int| 0 <= j < width(u.element(s.result)) implies views_write_bytes(
        m,
        args,
        vs,
    ).contains(#[trigger] addr_plus(at, j)) by {
        lemma_cell_written(m, args, vs, v, pt, at, j);
    }
    reveal(UnitBytes::is_named);
}

// ---------------------------------------------------------------- Rows by the contract's table
/// Write view `n` has this run of each row, at the row's slot, and stores no more than its cell.
spec fn writes_run(
    writes: Seq<View>,
    (at, words, wide): (Lies, SlotWords, u64),
    (n, run): (int, (int, int)),
) -> bool {
    &&& 0 <= n < writes.len() && writes[n].write_units == writes[n].cells
    &&& 0 <= run.0 <= u64::MAX && 0 < run.1 <= u64::MAX && is_run(
        writes[n],
        run_of(at, words, wide, (run.0 as u64, run.1 as u64)),
    )
}

/// Some write view has this run of each row.
#[verifier::opaque]
spec fn some_run(writes: Seq<View>, of: (Lies, SlotWords, u64), run: (int, int)) -> bool {
    exists|n: int| #[trigger] writes_run(writes, of, (n, run))
}

/// **So the run is named**, of each row that is stored.
proof fn lemma_row_run_named(
    u: UnitBytes,
    (s, t): (RowsLeft, SlotsSeen),
    (at, wide): (Lies, u64),
    run: (int, int),
)
    requires
        rows_there(u.p, u.k, (s, at.array())) && goes_by_table((u.p, u.k), s, t),
        some_run(u.k.events[0].writes, (at, t.words, wide), run) && wide == s.k.wide,
        s.k.block == 1 && at.element == s.k.t.element && 0 < t.words.positions,
        ({
            let facts = u.k.events[0].int_pre;
            &&& numbers_fit(facts, t.words, s.rows as int, u64::MAX as int)
            &&& facts::in_live_pages(t.words, facts)
            &&& facts::past_negative(t.words, facts, s.rows as int)
        }),
    ensures
        run_is_named(u, s, run),
{
    let (facts, words, a) = (u.k.events[0].int_pre, t.words, t.words.table.array());
    let b = run_of(at, words, wide, (run.0 as u64, run.1 as u64));
    reveal(some_run);
    let n = choose|n: int| #[trigger] writes_run(u.k.events[0].writes, (at, words, wide), (n, run));
    let v = u.k.events[0].writes[n];
    assert forall|args: Args, m0: Mem, own: RunsOwn, r: int, p: int, e: int|
        u.starts(args, m0) && 0 <= r < s.rows && 0 <= p && run.0 <= e < run.0 + run.1
            && #[trigger] is_stored_at(
            s.k,
            (s.a.slots)(u.start(args, m0, own)),
            s.chip,
            (r, p),
        ) implies #[trigger] u.is_named(args, m0, s.result, p * s.k.wide + e) by {
        assert(launched(u.p, u.k, args, m0) && ints_hold(facts, m0, args)) by {
            reveal(UnitBytes::starts);
        }
        let of = (args, m0, u.exact, own);
        let slots = (s.a.slots)(u.start(args, m0, own));
        assert(slots == (s.a.slots)(world(u.p, u.rd, launch_of(u.k), of.0, of.1, of.2, of.3)));
        let slot = slot_of(slots, s.chip, r);
        lemma_fundamental_div_mod(slot, 1);
        lemma_mod_bound(slot, 1);
        assert(slot == p);
        assert(index_at(slots, s.chip, r) == words.slot(m0, args, r)) by {
            reveal(goes_by_table);
        }
        assert(has_both(words, args) && live(words, args) <= s.rows) by {
            reveal(numbers_fit);
        }
        assert(r < live(words, args)) by {
            reveal(facts::past_negative);
            assert(words.slot(m0, args, r) is Int);
        }
        assert(args.base.contains_key(a.buffer) && p < words.positions * args.ints[ParamId(
            words.pages as nat,
        )]) by {
            reveal(facts::in_live_pages);
            assert(words.slot(m0, args, r) is Int);
        }
        assert(word_there(words, m0, args, r));
        let pt = lemma_point_in_run(v, b, m0, args, (r, e - run.0), p);
        assert(v.cells.len() == 1 && v.cells[0].buffer == at.array().buffer
            && v.cells[0].dtype.width == width(at.element)) by {
            reveal(is_run);
        }
        lemma_element_named(u, (s, at.array()), (args, m0), (n, pt, p * s.k.wide + e));
    }
    reveal(run_is_named);
}

/// The write view that has a run of each row from number `first` on, and how long it is.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn run_from(writes: &Vec<ViewWire>, at: &Lies, words: &SlotWords, wide: u64, first: u64) -> (r:
    Option<u64>)
    ensures
        r matches Some(many) ==> 0 < many && some_run(
            read_views(writes@),
            (*at, *words, wide),
            (first as int, many as int),
        ),
{
    let mut n = 0;
    while n < writes.len()
        invariant
            n <= writes.len(),
        decreases writes.len() - n,
    {
        let w = &writes[n];
        if w.write_units.len() == 1 && w.cells.len() == 1 && w.bounds.len() == 5
            && w.bounds[2].constant > 0 && same_cell(&w.write_units[0], &w.cells[0]) {
            let many = w.bounds[2].constant as u64;
            if check_run(w, (at, words), wide, (first, many)) {
                proof {
                    let v = read_view(*w);
                    assert(read_views(writes@)[n as int] == v);
                    assert(v.write_units =~= v.cells) by {
                        reveal(read_view);
                    }
                    let run = (first as int, many as int);
                    assert((run.0 as u64, run.1 as u64) == (first, many));
                    assert(writes_run(read_views(writes@), (*at, *words, wide), (n as int, run)));
                    reveal(some_run);
                }
                return Some(many);
            }
        }
        n += 1;
    }
    None
}

// ---------------------------------------------------------------- Entries by the host's list
/// Write view `n` has this run of each entry, at the block that its row ends.
spec fn writes_entry_run(
    writes: Seq<View>,
    (at, t, wide): (Lies, EndsSeen, u64),
    (n, run): (int, (int, int)),
) -> bool {
    &&& 0 <= n < writes.len() && writes[n].write_units == writes[n].cells
    &&& 0 <= run.0 <= u64::MAX && 0 < run.1 <= u64::MAX && is_ending_view(
        writes[n],
        t,
        RunPlace { array: at, wide, first: run.0 as u64, many: run.1 as u64 },
    )
}

/// Some write view has this run of each entry.
#[verifier::opaque]
spec fn some_entry_run(writes: Seq<View>, of: (Lies, EndsSeen, u64), run: (int, int)) -> bool {
    exists|n: int| #[trigger] writes_entry_run(writes, of, (n, run))
}

/// **So the run is named**, of each entry that is stored.
proof fn lemma_entry_run_named(
    u: UnitBytes,
    (s, t): (RowsLeft, EndsSeen),
    (at, wide): (Lies, u64),
    run: (int, int),
)
    requires
        rows_there(u.p, u.k, (s, at.array())) && stores_ended_alone((u.p, u.k), s, t),
        some_entry_run(u.k.events[0].writes, (at, t, wide), run) && wide == s.k.wide,
        s.k.block == 1 && at.element == s.k.t.element && 0 < t.block && 0 < t.page,
    ensures
        run_is_named(u, s, run),
{
    let b = RunPlace { array: at, wide, first: run.0 as u64, many: run.1 as u64 };
    reveal(some_entry_run);
    let n = choose|n: int| #[trigger]
        writes_entry_run(u.k.events[0].writes, (at, t, wide), (n, run));
    let v = u.k.events[0].writes[n];
    assert forall|args: Args, m0: Mem, own: RunsOwn, r: int, p: int, e: int|
        u.starts(args, m0) && 0 <= r < s.rows && 0 <= p && run.0 <= e < run.0 + run.1
            && #[trigger] is_stored_at(
            s.k,
            (s.a.slots)(u.start(args, m0, own)),
            s.chip,
            (r, p),
        ) implies #[trigger] u.is_named(args, m0, s.result, p * s.k.wide + e) by {
        assert(launched(u.p, u.k, args, m0)) by {
            reveal(UnitBytes::starts);
        }
        let of = (args, m0, u.exact, own);
        let slots = (s.a.slots)(u.start(args, m0, own));
        assert(slots == (s.a.slots)(world(u.p, u.rd, launch_of(u.k), of.0, of.1, of.2, of.3)));
        let slot = slot_of(slots, s.chip, r);
        lemma_fundamental_div_mod(slot, 1);
        lemma_mod_bound(slot, 1);
        assert(slot == p && index_at(slots, s.chip, r) is Int);
        lemma_one_is_ended((u.p, u.k), (s, t), u.rd, of, r);
        reveal(entry_is_ended);
        let i = choose|i: int| #[trigger] ends_at(t, (of.1, of.0), (i, slot));
        assert(ends_at(t, (m0, args), (i, p)));
        lemma_ending_point((v, t, b), (m0, args), (i, p, e - run.0));
        assert(v.cells.len() == 1 && v.cells[0].buffer == at.array().buffer
            && v.cells[0].dtype.width == width(at.element)) by {
            reveal(is_ending_view);
        }
        vstd::arithmetic::mul::lemma_mul_is_commutative(wide as int, p);
        let pt = ending_point(t, (i, p), e - run.0);
        lemma_element_named(u, (s, at.array()), (args, m0), (n, pt, p * s.k.wide + e));
    }
    reveal(run_is_named);
}

/// The write view that has a run of each entry from number `first` on, and how long it is.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn entry_run_from(writes: &Vec<ViewWire>, at: &Lies, t: &EndsSeen, wide: u64, first: u64) -> (r:
    Option<u64>)
    ensures
        r matches Some(many) ==> 0 < many && some_entry_run(
            read_views(writes@),
            (*at, *t, wide),
            (first as int, many as int),
        ),
{
    let mut n = 0;
    while n < writes.len()
        invariant
            n <= writes.len(),
        decreases writes.len() - n,
    {
        let w = &writes[n];
        if w.write_units.len() == 1 && w.cells.len() == 1 && w.bounds.len() == 6
            && w.bounds[2].constant > 0 && same_cell(&w.write_units[0], &w.cells[0]) {
            let many = w.bounds[2].constant as u64;
            let b = RunPlace { array: *at, wide, first, many };
            if check_ending_view(w, t, &b) {
                proof {
                    let v = read_view(*w);
                    assert(read_views(writes@)[n as int] == v);
                    assert(v.write_units =~= v.cells) by {
                        reveal(read_view);
                    }
                    let run = (first as int, many as int);
                    assert((run.0 as u64, run.1 as u64) == (first, many));
                    assert(writes_entry_run(read_views(writes@), (*at, *t, wide), (n as int, run)));
                    reveal(some_entry_run);
                }
                return Some(many);
            }
        }
        n += 1;
    }
    None
}

// ---------------------------------------------------------------- All runs of a row
/// The runs of the views are side by side, one more of them.
proof fn lemma_one_run_more(runs: Seq<(int, int)>, (from, to): (int, int), many: int)
    requires
        side_by_side(runs, (from, to)) && 0 <= many,
    ensures
        side_by_side(runs.push((to, many)), (from, to + many)),
{
    let more = runs.push((to, many));
    assert(more.drop_last() =~= runs && more.last() == (to, many));
}

/// **The store keeps what is not named**, where each of these runs is.
proof fn lemma_rows_rest(u: UnitBytes, (s, a): (RowsLeft, ArrayIn), runs: Seq<(int, int)>)
    requires
        rows_there(u.p, u.k, (s, a)) && slots_fit(u.p, u.rd, u.k, s),
        side_by_side(runs, (s.k.first, s.k.first + s.k.many)),
        forall|j: int| 0 <= j < runs.len() ==> run_is_named(u, s, #[trigger] runs[j]),
    ensures
        result_rests(u, s.result),
{
    reveal(rows_there);
    lemma_rows_are_left(u.p, u.rd, u.k, s);
    lemma_runs_name_rows(u, s, runs);
    assert forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(s.result, x) && !#[trigger] u.is_named(
            args,
            m,
            s.result,
            x,
        ) implies stays(u, args, m, s.result, x) by {
        lemma_rows_come_back(u, s, args, m, x);
        reveal(stays);
    }
    reveal(result_rests);
}

/// The units of which the check of result `left` speaks.
spec fn speaks_of(
    (module, steps, k): (Module, &Steps<'_>, KernelContract),
    left: Left<'_>,
    u: UnitBytes,
    g: int,
) -> bool {
    &&& u.p == module.program() && u.k == k
    &&& is_left(module, steps.kept_types(), launch_of(k), g, left)
}

/// Whether result `left` is a store of rows of which all comes back that the event does not name.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn check_rows_rest(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0 && all_hold(of.2@, of.1.values()),
        asked.right() && *writes == asked.contract.events@[0].writes,
    ensures
        r is Ok ==> forall|u: UnitBytes, g: int|
            u.p == of.0.program() && u.k == read_contract(*asked.contract) && kernels_keep(
                of.2@,
                u.rd,
            ) && #[trigger] is_left(*of.0, of.1.kept_types(), launch_of(u.k), g, *left)
                ==> #[trigger] result_rests(u, g),
{
    let x = find_rows(asked, of, left)?;
    if left.chip >= of.0.chips {
        return Err("a pool of rows on a chip that the program does not have");
    }
    proof {
        lemma_writes(*asked.contract);
    }
    if goes_to_ended_blocks(of.2, &x) {
        entries_rest(asked, of, writes, (left, &x))?;
    } else {
        table_rest(asked, of, writes, (left, &x))?;
    }
    proof {
        let k = read_contract(*asked.contract);
        assert forall|u: UnitBytes, g: int|
            u.p == of.0.program() && u.k == k && kernels_keep(of.2@, u.rd) && #[trigger] is_left(
                *of.0,
                of.1.kept_types(),
                launch_of(u.k),
                g,
                *left,
            ) implies #[trigger] result_rests(u, g) by {
            assert(speaks_of((*of.0, of.1, k), *left, u, g));
        }
    }
    Ok(())
}

/// The same of a store whose rows go by the contract's table.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn table_rest(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    (left, x): (&Left<'_>, &RowsSeen),
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0 && asked.right() && x.what.holds(of.1.values()),
        read_contract(*asked.contract).events[0].writes == read_views(writes@),
        x.at.element == left.array.element,
        forall|g: int| #[trigger]
            is_store_at((*of.0, of.1, read_contract(*asked.contract)), (*left, *x), g),
    ensures
        r is Ok ==> forall|u: UnitBytes, g: int| #[trigger]
            speaks_of((*of.0, of.1, read_contract(*asked.contract)), *left, u, g) ==> result_rests(
                u,
                g,
            ),
{
    let what = &x.what;
    let (words, Ghost(t)) = find_slots(asked, (of.0, of.1), writes, (left, x))?;
    let Some(end) = what.first.checked_add(what.many) else {
        return Err("a row of more numbers than 64 bits count");
    };
    let ghost k = read_contract(*asked.contract);
    let ghost f = of.1.values();
    let ghost mut runs: Seq<(int, int)> = Seq::empty();
    let mut from = what.first;
    while from < end
        invariant
            what.first <= from && end == what.first + what.many && t.words == words,
            k.events[0].writes == read_views(writes@),
            side_by_side(runs, (what.first as int, from as int)),
            from <= end && forall|j: int|
                0 <= j < runs.len() ==> some_run(
                    k.events[0].writes,
                    (x.at, words, what.wide),
                    #[trigger] runs[j],
                ),
        decreases end - from,
    {
        let Some(many) = run_from(writes, &x.at, &words, what.wide, from) else {
            return Err("numbers of a stored row that the launch does not say that it writes");
        };
        if many > end - from {
            return Err("a launch that writes more of a row than the row brings");
        }
        proof {
            lemma_one_run_more(runs, (what.first as int, from as int), many as int);
            let (was, run) = (runs, (from as int, many as int));
            runs = was.push(run);
            assert(some_run(k.events[0].writes, (x.at, words, what.wide), run));
            assert forall|j: int| 0 <= j < runs.len() implies some_run(
                k.events[0].writes,
                (x.at, words, what.wide),
                #[trigger] runs[j],
            ) by {
                if j < was.len() {
                    assert(runs[j] == was[j]);
                }
            }
        }
        from += many;
    }
    proof {
        asked.lemma_reads();
        reveal(StoredRowsNote::holds);
        reveal(numbered);
        assert forall|u: UnitBytes, g: int| #[trigger]
            speaks_of((*of.0, of.1, k), *left, u, g) implies result_rests(u, g) by {
            let s = x.store(f, *left, g);
            assert(rows_there(u.p, u.k, (s, x.at.array()))) by {
                assert(is_store_at((*of.0, of.1, k), (*left, *x), g));
                reveal(is_store_at);
            }
            assert(goes_by_table((u.p, u.k), s, t));
            assert(slots_fit(u.p, u.rd, u.k, s)) by {
                reveal(goes_by_table);
            }
            assert(x.at.element == s.k.t.element) by {
                reveal(rows_there);
            }
            assert forall|j: int| 0 <= j < runs.len() implies run_is_named(
                u,
                s,
                #[trigger] runs[j],
            ) by {
                assert(some_run(k.events[0].writes, (x.at, words, what.wide), runs[j]));
                lemma_row_run_named(u, (s, t), (x.at, what.wide), runs[j]);
            }
            lemma_rows_rest(u, (s, x.at.array()), runs);
        }
    }
    Ok(())
}

/// The same of a store of entries, whose rows are those of the host's list.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn entries_rest(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    (left, x): (&Left<'_>, &RowsSeen),
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0 && asked.right() && x.what.holds(of.1.values()),
        all_hold(of.2@, of.1.values()) && left.chip < of.0.chips,
        read_contract(*asked.contract).events[0].writes == read_views(writes@),
        forall|g: int| #[trigger]
            is_store_at((*of.0, of.1, read_contract(*asked.contract)), (*left, *x), g),
    ensures
        r is Ok ==> forall|u: UnitBytes, g: int| #[trigger]
            speaks_of((*of.0, of.1, read_contract(*asked.contract)), *left, u, g) ==> result_rests(
                u,
                g,
            ),
{
    let what = &x.what;
    let (t, _, Ghost(z)) = find_entries(asked, of, writes, (left, x))?;
    let Some(end) = what.first.checked_add(what.many) else {
        return Err("an entry of more numbers than 64 bits count");
    };
    let ghost k = read_contract(*asked.contract);
    let ghost f = of.1.values();
    let ghost mut runs: Seq<(int, int)> = Seq::empty();
    let mut from = what.first;
    while from < end
        invariant
            what.first <= from && end == what.first + what.many,
            k.events[0].writes == read_views(writes@),
            side_by_side(runs, (what.first as int, from as int)),
            from <= end && forall|j: int|
                0 <= j < runs.len() ==> some_entry_run(
                    k.events[0].writes,
                    (x.at, t, what.wide),
                    #[trigger] runs[j],
                ),
        decreases end - from,
    {
        let Some(many) = entry_run_from(writes, &x.at, &t, what.wide, from) else {
            return Err("numbers of a stored entry that the launch does not say that it writes");
        };
        if many > end - from {
            return Err("a launch that writes more of an entry than the text stores");
        }
        proof {
            lemma_one_run_more(runs, (what.first as int, from as int), many as int);
            let (was, run) = (runs, (from as int, many as int));
            runs = was.push(run);
            assert(some_entry_run(k.events[0].writes, (x.at, t, what.wide), run));
            assert forall|j: int| 0 <= j < runs.len() implies some_entry_run(
                k.events[0].writes,
                (x.at, t, what.wide),
                #[trigger] runs[j],
            ) by {
                if j < was.len() {
                    assert(runs[j] == was[j]);
                }
            }
        }
        from += many;
    }
    proof {
        asked.lemma_reads();
        reveal(StoredRowsNote::holds);
        reveal(numbered);
        assert forall|u: UnitBytes, g: int| #[trigger]
            speaks_of((*of.0, of.1, k), *left, u, g) implies result_rests(u, g) by {
            let s = x.store(f, *left, g);
            assert(rows_there(u.p, u.k, (s, x.at.array()))) by {
                assert(is_store_at((*of.0, of.1, k), (*left, *x), g));
                reveal(is_store_at);
            }
            assert(stores_ended_alone((u.p, u.k), s, t) && slots_fit(u.p, u.rd, u.k, s)) by {
                assert(crate::checked::outputs::entry_runs::goes_by_list(
                    (u.p, u.k),
                    s,
                    (t, z.which),
                    (z.table, z.words),
                ));
                reveal(crate::checked::outputs::entry_runs::goes_by_list);
            }
            assert(x.at.element == s.k.t.element) by {
                reveal(rows_there);
            }
            assert forall|j: int| 0 <= j < runs.len() implies run_is_named(
                u,
                s,
                #[trigger] runs[j],
            ) by {
                assert(some_entry_run(k.events[0].writes, (x.at, t, what.wide), runs[j]));
                lemma_entry_run_named(u, (s, t), (x.at, what.wide), runs[j]);
            }
            lemma_rows_rest(u, (s, x.at.array()), runs);
        }
    }
    Ok(())
}

} // verus!

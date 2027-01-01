//! **[`goes_on`], decided** ([`find_going_on`]): each form is built from the words of the port and
//! of the output, and compared with what the contracts have.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::goes_on::*;
use super::joining::*;
use super::goes_on_asked::*;
use super::goes_on_data::*;
use super::goes_on_forms::*;
use super::goes_on_laid::*;
use super::goes_on_words::*;
use super::joining_next::affines_same;
#[cfg(verus_keep_ghost)]
use super::joined::*;
#[cfg(verus_keep_ghost)]
use super::pieces::lemma_one_place_meets;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// What a part of one event asks for.
pub(super) proof fn lemma_facts_of(k: &ContractData)
    requires
        k.events@.len() == 1,
    ensures
        event(k.den()).int_pre == asserts_den(k.events@[0].int_pre@),
{
    reveal(ContractData::den);
    reveal(EventData::den);
    assert(k.den().events[0] == k.events@[0].den());
}

/// [`is_count`].
fn check_count(l: &LinearData) -> (r: bool)
    ensures
        r ==> is_count(l.den()),
{
    if l.terms.len() != 1 || l.constant != 0 || !l.stride_terms.is_empty() || l.terms[0].0 != 1
        || !matches!(l.terms[0].1, VarData::Param(_)) {
        return false;
    }
    proof {
        let d = l.den();
        assert(d.terms[0] == (1int, l.terms@[0].1.den()));
        let want = and_var(number(0), 1, d.terms[0].1).linear;
        assert(d.terms =~= want.terms && d.stride_terms =~= want.stride_terms);
    }
    true
}

/// Whether no other output has the view of output `o`.
fn check_only_output(j: &Joining<'_>, o: usize) -> (r: bool)
    requires
        o < j.outputs@.len() && j.firsts_right(),
    ensures
        r ==> forall|p: int|
            0 <= p < j.den().outputs.len() && p != o ==> (#[trigger] j.den().outputs[p]).view
                != j.den().outputs[o as int].view,
{
    let ghost all = j.den().outputs;
    let own = &j.outputs[o].output.view;
    let mut p: usize = 0;
    while p < j.outputs.len()
        invariant
            all == j.den().outputs && all.len() == j.outputs@.len() && o < j.outputs@.len(),
            j.firsts_right(),
            p <= j.outputs@.len() && own == &j.outputs@[o as int].output.view,
            forall|m: int| 0 <= m < p && m != o ==> (#[trigger] all[m]).view != all[o as int].view,
        decreases j.outputs@.len() - p,
    {
        proof {
            reveal(Joining::firsts_right);
        }
        if p != o && j.outputs_at[p] == j.outputs_at[o] && !view_differs(
            &j.outputs[p].output.view,
            own,
        ) {
            return false;
        }
        proof {
            assert(all[p as int] == j.outputs@[p as int].den());
            assert(all[o as int] == j.outputs@[o as int].den());
        }
        p += 1;
    }
    true
}

/// Whether the two views differ, as their cells or their guards show.
fn view_differs(a: &ViewData, b: &ViewData) -> (r: bool)
    ensures
        r ==> a.den() != b.den(),
{
    proof {
        reveal(ViewData::den);
    }
    !affines_same(&a.guards, &b.guards) || !cells_eq(&a.cells, &b.cells)
}

/// Cell `c` of a store begins a row, and goes on from row to row, as cell `d` of the read `x` does.
fn check_same_cell(c: &CellData, d: &CellData, x: &RowsData<'_>) -> (r: bool)
    ensures
        r ==> {
            let (at, e) = (c.den().offset.linear, d.den());
            &&& c.den().buffer == e.buffer && c.den().dtype == e.dtype
            &&& at.constant == x.den().at && at.terms[1].0 == x.den().row_bytes
            &&& x.den().step == e.dtype.width
        },
{
    let at = &c.offset.linear;
    let r = c.buffer.0 == d.buffer.0 && c.width == d.width && at.constant == x.at && at.terms.len()
        == 3 && at.terms[1].0 == x.row_bytes && 0 <= x.step && x.step as u64 == d.width;
    assert(r ==> c.den().offset.linear.terms[1].0 == at.terms@[1].0);
    r
}

/// The coordinate of a store that is the page ([`page_at`]).
fn page_dim(x: &RowsData<'_>) -> (r: usize)
    ensures
        r == page_at(x.den()),
{
    if x.blocks.is_some() {
        4
    } else {
        3
    }
}

/// Whether the output has the pin and the live guards that a store at the slots `slots` has
/// ([`stores_by`], [`stores_where`]).
fn check_stores(out: &OutputData, x: &RowsData<'_>, slots: &WordData, pages: &VarData) -> (r: bool)
    requires
        based(*slots) && x.fine(),
    ensures
        r ==> out.den().pin.get() == stores_by(x.den(), slots.den(), pages.den()),
        r ==> out.den().live == stores_where(x.den(), slots.den()),
{
    match (&x.blocks, &out.pin) {
        (Some(b), Some(pin)) => {
            let k = b.every;
            let past = then(
                one(over_slot(slots, k, k)),
                with_word(with_dim(num(-1), k, 3), -1, entry_data(slots, 0, 0)),
            );
            let live = then(one(slot_of(slots)), over_slot(slots, 1, k));
            let up = with_var(num(1), x.each, pages).linear;
            proof {
                assert(affines_den(past@) =~= past_slot(slots.den(), k as int));
                assert(affines_den(live@) =~= stores_where(x.den(), slots.den()));
                lemma_pinned(pin.den());
            }
            affines_same(&pin.guards, &past) && linear_eq(&pin.count, &up) && affines_same(
                &out.live,
                &live,
            )
        },
        (None, None) => {
            let live = one(slot_of(slots));
            proof {
                assert(affines_den(live@) =~= stores_where(x.den(), slots.den()));
                lemma_no_pin();
            }
            affines_same(&out.live, &live)
        },
        _ => false,
    }
}

/// [`same_cells`], and where the output names its slots and the pages of its pool.
fn check_same_cells(held: &OutputHeld<'_>, q: &PortData, x: &RowsData<'_>) -> (r: bool)
    requires
        q.view.cells@.len() == 1 && x.fine(),
    ensures
        r ==> {
            let (e, out, p) = (held.den(), held.output, page_at(x.den()));
            &&& same_cells(e, q.den(), x.den())
            &&& out.live@.len() >= 1 && out.live@[0].words@.len() == 1 && out.view.cells@.len() == 1
            &&& p < out.view.bounds@.len() && out.view.bounds@[p].terms@.len() == 1
            &&& based(out.live@[0].words@[0].1)
            &&& e.live[0].words[0].1 == out.live@[0].words@[0].1.den()
            &&& e.view.bounds[p].terms[0].1 == out.view.bounds@[p].terms@[0].1.den()
        },
{
    let out = held.output;
    let p = page_dim(x);
    if !matches!(held.source, Taken::Body(_)) || out.live.is_empty() || out.live[0].words.len() != 1
        || out.view.cells.len() != 1 || out.view.bounds.len() <= p || out.view.bounds[p].terms.len()
        != 1 {
        return false;
    }
    let (slots, pages) = (&out.live[0].words[0].1, &out.view.bounds[p].terms[0].1);
    let (c, d) = (&out.view.cells[0], &q.view.cells[0]);
    if !check_same_cell(c, d, x) || out.view.codec != q.view.codec || !linear_eq(
        &out.view.lane,
        &q.view.lane,
    ) || !linear_eq(&out.view.lane, &num(out.view.lane.constant).linear) || !linear_eq(
        &out.view.bounds[2],
        x.wide,
    ) || !matches!(pages, VarData::Param(_)) || !check_based(slots) || !check_stores(
        out,
        x,
        slots,
        pages,
    ) {
        return false;
    }
    proof {
        reveal(ViewData::den);
        reveal(same_cells);
        let e = held.den();
        assert(e.live[0] == out.live@[0].den());
        assert(e.live[0].words[0] == (out.live@[0].words@[0].0 as int, slots.den()));
        assert(e.view.bounds[p as int] == out.view.bounds@[p as int].den());
        assert(e.view.bounds[2] == out.view.bounds@[2].den());
        assert(e.view.cells[0] == c.den() && q.den().view.cells[0] == d.den());
    }
    true
}

/// [`goes_on`], for a port that has the form of a read by positions, and the facts of the read.
fn check_goes_on(j: &Joining<'_>, o: usize, q: &PortData, x: &RowsData<'_>) -> (r: bool)
    requires
        o < j.outputs@.len() && q.view.cells@.len() == 1 && x.fine() && j.firsts_right(),
    ensures
        r ==> store_is_right(j.den(), o as int, q.den(), x.den()),
{
    let held = &j.outputs[o];
    if !check_same_cells(held, q, x) {
        return false;
    }
    let out = held.output;
    let (slots, pages) = (&out.live[0].words[0].1, &out.view.bounds[page_dim(x)].terms[0].1);
    let Some(own) = check_at_slots(&out.view, x, slots, pages) else { return false };
    let r = check_only_output(j, o) && check_writes_at_slots(j, &out.view, own, x, slots, pages)
        && check_store_asks(j, x, slots, pages);
    proof {
        reveal(store_is_right);
        assert(j.den().outputs[o as int] == held.den());
    }
    r
}

/// Where `a` writes the view `v`.
proof fn lemma_written(a: KernelContract, v: View, x: Rows, slots: Word, pages: Var) -> (one: int)
    requires
        writes_at_slots(a, v, x, slots, pages),
    ensures
        0 <= one < a.events[0].writes.len() && a.events[0].writes[one] == v,
        forall|i: int|
            0 <= i < a.events[0].writes.len() && i != one && (cells_in(
                (#[trigger] a.events[0].writes[i]).cells,
                v.cells[0].buffer,
            ) || cells_in(a.events[0].writes[i].write_units, v.cells[0].buffer)) ==> at_slots(
                a.events[0].writes[i],
                x,
                slots,
                pages,
            ) && pieces_apart(piece_of(v), piece_of(a.events[0].writes[i]), x.each),
{
    let all = a.events[0].writes;
    choose|one: int|
        0 <= one < all.len() && #[trigger] all[one] == v && forall|i: int|
            0 <= i < all.len() && i != one && (cells_in(
                (#[trigger] all[i]).cells,
                v.cells[0].buffer,
            ) || cells_in(all[i].write_units, v.cells[0].buffer)) ==> at_slots(
                all[i],
                x,
                slots,
                pages,
            ) && pieces_apart(piece_of(v), piece_of(all[i]), x.each)
}

/// **A port goes on with one output at the most**: two would be one piece of each row, and what `a`
/// writes beside the one shares no byte with it.
proof fn lemma_one_output(a: KernelContract, k: KernelContract, q: Port, o: int, p: int)
    requires
        0 <= o < a.outputs.len() && 0 <= p < a.outputs.len(),
        goes_on(a, k, o, q) && goes_on(a, k, p, q),
    ensures
        o == p,
{
    reveal(goes_on);
    if o != p {
        let x = rows_of(k, q);
        let (v, w) = (a.outputs[o].view, a.outputs[p].view);
        let (s, t) = (a.outputs[o].live[0].words[0].1, a.outputs[p].live[0].words[0].1);
        let (g, h) = (v.bounds[page_at(x)].terms[0].1, w.bounds[page_at(x)].terms[0].1);
        assert(w != v);
        let one = lemma_written(a, v, x, s, g);
        let two = lemma_written(a, w, x, t, h);
        assert(w.cells[0].buffer == v.cells[0].buffer);
        assert(cells_in(a.events[0].writes[two].cells, v.cells[0].buffer));
        assert(pieces_apart(piece_of(v), piece_of(w), x.each));
        lemma_one_place_meets(piece_of(v), piece_of(w), x.each, x.page_bytes);
    }
}

/// The output with which a port goes on is the one that the rule names.
pub(super) proof fn lemma_gone_on(a: KernelContract, k: KernelContract, q: Port, o: int, n: nat)
    requires
        0 <= o < n <= a.outputs.len() && goes_on(a, k, o, q),
    ensures
        gone_on(a, k, q, n) == Some(o),
    decreases n,
{
    if goes_on(a, k, n - 1, q) {
        lemma_one_output(a, k, q, o, n - 1);
    } else {
        lemma_gone_on(a, k, q, o, (n - 1) as nat);
    }
}

/// What the rule names is an output with which the port goes on.
pub(super) proof fn lemma_named(a: KernelContract, k: KernelContract, q: Port, n: nat)
    ensures
        gone_on(a, k, q, n) matches Some(o) ==> 0 <= o < a.outputs.len() && goes_on(a, k, o, q),
    decreases n,
{
    if 0 < n <= a.outputs.len() && !goes_on(a, k, n - 1, q) {
        lemma_named(a, k, q, (n - 1) as nat);
    }
}

/// **A port that goes on reads where `a` wrote.** So one that does not goes on with nothing.
pub(super) proof fn lemma_goes_on_stored(a: KernelContract, k: KernelContract, q: Port)
    requires
        !reads_stored(a, q.view),
    ensures
        gone_on(a, k, q, a.outputs.len()) is None,
{
    reveal(goes_on);
    lemma_named(a, k, q, a.outputs.len());
    if let Some(o) = gone_on(a, k, q, a.outputs.len()) {
        let v = a.outputs[o].view;
        let x = rows_of(k, q);
        let (s, g) = (a.outputs[o].live[0].words[0].1, v.bounds[page_at(x)].terms[0].1);
        let b = v.cells[0].buffer;
        let one = lemma_written(a, v, x, s, g);
        assert(cells_in(v.cells, b));
        assert(lies_in(event(a).writes[one], b));
        assert(writes(a, b));
        assert(q.view.cells[0].buffer == b);
        assert(cells_in(q.view.cells, b));
        assert(lies_in(q.view, b));
    }
}

/// What [`goes_on`] asks of the output and of the parts so far.
#[verifier::opaque]
spec fn store_is_right(a: KernelContract, o: int, q: Port, x: Rows) -> bool {
    let out = a.outputs[o];
    let (slots, pages) = (out.live[0].words[0].1, out.view.bounds[page_at(x)].terms[0].1);
    &&& same_cells(out, q, x) && at_slots(out.view, x, slots, pages)
    &&& writes_at_slots(a, out.view, x, slots, pages)
    &&& forall|p: int|
        0 <= p < a.outputs.len() && p != o ==> (#[trigger] a.outputs[p]).view != out.view
    &&& store_asks(a, x, slots, pages)
}

/// The output stores one value of the body an item, at its slot, and in the cells that the port
/// reads.
#[verifier::opaque]
spec fn same_cells(out: Output, q: Port, x: Rows) -> bool {
    let (slots, pages) = (out.live[0].words[0].1, out.view.bounds[page_at(x)].terms[0].1);
    let (c, d) = (out.view.cells[0], q.view.cells[0]);
    &&& out.source is Body && out.pin.get() == stores_by(x, slots, pages)
    &&& out.live == stores_where(x, slots) && pages is Param
    &&& c.buffer == d.buffer && c.dtype == d.dtype && out.view.codec == q.view.codec
    &&& out.view.lane == q.view.lane && out.view.lane == number(out.view.lane.constant).linear
    &&& out.view.bounds[2] == x.wide && piece_of(out.view).at == x.at && piece_of(out.view).row
        == x.row_bytes
    &&& x.step == d.dtype.width
}

/// The two halves are the rule.
proof fn lemma_both_halves(a: KernelContract, k: KernelContract, o: int, q: Port)
    ensures
        read_is_right(a, k, q) && store_is_right(a, o, q, rows_of(k, q)) ==> goes_on(a, k, o, q),
{
    reveal(read_is_right);
    reveal(store_is_right);
    reveal(same_cells);
    reveal(goes_on);
}

/// What [`goes_on`] asks of the port and of the later part alone.
#[verifier::opaque]
spec fn read_is_right(a: KernelContract, k: KernelContract, q: Port) -> bool {
    let x = rows_of(k, q);
    &&& reads_rows(q, x) && is_count(x.items) && is_count(x.requests)
    &&& k.items.linear == x.items && k.items.words.len() == 0
    &&& 0 < x.each && 0 < x.row
    &&& exists|most: int, held: Var| #[trigger] read_asks(a, k, x, most, held)
}

/// What a port names, if it and its part have what the rule asks of them ([`read_is_right`]).
fn check_read_is_right<'a>(j: &Joining<'_>, k: &'a ContractData, q: &'a PortData) -> (r: Option<
    RowsData<'a>,
>)
    requires
        k.events@.len() == 1,
    ensures
        r matches Some(x) ==> read_is_right(j.den(), k.den(), q.den()) && x.fine() && x.den()
            == rows_of(k.den(), q.den()) && q.view.cells@.len() == 1,
{
    let x = read_rows(q, &k.events[0].int_pre)?;
    proof {
        lemma_facts_of(k);
        lemma_named_bounds(asserts_den(k.events@[0].int_pre@), q.den());
    }
    if !check_reads_rows(q, &x) || !check_count(x.items) || !check_count(x.requests)
        || !k.items.words.is_empty() || !linear_eq(&k.items.linear, x.items) {
        return None;
    }
    if !check_some_read_asks(j, k, &x) {
        return None;
    }
    proof {
        reveal(read_is_right);
        reveal(ContractData::den);
        assert(k.den().items.words.len() == 0);
    }
    Some(x)
}

/// Whether fact `f` says that the live slots lie in pages of another number of positions than
/// `page`.
fn of_other_pages(f: &AssertData, page: i64) -> (r: bool) {
    match f {
        AssertData::AllHold { guards, conclusion: c, .. } => guards.len() == 1 && c.words.len() == 1
            && c.words[0].0 == -1 && c.linear.constant == -1 && c.linear.terms.len() == 1
            && c.linear.terms[0].0 != page && guards[0].words.len() == 1 && same_word(
            &guards[0].words[0].1,
            &c.words[0].1,
        ),
        _ => false,
    }
}

/// **Why a part whose read by blocks goes on with nothing may not**: the parts before it have facts
/// on slots, and these count another number of positions a page. It names a refusal alone, and
/// nothing rests on it.
pub(super) fn other_pages(j: &Joining<'_>, k: &ContractData) -> (r: bool)
    requires
        k.events@.len() == 1,
{
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            k.events@.len() == 1 && p <= k.inputs@.len(),
        decreases k.inputs@.len() - p,
    {
        if let Some(x) = read_rows(&k.inputs[p], &k.events[0].int_pre) {
            if x.blocks.is_some() {
                let mut i: usize = 0;
                while i < j.asks.len()
                    invariant
                        i <= j.asks@.len(),
                    decreases j.asks@.len() - i,
                {
                    if of_other_pages(j.asks[i], x.page) {
                        return true;
                    }
                    i += 1;
                }
            }
        }
        p += 1;
    }
    false
}

/// **The output with which port `q` of `k` goes on**, if there is one ([`gone_on`]).
pub(super) fn find_going_on(j: &Joining<'_>, k: &ContractData, q: &PortData) -> (r: Option<usize>)
    requires
        k.events@.len() == 1 && j.firsts_right(),
    ensures
        r matches Some(o) ==> o < j.outputs@.len() && goes_on(j.den(), k.den(), o as int, q.den())
            && gone_on(j.den(), k.den(), q.den(), j.den().outputs.len()) == Some(o as int),
{
    let x = check_read_is_right(j, k, q)?;
    let ghost (a, kd, qd) = (j.den(), k.den(), q.den());
    let at = first_of(&q.view);
    let mut n: usize = j.outputs.len();
    while n > 0
        invariant
            a == j.den() && kd == k.den() && qd == q.den() && a.outputs.len() == j.outputs@.len(),
            read_is_right(a, kd, qd) && j.firsts_right(),
            n <= j.outputs@.len() && q.view.cells@.len() == 1,
            x.fine() && x.den() == rows_of(kd, qd),
        decreases n,
    {
        n -= 1;
        // A store that it goes on with lies in the same buffer, and most of the others do not.
        proof {
            reveal(Joining::firsts_right);
        }
        if j.outputs_at[n] == at && check_goes_on(j, n, q, &x) {
            proof {
                lemma_both_halves(a, kd, n as int, qd);
                lemma_gone_on(a, kd, qd, n as int, a.outputs.len());
            }
            return Some(n);
        }
    }
    None
}

} // verus!
